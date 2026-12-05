"""Jobs shared by the desktop controls and the inference engine."""

from dataclasses import dataclass
import math
from pathlib import Path
from secrets import randbits
import shutil
import tempfile

import torch

from utility.device import select_device
from utility.inference import (
    DANCE_SAMPLERS,
    DDIM,
    read_ema_weights,
    generate_dance,
    interpolate_positions_dance,
    load_dance_diffusion,
    native_frames,
    read_audio,
    vary_dance,
    write_wav,
)
from utility.stable_audio import SAMPLE_RATE as STABLE_RATE
from utility.stable_audio import STABLE_MODELS, StablePrompt, StableWorker, installed_stable_models, render_stable
from utility.tiny_audio import TinyCheckpoint, generate_tiny, installed_tiny_models, load_tiny

ROOT = Path(__file__).resolve().parents[1]
MODES = ("Generation", "Variation", "Interpolation")
AUDIO_SUFFIXES = {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}


def filename_part(value):
    value = value.strip()
    if not value or value in {".", ".."} or any(c in value for c in '/\\:*?"<>|\x00'):
        raise ValueError("Enter a name without path separators or reserved characters.")
    return value


def waveform(keys, shape, frames, sample_rate, amplitude):
    import librosa
    import numpy as np
    from scipy import signal

    notes = [key.strip() for key in keys.split(",") if key.strip()]
    if not notes or not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("Enter at least one note and a nonnegative amplitude.")
    time = np.arange(frames) / sample_rate
    wave = {"Sine": np.sin, "Square": signal.square, "Saw": signal.sawtooth}[shape]
    frequencies = librosa.note_to_hz(notes)
    mono = np.mean([wave(2 * np.pi * frequency * time) for frequency in frequencies], axis=0)
    return torch.from_numpy((mono * (amplitude / 100)).clip(-1, 1).astype(np.float32)).repeat(2, 1)


@dataclass(frozen=True)
class RenderJob:
    model: Path
    output: Path
    device: str
    mode: str
    frames: int
    sample_rate: int
    steps: int
    batch_size: int
    loops: int
    seed: int
    source: str
    source_folder: str
    target: str
    crop_offset: int
    noise_level: float
    positions: int
    tame: bool
    normalize: bool
    wave_shape: str
    wave_keys: str
    wave_amplitude: float
    secondary: Path | None
    merge_ratio: float
    tiny: TinyCheckpoint | None = None
    stable: StablePrompt | None = None
    sampler: str = DDIM


def create_job(values, model_folder):
    choice = values["model"]
    tiny = installed_tiny_models(model_folder).get(choice)
    stable = None
    if choice in STABLE_MODELS:
        model = installed_stable_models(model_folder).get(choice)
        if model is None:
            raise ValueError("The local Stable Audio checkpoint or text encoder is missing.")
        profile = STABLE_MODELS[choice]
        stable = StablePrompt(values["text_prompt"].strip(), float(values["duration"]),
                              int(values.get("stable_steps", profile.default_steps)), profile)
        if not stable.prompt or not 0.1 <= stable.duration <= 120 or stable.steps < 1:
            raise ValueError("Enter a prompt, duration between 0.1 and 120 seconds, and a positive step count.")
    else:
        model = tiny.path if tiny else model_folder / filename_part(choice)
    if not stable and (model.suffix.lower() != ".ckpt" or not model.is_file()):
        raise ValueError("Choose a checkpoint from the Model File list.")
    mode = values["mode"]
    if mode not in MODES:
        raise ValueError("Choose a generation mode.")
    sampler = values.get("sampler", DDIM)
    if sampler not in DANCE_SAMPLERS and not (tiny or stable):
        raise ValueError("Choose a Dance Diffusion sampler.")
    if (stable or tiny) and (mode != "Generation" or values["secondary_model"]):
        label = "Stable Audio" if stable else "Tiny Audio Diffusion"
        raise ValueError(f"{label} supports Generation. Clear the secondary model before rendering.")
    output = values["output_path"].strip()
    if not output:
        raise ValueError("Choose an output folder.")
    batch_name = filename_part(values["custom_batch_name"] or model.stem)
    secondary = values["secondary_model"]
    secondary = model_folder / filename_part(secondary) if secondary else None
    job = RenderJob(
        model, ROOT / output / mode / batch_name, values["device"], mode,
        0 if stable else tiny.frames if tiny else native_frames(values["chunk_size"]),
        STABLE_RATE if stable else tiny.sample_rate if tiny else int(values["sample_rate"]),
        stable.steps if stable else int(values["steps"]),
        int(values["batch_size"]), int(values["batch_loop"]), int(values["seed"]),
        values["audio_source"].strip(), values["audio_source_folder"].strip(), values["audio_target"].strip(),
        int(values["crop_offset"]), float(values["noise_level"]), int(values["interpolations_linear"]),
        values["tame"], values["normalize"], values["gen_wave"], values["gen_keys"], float(values["gen_amp"]),
        secondary, float(values["merge_ratio"]), tiny, stable, sampler,
    )
    if min(job.sample_rate, job.steps, job.batch_size, job.loops, job.positions) <= 0:
        raise ValueError("Sample rate, steps, batch counts, and interpolation count must be positive.")
    if not -1 <= job.seed <= 2**63 - 1 or job.crop_offset < 0:
        raise ValueError("Use a seed of -1 or a nonnegative 63-bit integer and a nonnegative crop offset.")
    if job.mode != "Generation" and not 0 < job.noise_level <= 1:
        raise ValueError("Noise level must be greater than zero and at most one.")
    if job.mode != "Generation" and job.wave_shape == "None" and not (
        job.source or (job.mode == "Variation" and job.source_folder)
    ):
        raise ValueError("Choose a source file, variation folder, or generated waveform.")
    if job.mode == "Interpolation" and not job.target:
        raise ValueError("Choose an interpolation target file.")
    if job.secondary and (not job.secondary.is_file() or not 0 <= job.merge_ratio <= 1):
        raise ValueError("Choose a secondary checkpoint and a merge ratio between zero and one.")
    return job


def set_export_level(sample: torch.Tensor, *, normalize: bool, tame: bool) -> torch.Tensor:
    if not normalize:
        return sample * 0.5 if tame else sample

    # Avoid raising signals that would otherwise quantize to near silence.
    # One shared gain preserves the balance between both channels.
    peak = sample.abs().amax()
    headroom_db = 3 if tame else 1
    gain = (10 ** (-headroom_db / 20)) / peak.clamp_min(1 / 32768)
    return sample * torch.where(peak > 1 / 32768, gain, 1.0)


def import_checkpoint(source, destination, trim):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / destination.name
        if trim:
            weights, attention = read_ema_weights(source)
            torch.save({
                "state_dict": {f"diffusion_ema.{name}": tensor for name, tensor in weights.items()},
                "model_config": {"diffusion_config": {"n_attn_layers": attention}},
            }, stage)
        else:
            shutil.copyfile(source, stage)
            read_ema_weights(stage)
        # Publish a complete file without overwriting any existing model.
        destination.hardlink_to(stage)
    return destination


def _load_render_model(job, backend):
    if job.tiny:
        return load_tiny(job.tiny, backend)
    if job.secondary is None:
        return load_dance_diffusion(job.model, backend)
    cpu = select_device("cpu")
    primary = load_dance_diffusion(job.model, cpu)
    secondary = load_dance_diffusion(job.secondary, cpu)
    primary_params = dict(primary.named_parameters())
    secondary_params = dict(secondary.named_parameters())
    if primary_params.keys() != secondary_params.keys():
        raise ValueError("The models have different architectures.")
    with torch.no_grad():
        for name, tensor in primary_params.items():
            if tensor.shape != secondary_params[name].shape:
                raise ValueError(f"The models have incompatible weights for {name}.")
            tensor.lerp_(secondary_params[name], job.merge_ratio)
    return primary.to(device=backend.device, dtype=backend.dtype)


class RenderModelCache:
    """Retain the last loaded model for this desktop session."""

    def __init__(self):
        self.entry = None
        self.stable_worker = StableWorker(ROOT)

    def clear(self):
        self.entry = None
        self.stable_worker.close()

    def render_stable(self, job, backend, output, progress, file_ready, cancel):
        self.entry = None
        return self.stable_worker.render(job, backend, output, progress, file_ready, cancel)

    def load(self, job, backend, progress):
        paths = [job.model]
        if job.tiny:
            paths.append(job.model.parent / "config.yaml")
        if job.secondary:
            paths.append(job.secondary)
        identity = []
        for path in paths:
            stat = path.stat()
            identity.append((path.resolve(), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        key = (identity, backend, job.tiny, job.merge_ratio if job.secondary else None)
        if self.entry is not None and self.entry[0] == key:
            progress(f"Using loaded checkpoint on {backend.device}")
            return self.entry[1]
        self.clear()
        progress(f"Loading checkpoint on {backend.device}")
        model = _load_render_model(job, backend)
        self.entry = key, model
        return model


class RenderCancelled(Exception):
    pass


@dataclass(frozen=True)
class RenderResult:
    backend: str
    count: int
    cancelled: bool


def render(job, progress, *, cancel=None, file_ready=None, cache=None, backend_ready=None):
    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RenderCancelled

    backend = select_device(job.device)
    if backend_ready is not None:
        backend_ready(str(backend.device))
    count = 0
    output = None
    try:
        check_cancel()
        if job.stable:
            job.output.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix="batch-", dir=job.output))
            if cache is None:
                count, stopped = render_stable(ROOT, job, backend, output, progress, file_ready, cancel)
            else:
                count, stopped = cache.render_stable(job, backend, output, progress, file_ready, cancel)
            return RenderResult(str(backend.device), count, stopped)
        if cache is None:
            cache = RenderModelCache()
        model = cache.load(job, backend, progress)
        check_cancel()
        sources, target = _render_inputs(job)
        check_cancel()
        job.output.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="batch-", dir=job.output))
        per_source = job.positions if job.mode == "Interpolation" else job.batch_size
        total = job.loops * len(sources) * per_source
        for batch in range(1, job.loops + 1):
            for index, item in enumerate(sources, 1):
                check_cancel()
                seed = job.seed if job.seed != -1 else randbits(63)
                label = f"{backend.device} • batch {batch}/{job.loops}"
                if len(sources) > 1:
                    label += f" • input {index}/{len(sources)}"
                progress(f"Saved {count}/{total} • {label} • seed {seed}")
                audio = _synthesize(job, backend, model, item, target, seed, check_cancel)
                for number, sample in enumerate(audio, 1):
                    check_cancel()
                    path = output / f"{batch:02d}_{index:02d}_{number:02d}_{seed}.wav"
                    write_wav(path, set_export_level(sample, normalize=job.normalize, tame=job.tame), job.sample_rate)
                    count += 1
                    if file_ready is not None:
                        file_ready(path)
                    progress(f"Saved {count}/{total} • {label}")
    except RenderCancelled:
        backend.synchronize()
        return RenderResult(str(backend.device), count, True)
    finally:
        if output is not None and not any(output.iterdir()):
            output.rmdir()
    return RenderResult(str(backend.device), count, False)


def _load_audio(job, path):
    return read_audio(ROOT / path, frames=job.frames, sample_rate=job.sample_rate, crop_offset=job.crop_offset)


def variation_files(folder):
    sources = sorted(path for path in (ROOT / folder).iterdir()
                     if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
    if not sources:
        raise ValueError("The input folder contains no supported audio files.")
    return sources


def _render_inputs(job):
    sources = [job.source]
    if job.mode == "Variation" and job.wave_shape == "None" and job.source_folder and not job.source:
        sources = variation_files(job.source_folder)
    if job.mode != "Generation" and job.wave_shape != "None":
        sources = [waveform(job.wave_keys, job.wave_shape, job.frames, job.sample_rate, job.wave_amplitude)]
    target = _load_audio(job, job.target) if job.mode == "Interpolation" else None
    return sources, target


def _synthesize(job, backend, model, item, target, seed, check_cancel):
    if job.mode == "Generation":
        options = dict(frames=job.frames, steps=job.steps, seed=seed, batch_size=job.batch_size,
                       check_cancel=check_cancel)
        if job.tiny:
            return generate_tiny(model, backend, **options)
        return generate_dance(model, backend, sampler=job.sampler, **options)
    source = item if isinstance(item, torch.Tensor) else _load_audio(job, item)
    if target is None:
        return vary_dance(model, backend, source, steps=job.steps, seed=seed, sampler=job.sampler,
                          noise_level=job.noise_level, batch_size=job.batch_size, check_cancel=check_cancel)
    positions = [0.5] if job.positions == 1 else [x / (job.positions - 1) for x in range(job.positions)]
    return interpolate_positions_dance(model, backend, source, target, steps=job.steps, sampler=job.sampler,
                                       noise_level=job.noise_level, positions=positions, check_cancel=check_cancel)
