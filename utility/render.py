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
    read_ema_weights,
    generate_ddim,
    interpolate_positions_ddim,
    load_dance_diffusion,
    native_frames,
    read_audio,
    vary_ddim,
    write_wav,
)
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


def create_job(values, model_folder):
    choice = values["model"]
    tiny = installed_tiny_models(model_folder).get(choice)
    model = tiny.path if tiny else model_folder / filename_part(choice)
    if model.suffix.lower() != ".ckpt" or not model.is_file():
        raise ValueError("Choose a checkpoint from the Model File list.")
    mode = values["mode"]
    if mode not in MODES:
        raise ValueError("Choose a generation mode.")
    if tiny and (mode != "Generation" or values["secondary_model"]):
        raise ValueError("Tiny Audio Diffusion supports Generation. Clear the secondary model before rendering.")
    output = values["output_path"].strip()
    if not output:
        raise ValueError("Choose an output folder.")
    batch_name = filename_part(values["custom_batch_name"] or model.stem)
    secondary = values["secondary_model"]
    secondary = model_folder / filename_part(secondary) if secondary else None
    job = RenderJob(
        model, ROOT / output / mode / batch_name, values["device"], mode,
        tiny.frames if tiny else native_frames(values["chunk_size"]),
        tiny.sample_rate if tiny else int(values["sample_rate"]), int(values["steps"]),
        int(values["batch_size"]), int(values["batch_loop"]), int(values["seed"]),
        values["audio_source"].strip(), values["audio_source_folder"].strip(), values["audio_target"].strip(),
        int(values["crop_offset"]), float(values["noise_level"]), int(values["interpolations_linear"]),
        values["tame"], values["normalize"], values["gen_wave"], values["gen_keys"], float(values["gen_amp"]),
        secondary, float(values["merge_ratio"]), tiny,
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


def render(job, progress):
    backend = select_device(job.device)
    progress(f"Loading checkpoint on {backend.device}")
    model = _load_render_model(job, backend)

    def load(path):
        return read_audio(ROOT / path, frames=job.frames, sample_rate=job.sample_rate, crop_offset=job.crop_offset)

    sources = [job.source]
    if job.mode == "Variation" and job.wave_shape == "None" and job.source_folder and not job.source:
        sources = sorted(path for path in (ROOT / job.source_folder).iterdir()
                         if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES)
        if not sources:
            raise ValueError("The input folder contains no supported audio files.")
    if job.mode != "Generation" and job.wave_shape != "None":
        sources = [waveform(job.wave_keys, job.wave_shape, job.frames, job.sample_rate, job.wave_amplitude)]
    target = load(job.target) if job.mode == "Interpolation" else None

    job.output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="batch-", dir=job.output))
    written = []
    try:
        for batch in range(job.loops):
            for index, item in enumerate(sources):
                seed = job.seed if job.seed != -1 else randbits(63)
                progress(f"{job.mode} on {backend.device} • batch {batch + 1}/{job.loops} • seed {seed}")
                if job.mode == "Generation":
                    generate = generate_tiny if job.tiny else generate_ddim
                    audio = generate(model, backend, frames=job.frames, steps=job.steps,
                                     seed=seed, batch_size=job.batch_size)
                else:
                    source = item if isinstance(item, torch.Tensor) else load(item)
                    if target is None:
                        audio = vary_ddim(model, backend, source, steps=job.steps, seed=seed,
                                          noise_level=job.noise_level, batch_size=job.batch_size)
                    else:
                        positions = [0.5] if job.positions == 1 else [
                            x / (job.positions - 1) for x in range(job.positions)
                        ]
                        audio = interpolate_positions_ddim(
                            model, backend, source, target, steps=job.steps,
                            noise_level=job.noise_level, positions=positions,
                        )
                for number, sample in enumerate(audio, 1):
                    path = output / f"{batch + 1:02d}_{index + 1:02d}_{number:02d}_{seed}.wav"
                    write_wav(path, set_export_level(sample, normalize=job.normalize, tame=job.tame), job.sample_rate)
                    written.append(path)
    except Exception:
        for path in written:
            path.unlink()
        output.rmdir()
        raise
    return str(backend.device), written
