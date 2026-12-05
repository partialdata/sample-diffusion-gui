"""Shared render defaults and portable take settings for both desktop interfaces."""

from pathlib import Path

from utility.device import BACKENDS
from utility.inference import DDIM, native_frames, read_audio
from utility.render import ROOT, create_job, variation_files, waveform
from utility.stable_audio import BASE_LABEL, STABLE_MODELS, installed_stable_models

from utility.tiny_audio import installed_tiny_models

WAVE_SHAPES = ("None", "Sine", "Square", "Saw")

GROWL = {
    "model": BASE_LABEL, "mode": "Generation", "batch_loop": "1", "batch_size": "1",
    "seed": "-1", "duration": "2", "stable_steps": "50", "normalize": True, "tame": True,
    "text_prompt": (
        "Single distorted neuro dubstep bass growl, guttural talking formant sweep and a short heavy sub tail. "
        "Isolated synthesizer sound effect, dry and centered."
    ),
}
DEFAULTS = {
    "model": "", "device": "auto", "mode": "Generation",
    "output_path": "output", "batch_loop": "1", "batch_size": "1", "custom_batch_name": "",
    "sample_rate": "48000", "chunk_size": "65536", "seed": "-1", "secondary_model": "", "merge_ratio": "0.5",
    "steps": "32", "sampler": DDIM, "noise_level": "0.7", "interpolations_linear": "3", "crop_offset": "0",
    "audio_source": "", "audio_source_folder": "", "audio_target": "", "tame": True, "normalize": True,
    "gen_wave": "None", "gen_keys": "C4, C5, C6", "gen_amp": "25",
    "text_prompt": "", "duration": "2", "stable_steps": "50",
}


def growl_controls(model_folder):
    label = next(iter(installed_stable_models(model_folder)), None)
    if label is None:
        raise ValueError("Install a local Stable Audio Small SFX model to use the Growl preset.")
    return GROWL | {"model": label, "stable_steps": str(STABLE_MODELS[label].default_steps)}


def take_preset(path, values):
    # Both renderers include the actual seed and take coordinates in the WAV name.
    batch, source, sample, seed = map(int, path.stem.split("_"))
    controls = {key: values[key] for key in DEFAULTS if key != "output_path"}
    controls["seed"] = str(seed)
    return {
        "version": 1, "settings": controls, "wav": path.name,
        "batch": batch, "source": source, "sample": sample,
    }


def model_choices(folder):
    return sorted(path.name for path in folder.glob("*.ckpt") if path.is_file())


def all_model_choices(folder):
    return [*model_choices(folder), *installed_tiny_models(folder), *installed_stable_models(folder)]


def preset_controls(preset, output, model_folder):
    if not isinstance(preset, dict) or preset.get("version") != 1 or not isinstance(preset.get("settings"), dict):
        raise ValueError("Choose a Vextra render preset.")
    settings = preset["settings"]
    controls = {key: settings.get(key, default) for key, default in DEFAULTS.items()}
    controls["output_path"] = output
    if any(type(controls[key]) is not type(default) for key, default in DEFAULTS.items()):
        raise ValueError("The preset contains invalid settings.")
    if controls["device"] not in BACKENDS or controls["gen_wave"] not in WAVE_SHAPES:
        raise ValueError("The preset uses an unsupported backend or waveform.")
    create_job(controls, model_folder)
    return controls


def source_slice(values, *, target=False):
    rate = int(values["sample_rate"])
    frames = native_frames(values["chunk_size"])
    if rate <= 0:
        raise ValueError("Sample rate must be positive.")
    if not target and values["gen_wave"] != "None":
        audio = waveform(values["gen_keys"], values["gen_wave"], frames, rate, float(values["gen_amp"]))
        return audio, rate, "Generated waveform"

    name = values["audio_target" if target else "audio_source"].strip()
    folder = values["audio_source_folder"].strip()
    if not target and not name and folder and values["mode"] == "Variation":
        path = variation_files(folder)[0]
    elif name:
        path = ROOT / name
    else:
        raise ValueError("Choose an interpolation target." if target else "Choose a source file or variation folder.")
    offset = int(values["crop_offset"])
    audio = read_audio(path, frames=frames, sample_rate=rate, crop_offset=offset)
    return audio, rate, f"{path.name} at {offset / rate:.2f} s"
