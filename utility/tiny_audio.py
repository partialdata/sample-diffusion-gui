"""Run the four Tiny Audio Diffusion drum checkpoints in Vextra."""

from dataclasses import dataclass
import math
from pathlib import Path
from pickle import UnpicklingError

import torch
import yaml

from utility.device import InferenceDevice
from utility.inference import denoise_ddim


@dataclass(frozen=True)
class TinyCheckpoint:
    path: Path
    sample_rate: int = 44100
    frames: int = 32768


def installed_tiny_models(model_folder: Path) -> dict[str, TinyCheckpoint]:
    choices = (
        ("Kicks", "kicks", "kicks_v7.ckpt"),
        ("Snares", "snares", "snares_v0.ckpt"),
        ("Hi-hats", "hihats", "hihats_v2.ckpt"),
        ("Percussion", "percussion", "percussion_v0.ckpt"),
    )
    root = model_folder / "tiny-audio-diffusion"
    models = {}
    for label, directory, name in choices:
        path = root / directory / name
        if path.is_file() and (path.parent / "config.yaml").is_file():
            models[f"Tiny Audio Diffusion — {label}"] = TinyCheckpoint(path)
    return models


# Architecture from the four original drum model configs. Read the config as
# data and validate it before constructing the model. Hydra targets are unused.
ARCHITECTURE = {
    "in_channels": 2,
    "channels": [32, 32, 64, 64, 128, 128, 256, 256],
    "factors": [1, 2, 2, 2, 2, 2, 2, 2],
    "items": [2, 2, 2, 2, 2, 2, 4, 4],
    "attentions": [0, 0, 0, 0, 0, 1, 1, 1],
    "attention_heads": 8,
    "attention_features": 64,
}


def load_tiny(checkpoint: TinyCheckpoint, backend: InferenceDevice):
    from audio_diffusion_pytorch import UNetV0

    config_path = checkpoint.path.parent / "config.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        architecture = config["model"]["model"]
        valid = (
            config["sampling_rate"] == checkpoint.sample_rate
            and config["length"] == checkpoint.frames
            and all(architecture[key] == value for key, value in ARCHITECTURE.items())
        )
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read Tiny Audio Diffusion settings from {config_path}: {error}") from error
    if not valid:
        raise ValueError(f"Tiny Audio Diffusion settings do not match the supported drum models: {config_path}")

    try:
        data = torch.load(checkpoint.path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as error:
        raise ValueError(f"Cannot safely load {checkpoint.path}: {error}") from error

    state = data.get("state_dict") if isinstance(data, dict) else None
    if not isinstance(state, dict):
        raise ValueError("Expected a Tiny Audio Diffusion checkpoint containing a state_dict.")

    prefix = "model_ema.ema_model.net."
    weights = {}
    for key, value in state.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        if (type(value) is not torch.Tensor or value.layout != torch.strided
                or not value.is_floating_point() or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid Tiny Audio Diffusion tensor {key!r}.")
        weights[key[len(prefix):]] = value

    model = UNetV0(dim=1, **ARCHITECTURE)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights do not match this Tiny Audio Diffusion model: {error}") from error
    return model.eval().requires_grad_(False).to(device=backend.device, dtype=backend.dtype)


@torch.inference_mode()
def generate_tiny(model, backend: InferenceDevice, *, frames: int, steps: int, seed: int, batch_size: int,
                  check_cancel=None):
    if min(frames, steps, batch_size) < 1 or not 0 <= seed <= 2**63 - 1:
        raise ValueError("Frames, steps, or batch size invalid, or seed out of range.")
    # Tiny's original VSampler uses the same velocity update with a linear
    # timestep schedule rather than Dance Diffusion's V_CRASH schedule.
    times = torch.linspace(1, 0, steps + 1, dtype=backend.dtype, device=backend.device)
    angles = times * (math.pi / 2)
    noise = backend.seeded_noise((batch_size, 2, frames), seed)
    return denoise_ddim(model, noise, (times, angles.cos(), angles.sin()), check_cancel=check_cancel)
