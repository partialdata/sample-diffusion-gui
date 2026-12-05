"""Run the original stereo Dance Diffusion model without importing the GUI."""

import math
from pathlib import Path
from pickle import UnpicklingError
from types import SimpleNamespace

import soundfile as sf
import torch

from library.audio_diffusion.models import DiffusionAttnUnet1D
from utility.device import InferenceDevice


def load_dance_diffusion(path: Path, backend: InferenceDevice, *, model=None):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"Cannot safely load checkpoint {path}: {exc}") from exc

    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("Expected a Dance Diffusion checkpoint containing a state_dict.")
    config = checkpoint.get("model_config", {})
    if not isinstance(config, dict) or not isinstance(config.get("diffusion_config", {}), dict):
        raise ValueError("Invalid Dance Diffusion model_config.")
    attention = config.get("diffusion_config", {}).get("n_attn_layers", 4)
    if type(attention) is not int or not 0 <= attention <= 12:
        raise ValueError("Invalid Dance Diffusion attention layer count.")

    # Lightning training checkpoints can include both raw and EMA weights.
    state_dict = checkpoint["state_dict"]
    prefix = "diffusion_ema."
    weights = {
        name[len(prefix):]: tensor
        for name, tensor in state_dict.items()
        if isinstance(name, str) and name.startswith(prefix)
    }
    if not weights:
        raise ValueError("Checkpoint has no Dance Diffusion EMA weights.")

    for name, tensor in weights.items():
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or not tensor.is_floating_point()
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Invalid checkpoint tensor {name!r}.")

    if model is None:
        model = DiffusionAttnUnet1D(SimpleNamespace(latent_dim=0), n_attn_layers=attention)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint weights do not match the Dance Diffusion model: {exc}") from exc
    return model.eval().requires_grad_(False).to(device=backend.device, dtype=backend.dtype)


@torch.inference_mode()
def generate_ddim(model, backend: InferenceDevice, *, frames: int, steps: int, seed: int, batch_size: int = 1):
    if min(frames, steps, batch_size) < 1:
        raise ValueError("Frames, steps, and batch size must be positive.")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("Seed must be between 0 and 2**63 - 1.")

    # V_CRASH schedule and deterministic velocity-based DDIM, as used
    # by the legacy Dance Diffusion engine. Include the zero-noise endpoint.
    with torch.autocast(device_type=backend.device.type, enabled=False):
        times = torch.linspace(1, 0, steps + 1, dtype=backend.dtype, device=backend.device)
        sigmas = (times * (math.pi / 2)).sin().square()
        alphas = (1 - sigmas.square()).clamp_min(0).sqrt()
        timesteps = torch.atan2(sigmas, alphas) * (2 / math.pi)
        signal = backend.seeded_noise((batch_size, 2, frames), seed)
        for i in range(steps):
            velocity = model(signal, timesteps[i].expand(batch_size))
            if velocity.shape != signal.shape or velocity.device != signal.device or velocity.dtype != signal.dtype:
                raise RuntimeError("Model output must match the input shape, device, and dtype.")
            clean = signal * alphas[i] - velocity * sigmas[i]
            noise = signal * sigmas[i] + velocity * alphas[i]
            signal = clean * alphas[i + 1] + noise * sigmas[i + 1]

    if not torch.isfinite(signal).all():
        raise RuntimeError("Denoising produced non-finite audio.")
    return signal


def write_wav(path: Path, signal: torch.Tensor, sample_rate: int) -> None:
    if signal.ndim != 2 or signal.shape[0] != 2 or signal.shape[1] == 0 or sample_rate <= 0:
        raise ValueError("Expected nonempty stereo audio and a positive sample rate.")
    samples = signal.detach().to(device="cpu", dtype=torch.float32).T.contiguous().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        try:
            sf.write(output, samples.clip(-1, 1), sample_rate, format="WAV", subtype="PCM_16")
        except Exception:
            output.close()
            path.unlink()
            raise
