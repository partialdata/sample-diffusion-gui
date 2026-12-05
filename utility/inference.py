"""Run the original stereo Dance Diffusion model without importing the GUI."""

import math
from pathlib import Path
from pickle import UnpicklingError
from types import SimpleNamespace

import soundfile as sf
import torch
from torchaudio.functional import resample

from library.audio_diffusion.models import DiffusionAttnUnet1D
from utility.device import InferenceDevice

DANCE_SAMPLERS = ("V_DDIM", "V_IPLMS")
DDIM = DANCE_SAMPLERS[0]
# Adams–Bashforth history coefficients for v-diffusion's IPLMS. The current
# estimate is already included in the DDIM transfer.
IPLMS_HISTORY = ((-1,), (-16, 5), (-59, 37, -9))
IPLMS_DIVISORS = (2, 12, 24)


def native_frames(value) -> int:
    frames = int(value)
    # Thirteen halvings and the deepest upsampler's reflection padding.
    if frames < 24576 or frames % 8192:
        raise ValueError("Chunk size must be a multiple of 8192 and at least 24576 frames.")
    return frames


def read_ema_weights(path: Path):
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

    return weights, attention


def load_dance_diffusion(path: Path, backend: InferenceDevice, *, model=None):
    weights, attention = read_ema_weights(path)
    return place_dance_diffusion(weights, attention, backend, model=model)


def place_dance_diffusion(weights, attention, backend: InferenceDevice, *, model=None):
    if model is None:
        model = DiffusionAttnUnet1D(SimpleNamespace(latent_dim=0), n_attn_layers=attention)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint weights do not match the Dance Diffusion model: {exc}") from exc
    return model.eval().requires_grad_(False).to(device=backend.device, dtype=backend.dtype)


def read_audio(path: Path, *, frames: int, sample_rate: int, crop_offset: int = 0) -> torch.Tensor:
    """Decode and resample on CPU before moving audio to the inference device."""
    if min(frames, sample_rate) < 1 or crop_offset < 0:
        raise ValueError("Frames and sample rate must be positive, and crop offset must be nonnegative.")
    samples, original_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.T.copy())
    if audio.shape[0] not in (1, 2) or audio.shape[1] == 0 or not torch.isfinite(audio).all():
        raise ValueError("Expected nonempty, finite mono or stereo audio.")
    if original_rate != sample_rate:
        audio = resample(audio, original_rate, sample_rate)
    if crop_offset >= audio.shape[1]:
        raise ValueError("Crop offset is beyond the end of the resampled audio.")
    audio = audio[:, crop_offset:crop_offset + frames]
    audio = torch.nn.functional.pad(audio, (0, frames - audio.shape[1]))
    return audio.expand(2, -1).contiguous()


def crash_coefficients(times):
    sigmas = (times * (math.pi / 2)).sin().square()
    alphas = (1 - sigmas.square()).clamp_min(0).sqrt()
    timesteps = torch.atan2(sigmas, alphas) * (2 / math.pi)
    return timesteps, alphas, sigmas


def _crash_schedule(backend: InferenceDevice, steps: int, noise_level: float | None = None):
    if steps < 1:
        raise ValueError("Steps must be positive.")
    if noise_level is not None and not 0 < noise_level <= 1:
        raise ValueError("Noise level must be greater than zero and at most one.")

    times = torch.linspace(1, 0, steps + 1, dtype=backend.dtype, device=backend.device)
    timesteps, alphas, sigmas = crash_coefficients(times)
    if noise_level is not None and noise_level < 1:
        # The legacy variation path starts at the first discrete timestep below the requested level.
        start = int((timesteps >= noise_level).sum().item())
        if start == steps:
            raise ValueError("Noise level is below the first denoising step. Increase steps or noise level.")
        return timesteps[start:], alphas[start:], sigmas[start:]
    return timesteps, alphas, sigmas


def denoise_ddim(model, signal, schedule, *, check_cancel=None):
    return denoise_velocity(model, signal, schedule, sampler=DDIM, check_cancel=check_cancel)


def denoise_velocity(model, signal, schedule, *, sampler, check_cancel=None):
    if sampler not in DANCE_SAMPLERS:
        raise ValueError(f"Unsupported Dance Diffusion sampler: {sampler}")
    timesteps, alphas, sigmas = schedule
    history = []
    with torch.autocast(device_type=signal.device.type, enabled=False):
        for i in range(len(timesteps) - 1):
            if check_cancel is not None:
                check_cancel()
            velocity = model(signal, timesteps[i].expand(signal.shape[0]))
            if velocity.shape != signal.shape or velocity.device != signal.device or velocity.dtype != signal.dtype:
                raise RuntimeError("Model output must match the input shape, device, and dtype.")
            clean = signal * alphas[i] - velocity * sigmas[i]
            noise = signal * sigmas[i] + velocity * alphas[i]
            signal = clean * alphas[i + 1] + noise * sigmas[i + 1]
            if sampler == "V_IPLMS":
                if history:
                    weights = IPLMS_HISTORY[len(history) - 1]
                    correction = sum(weight * (past - noise) for weight, past in zip(weights, history))
                    correction = correction / IPLMS_DIVISORS[len(history) - 1]
                    # Apply the extrapolated noise delta to the DDIM transfer.
                    # The first step has no history, so it never divides by alpha at t=1.
                    signal = signal + correction * (sigmas[i + 1] - alphas[i + 1] * sigmas[i] / alphas[i])
                history = [noise, *history[:2]]
    if check_cancel is not None:
        check_cancel()
    if not torch.isfinite(signal).all():
        raise RuntimeError(f"{sampler} produced non-finite audio.")
    return signal


def _seeded_noise(backend: InferenceDevice, frames: int, batch_size: int, seed: int):
    if min(frames, batch_size) < 1:
        raise ValueError("Frames and batch size must be positive.")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("Seed must be between 0 and 2**63 - 1.")
    return backend.seeded_noise((batch_size, 2, frames), seed)


def _place_audio(audio: torch.Tensor, backend: InferenceDevice):
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] == 0:
        raise ValueError("Expected nonempty stereo audio.")
    return audio.to(device=backend.device, dtype=backend.dtype)


@torch.inference_mode()
def generate_dance(model, backend: InferenceDevice, *, frames: int, steps: int, seed: int, batch_size: int = 1,
                   sampler=DDIM, check_cancel=None):
    schedule = _crash_schedule(backend, steps)
    noise = _seeded_noise(backend, frames, batch_size, seed)
    return denoise_velocity(model, noise, schedule, sampler=sampler, check_cancel=check_cancel)


@torch.inference_mode()
def vary_dance(model, backend: InferenceDevice, source, *, steps, seed, noise_level, batch_size=1,
               sampler=DDIM, check_cancel=None):
    schedule = _crash_schedule(backend, steps, noise_level)
    source = _place_audio(source, backend)
    noise = _seeded_noise(backend, source.shape[-1], batch_size, seed)
    _, alphas, sigmas = schedule
    return denoise_velocity(model, source.unsqueeze(0) * alphas[0] + noise * sigmas[0], schedule,
                            sampler=sampler, check_cancel=check_cancel)


def _slerp(source, target, position):
    # Interpolate each stereo channel, with linear interpolation for silent or
    # collinear channels where the spherical path is undefined.
    if position == 0:
        return source
    if position == 1:
        return target
    epsilon = torch.finfo(source.dtype).eps
    norm_product = source.norm(dim=-1, keepdim=True) * target.norm(dim=-1, keepdim=True)
    cosine = (source * target).sum(dim=-1, keepdim=True) / norm_product.clamp_min(epsilon)
    angle = cosine.clamp(-1, 1).acos()
    sine = angle.sin()
    mixed = ((angle * (1 - position)).sin() * source + (angle * position).sin() * target) / sine.clamp_min(epsilon)
    stable = (norm_product > epsilon) & (sine > 1e-4)
    return torch.where(stable, mixed, source.lerp(target, position))


@torch.inference_mode()
def interpolate_dance(model, backend: InferenceDevice, source, target, *, steps, noise_level, position,
                      sampler=DDIM):
    return interpolate_positions_dance(
        model, backend, source, target, steps=steps, noise_level=noise_level, positions=(position,), sampler=sampler,
    )


@torch.inference_mode()
def interpolate_positions_dance(model, backend: InferenceDevice, source, target, *, steps, noise_level, positions,
                                sampler=DDIM, check_cancel=None):
    if not positions or any(not 0 <= p <= 1 for p in positions):
        raise ValueError("Interpolation positions must be between zero and one.")
    schedule = _crash_schedule(backend, steps, noise_level)
    source = _place_audio(source, backend)
    target = _place_audio(target, backend)
    if source.shape != target.shape:
        raise ValueError("Source and target audio must have the same shape.")
    reverse = tuple(part.flip((0,)) for part in schedule)
    inverted = denoise_velocity(model, torch.stack((source, target)), reverse, sampler=sampler,
                                check_cancel=check_cancel)
    mixed = torch.stack([_slerp(inverted[0], inverted[1], p) for p in positions])
    return denoise_velocity(model, mixed, schedule, sampler=sampler, check_cancel=check_cancel)


# Existing headless callers use these names for the default DDIM path.
generate_ddim = generate_dance
vary_ddim = vary_dance
interpolate_ddim = interpolate_dance
interpolate_positions_ddim = interpolate_positions_dance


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
