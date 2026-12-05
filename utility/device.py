"""Backend selection and the float32 policy for baseline inference."""

from dataclasses import dataclass
import logging
import os
import sys

import torch


BACKENDS = ("auto", "mps", "cuda", "cpu")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceDevice:
    device: torch.device
    dtype: torch.dtype = torch.float32

    def seeded_noise(self, shape, seed):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        return torch.randn(shape, generator=generator, device=self.device, dtype=self.dtype)

    def synchronize(self):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def select_device(backend: str = "auto") -> InferenceDevice:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Choose from {', '.join(BACKENDS)}.")

    if backend == "auto":
        preferred = "mps" if sys.platform == "darwin" else "cuda"
        if _is_available(preferred):
            backend = preferred
        else:
            logger.warning("%s is unavailable. Auto selected CPU.", preferred.upper())
            backend = "cpu"
    elif not _is_available(backend):
        raise RuntimeError(f"Requested backend {backend!r} is unavailable in this process.")

    if backend == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK before running MPS inference.")

    device = torch.device(backend)
    if backend == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    logger.info("Inference device %s, float32", device)
    return InferenceDevice(device)


def _is_available(backend: str) -> bool:
    if backend == "mps":
        return torch.backends.mps.is_built() and torch.backends.mps.is_available()
    if backend == "cuda":
        return torch.cuda.is_available()
    return backend == "cpu"
