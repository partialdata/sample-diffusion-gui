"""Check the native macOS environment without loading a model or opening a window."""

import io
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tkinter
import warnings

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)

import librosa
import numpy as np
from pydub import AudioSegment
import pygame
import soundfile as sf
import torch
import torchaudio


def check_audio():
    sample_rate = 48000
    tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(4800) / sample_rate)).astype("float32")
    stereo = np.stack([tone, tone], axis=1)
    wav = io.BytesIO()
    sf.write(wav, stereo, sample_rate, format="WAV", subtype="PCM_16")
    wav.seek(0)
    if sf.info(wav).subtype != "PCM_16":
        raise RuntimeError("Expected 16-bit PCM WAV")
    wav.seek(0)
    decoded, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != sample_rate or decoded.shape != stereo.shape:
        raise RuntimeError("WAV round trip changed the sample rate or shape")
    np.testing.assert_allclose(decoded, stereo, atol=1 / 32768, rtol=0)
    resampled = torchaudio.functional.resample(torch.from_numpy(decoded.T), rate, 24000)
    if resampled.shape != (2, 2400):
        raise RuntimeError("Unexpected resampler output shape")
    np.testing.assert_allclose(librosa.note_to_hz("A4"), 440.0)
    payload = wav.getvalue()
    segment = AudioSegment.from_wav(io.BytesIO(payload))
    if segment.channels != 2 or segment.frame_rate != rate:
        raise RuntimeError("pydub decoded the wrong channel count or sample rate")
    pygame.mixer.init(frequency=rate, channels=2)
    try:
        pygame.mixer.Sound(file=io.BytesIO(payload)).play()
    finally:
        pygame.mixer.quit()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg missing from PATH")
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "null", "-"],
        input=payload,
        check=True,
    )
    print("Audio: PCM16 round trip, resampling, FFmpeg decode and SDL dummy mixer passed")


def main():
    root = Path(__file__).resolve().parents[1]
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Expected native ARM64 macOS Python")
    if Path(sys.prefix).resolve() != root / ".venv":
        raise RuntimeError("Run this check in the repository's .venv")
    if not Path(sys.base_prefix).resolve().is_relative_to(root / ".uv-python"):
        raise RuntimeError("Expected the repository's uv-managed Python")
    tcl_version = tkinter.Tcl().eval("info patchlevel")
    print(f"Python {platform.python_version()} ({platform.machine()}); Tcl {tcl_version}, Tk {tkinter.TkVersion}")
    print(f"PySimpleGUI {version('PySimpleGUI')}")
    print(f"PyTorch {torch.__version__}; TorchAudio {torchaudio.__version__}")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    device = torch.device("mps")
    values = torch.arange(16, dtype=torch.float32).reshape(1, 1, -1)
    kernel = torch.tensor([[[0.25, 0.5, 0.25]]], dtype=torch.float32)
    expected = torch.nn.functional.conv1d(values, kernel, padding=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*fall back.*", category=UserWarning)
        actual = torch.nn.functional.conv1d(values.to(device), kernel.to(device), padding=1)
        torch.mps.synchronize()
    if actual.device.type != "mps":
        raise RuntimeError("Convolution output did not stay on MPS")
    torch.testing.assert_close(actual.cpu(), expected)
    print("MPS: float32 Conv1d matched CPU with generic fallback disabled")
    check_audio()


if __name__ == "__main__":
    main()
