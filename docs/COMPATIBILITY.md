# Compatibility

The Phase 2 lock targets native ARM64 macOS with managed CPython 3.12.14. This is the environment for bringing up the existing application. Python 3.12 retains the standard-library `audioop` required by the current pydub path.

Verified December 4, 2026 on an M4 Max with macOS 27.2.1. The locked setup succeeded and repeated offline. PyTorch 2.15.0 ran a float32 `Conv1d` on MPS with generic CPU fallback disabled and matched the CPU result. The sandboxed shell reported MPS unavailable, so the GPU check ran from a process with Metal access.

| Area | Phase 2 scope |
| --- | --- |
| Apple Silicon | Native Python and PyTorch, Tcl/Tk, a model-free Metal convolution, and audio dependencies |
| Headless generation | CPU and MPS validated with a small synthetic model. The original 14-stage U-Net also generated 65,536 stereo PCM16 frames at 48 kHz with four MPS DDIM steps and synthetic weights. |
| Legacy app | GUI and checkpoint interoperability with real trained weights still need validation. |
| Windows | Existing CUDA code is preserved. The RTX 5090 needs a compatible official Blackwell wheel and driver. Windows is outside this macOS lock and awaits a separate lock profile and hardware validation. |
| Training | Deferred until inference is stable |

TorchAudio 2.11.1 supports Torch 2.11 and later. Its file I/O uses TorchCodec. The Phase 2 WAV check uses SoundFile and validates TorchAudio resampling independently.

The in-memory PCM16 stereo WAV round trip, TorchAudio resampling, FFmpeg 9.0.1 decoding, and SDL dummy mixer checks passed. Host audio playback needs a separate GUI check.
