# Compatibility

The Phase 2 lock targets native ARM64 macOS with managed CPython 3.12.14. This is the environment for bringing up the existing application. Python 3.12 retains the standard-library `audioop` required by the current pydub path.

Verified December 4, 2026 on an M4 Max with macOS 27.2.1. The locked setup succeeded and repeated offline. PyTorch 2.15.0 ran a float32 `Conv1d` on MPS with generic CPU fallback disabled and matched the CPU result. The sandboxed shell reported MPS unavailable, so the GPU check ran from a process with Metal access.

| Area | Phase 2 scope |
| --- | --- |
| Apple Silicon | Native Python and PyTorch, Tcl/Tk, a model-free Metal convolution, and audio dependencies |
| Headless inference | CPU and MPS validated with synthetic weights. The original 14-stage U-Net also completed generation, variation, and interpolation on MPS with Harmonai's trained `jmann-small-190k` checkpoint. |
| Tiny Audio Diffusion | Kicks, snares, hi-hats, and percussion generated stereo clips on MPS. The desktop supports Generation for these models at 44.1 kHz and 32,768 frames. |
| Stable Audio 3 Small SFX Base | Generated a two-second, non-silent stereo 44.1 kHz WAV at 50 steps from a text prompt through the desktop on MPS. The pinned, optional runtime uses PyTorch 2.7.1 and loads the checkpoint and T5Gemma encoder from local files in offline mode. |
| Stable Audio 3 Small SFX | The post-trained checkpoint generated a two-second, non-silent stereo 44.1 kHz WAV through the desktop Growl preset on MPS. The preset used eight Ping-pong steps and guidance 1. The local checkpoint matches the hashes published for Hugging Face revision `05ca3857881c94a2b84026b1111c537d78f5f9f0`. |
| Desktop app | A native Tk integration run on the M4 Max used the verified trained checkpoint for generation, variation, interpolation, and batch rendering on MPS. It also exercised model blending with two loads of the same checkpoint, trimming, source selection from Preview, and WAV export. |
| Windows | Existing CUDA code is preserved. The RTX 5090 needs a compatible official Blackwell wheel and driver. Windows is outside this macOS lock and awaits a separate lock profile and hardware validation. |
| Training | Experimental output-block fine-tuning of a local Dance Diffusion checkpoint worked on MPS in float32. The original full-model training workflow remains unverified in the macOS runtime. |

TorchAudio 2.11.1 supports Torch 2.11 and later. Its file I/O uses TorchCodec. The Phase 2 WAV check uses SoundFile and validates TorchAudio resampling independently.

The in-memory PCM16 stereo WAV round trip, TorchAudio resampling, FFmpeg 9.0.1 decoding, and SDL dummy mixer checks passed. A later desktop test used CoreAudio and confirmed the playback channel was active while auditioning a cropped input. The desktop uses native file pickers, audio drop targets, and the V_CRASH schedule with a choice of DDIM or V_IPLMS. The remaining sampler choices and the legacy full-model trainer await restoration or validation.

Headless variation and interpolation passed the synthetic CPU and MPS tests. Both CLI modes also ran on MPS with the original U-Net and synthetic weights, producing 32,768-frame stereo PCM16 WAVs at 48 kHz from 24 kHz inputs. Audio decoding and resampling run on CPU before the model runs on the selected device.

The trained checkpoint passed restricted CPU deserialization and exact model key matching. The downloaded file matched the SHA-256 published in [Harmonai's Dance Diffusion notebook](https://github.com/Harmonai-org/sample-generator/blob/main/Dance_Diffusion.ipynb). With generic MPS fallback disabled, model parameters, buffers, and denoising tensors stayed on MPS in float32. The validation used the V_CRASH schedule with 32 requested DDIM steps and produced non-silent stereo PCM16 WAVs of 65,536 frames at 48 kHz. One synchronized run took 0.94 s to load and place the model, 9.50 s to generate a batch of two, 5.23 s for a variation, and 12.50 s for an interpolation. The last two used noise level 0.7. These are single-run observations, with no CPU performance comparison or Metal trace collected for this run.

On December 5, 2026, the desktop showed the first Tiny Audio WAV during a ten-render MPS batch. Stop cancelled the rest and kept the completed clip. The CPU and MPS regression suite passed 11 tests, including checks for cancellation during a denoising loop and cache invalidation when a checkpoint changes.

The GWF benchmark compares CPU and MPS in separate processes on the same M4 Max and reports timing and memory by render phase. See the [benchmark method and measured results](BENCHMARKS.md).

The Growl preset workflow was exercised through the desktop on MPS. The saved preset contained the original prompt and the actual seed for a random take, and loading it restored both with the current output folder. TkDND loaded on native macOS, and simulated drop callbacks accepted source, target, and folder paths containing spaces.

V_IPLMS passed the CPU and MPS regression suite and generated non-silent stereo 48 kHz WAVs with the local GWF checkpoint in all three desktop modes. The desktop smoke test used 65,536 frames and 16 requested steps with seed 42. Variation and Interpolation used noise level 0.7.

A native desktop test verified that a Small SFX render on MPS appeared in History after the app was reopened. Keeping the take saved a playable copy and restored its prompt and seed after the test’s original WAV was removed.

Two consecutive desktop renders with the same Small SFX checkpoint and seed reused one Metal worker and produced identical WAVs. Closing the desktop released the worker. A separate native MPS test confirmed that stopping a batch kept its completed WAV and that switching checkpoints loaded a new worker.

During an active Small SFX batch, the native window Close action stopped the job, preserved the completed WAV and its History entry, and released the worker. In a separate forced-crash test, killing the controlling process during inference caused the Metal worker to exit and remove its temporary staging folder. The completed WAV remained readable.

A fresh checkout of `c3a8688` installed both locked uv environments with its own Python and caches. The environment check passed with generic MPS fallback disabled. With the existing local Small SFX model made available to that checkout, the native desktop generated a non-silent two-second stereo WAV on MPS.

The local fine-tuning prototype used three Vextra-generated WAVs and the GWF output block. It saved after two MPS updates and resumed in a new process through step four. Output-block weights, Adam state, and the random generator state exactly matched an uninterrupted four-step run. The exported checkpoint loaded through the normal inference path and rendered a stereo 48 kHz WAV on MPS. This test verifies the training and resume path. See the [fine-tuning instructions](USER_GUIDE.md#try-an-experimental-local-fine-tune).
