# Audio render benchmarks

## Reproduce the comparison

From the project root on an Apple Silicon Mac with the [local setup](../README.md#apple-silicon-development-setup) and the GWF checkpoint:

```sh
bash scripts/uv-local.sh run --offline --locked python -m scripts.benchmark_render \
  models/gwf-440k_48000_65536.ckpt --compare --threads 16
```

Add `--json` to capture exact times and per-phase memory in bytes. For a single backend, use `--device cpu` or `--device mps` in place of `--compare`. The `--threads` option sets PyTorch's CPU thread count for both runs. The benchmark writes WAVs under the project's temporary directory and removes them when each run ends.

`--compare` runs CPU first, then MPS, in separate Python processes. Each process measures one cold checkpoint load, followed by two warm renders with the loaded model still in memory. The OS file cache is shared across the processes. GPU work is synchronized at each timing boundary. The denoising measurement includes preparing the noise and schedule. Export measures level adjustment, transfer to CPU when needed, and writing the completed stereo PCM WAV. The fixed seed controls the workload on each backend, whose random number generators can produce different audio.

## M4 Max results

Measured December 5, 2026 on a MacBook Pro M4 Max with 128 GB unified memory, macOS 27.2.1, Python 3.12.14, and PyTorch 2.15.0. The workload was one 65,536-frame clip at 48 kHz (1.365 seconds), 32 DDIM steps with the V_CRASH schedule, float32, and seed 42. PyTorch used 16 CPU threads, and generic MPS-to-CPU fallback was disabled. The generated audio tensor was checked against the selected device.

The local checkpoint `gwf-440k_48000_65536.ckpt` has SHA-256 `48caefdcbb7b15e1a0b3d08587446936302535de74b0e05e0d61beba865ba00a`.

| Measurement | CPU | Metal (MPS) |
| --- | ---: | ---: |
| Cold checkpoint load | 0.818 s | 1.027 s |
| Cold denoising | 17.959 s | 6.781 s |
| Median warm denoising | 18.077 s | 6.641 s |
| Median warm WAV export | 1.47 ms | 4.22 ms |
| Peak process RSS | 3.559 GiB | 3.564 GiB |
| Largest observed live MPS tensor allocation | — | 0.826 GiB |
| Largest observed Metal-driver allocation | — | 1.573 GiB |

Metal delivered **2.72× the CPU denoising speed** for this workload (median CPU time divided by median Metal time). Warm checkpoint cache lookups took less than 0.1 ms on both backends.

**Peak RSS** is the operating system’s high-water mark for resident process memory, including the Python runtime and checkpoint loading. It reached its final value during the cold load for both backends. MPS tensor and driver figures are live readings taken after synchronized stages. The driver figure includes cached allocations and framework allocations. Short-lived GPU peaks between measurements can be missed. On unified memory these figures can overlap, so report them separately from RSS and from each other. [PyTorch MPS tensor memory](https://docs.pytorch.org/docs/stable/generated/torch.mps.current_allocated_memory.html) · [PyTorch Metal-driver memory](https://docs.pytorch.org/docs/stable/generated/torch.mps.driver_allocated_memory.html)

## Faster previews and batch throughput

On the same M4 Max, repeat the command with `--device mps` in place of `--compare`. Add `--steps 16` for the preview run or `--batch-size 2` for the throughput run. Checkpoint, sample format, seed, and CPU thread count match the comparison above.

| GWF workload on Metal | Median warm denoising per batch | Denoising per clip | Largest observed Metal-driver allocation |
| --- | ---: | ---: | ---: |
| 32 steps, one clip | 6.64 s | 6.64 s | 1.57 GiB |
| 16 steps, one clip | 3.34 s | 3.34 s | 1.57 GiB |
| 32 steps, two clips | 9.32 s | 4.66 s | 2.58 GiB |

At 32 steps, generating two clips together reduced the time per clip by about 30% compared with two separate warm runs. The shorter preview run measured performance only. Listen to the result before choosing the step count for export.

## Stable Audio desktop cache

On the same Mac and backend, a fresh post-trained Small SFX worker took **4.97 s** to load and render one two-second clip. The first render in a desktop session took **4.07 s**. Two repeats in that session took **0.553 s** and **0.550 s**, about **7.4× faster** than the first session render. This measures total job time through WAV export, with eight Ping-pong steps and seed 42. The WAVs from the fresh and warm jobs matched byte for byte.

Stopping a warm batch kept its completed WAV and released the worker. The next render loaded from scratch and produced the same fixed-seed WAV. Switching between the post-trained and Base checkpoints also caused a fresh load.
