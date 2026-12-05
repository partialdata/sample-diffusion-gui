# sample-diffusion-gui/Vextra Diffusion Toolkit

GUI toolkit for Dance Diffusion audio generation, variations, interpolation, and model utilities.

Start with the [Vextra user guide](docs/USER_GUIDE.md) for text prompts, WAV variations, interpolation, drums, and saving presets.

### Apple Silicon development setup

Open a native ARM64 shell with `uv` (0.12.5 was used to create this environment) and an existing `ffmpeg` on PATH. The setup uses uv's managed Python and prebuilt wheels. Run from the repository root:

```sh
bash scripts/setup-macos.sh
bash scripts/uv-local.sh run --no-sync python scripts/check_environment.py
```

Use `scripts/uv-local.sh` for this project's uv commands so Python, its packages, caches, and temporary files stay in the checkout. The setup reads `.python-version` and installs from `uv.lock`. The smoke check uses synthetic data. The lock currently covers ARM64 macOS.

Local setup data lives in `.venv/`, `.uv-python/`, `.uv-cache/`, and `tmp/`. These are disposable and can be removed when retiring the checkout. Keep personal checkpoints in `models/`, data in `datasets/`, generated audio in `output/`, and named keeper copies and take history in `takes/`. Back those up separately if needed.

After setup, open the desktop app with `bash start_unix.sh`. Select a checkpoint from the Model File list or add a local `.ckpt` using the Importer tab. Choose **mps** in Compute Backend to require Metal, then select a mode and click **Generate**. Use the Additional Settings tab to choose source and target audio. The Preview panel selects the first generated WAV so you can play or export it. **Normalize WAV** improves the audition level and is enabled by default. Disable it to preserve raw output levels, and disable **Extra headroom** for unity gain. Application preferences live in the checkout's `config/local-settings.json`.

During a batch, the status line shows how many WAVs have been saved and Preview lists each file as it finishes. Click **Stop** to end the current job and keep the completed WAVs. Closing the window also stops an active render and keeps completed files. Vextra reuses the last loaded checkpoint across renders on the same backend, including Stable Audio.

Drop a file onto **Input Audio Path** or **Interpolation Target**, or drop a folder onto **Input Folder for Variation**. Use **Play Source Slice** and **Play Target Slice** to hear the audio that goes into inference at the current crop offset and chunk size. The offset is measured in frames after resampling to the model sample rate. For a variation folder, the preview plays the first eligible file in filename order.

Dance Diffusion defaults to deterministic DDIM with the V_CRASH schedule. Select **V_IPLMS** in **Sampler Settings** to try the original Vextra sampler for Generation, Variation, or Interpolation. A saved render preset includes this choice. The desktop also lists the four Tiny Audio Diffusion drum models for Generation. Select a Tiny model to use its native 44.1 kHz, 32,768-frame format and linear sampling schedule. Keep each Tiny checkpoint paired with its original `config.yaml` under `models/tiny-audio-diffusion/`. See [Compatibility](docs/COMPATIBILITY.md) and [Upstream source](docs/UPSTREAM.md).

### Vextra Studio development

Vextra Studio is the Tauri, Svelte, and TypeScript desktop interface for Vextra’s Stable Audio, Dance Diffusion, and Tiny Audio Diffusion workflows. Run it from the checkout with an existing Node.js 22.12+ (or supported newer LTS), Rust/Cargo, and Xcode command-line tools. Complete the Apple Silicon setup above and install the local model files you want to use.

```sh
bash scripts/desktop-dev.sh setup
bash scripts/desktop-dev.sh dev
```

To launch without a dev server, double-click **Open Vextra.command** in Finder. The first launch builds a local Mac app inside `desktop/src-tauri/target/`. Run `bash scripts/desktop-dev.sh app` to rebuild it after updating the UI.

Use `bash scripts/desktop-dev.sh check` for the Svelte type check, frontend build, and locked Rust check. npm and Cargo dependencies and build files stay in `.npm-cache/`, `.cargo-cache/`, `desktop/node_modules/`, `desktop/dist/`, and `desktop/src-tauri/target/`. Python continues to use the repository's uv environments. See the [Studio workflow](docs/USER_GUIDE.md#open-vextra-studio) for the controls.

Verified on Apple Silicon with Stable Audio 3 Small SFX, GWF WAV variation and interpolation, and Tiny Audio Diffusion drums. Studio’s render bridge also passed source audition, preset round-trip, WAV export, and local checkpoint import checks. The local Mac launcher was verified with external WAV import, Metal variation and blending, cancellation, and reopening an imported keeper after restart. Windows and CUDA validation are pending.

See the [Windows handoff](docs/WINDOWS_HANDOFF.md) when moving development to the RTX 5090 laptop.

### Generate sound effects from a text prompt

Set up the optional runtime once with `bash scripts/uv-local.sh --stable-audio sync --locked`. Its separate `runtimes/stable-audio/.venv/` uses the upstream PyTorch version and shares the repository's uv cache and managed Python. Generation runs offline with each checkpoint, config, and T5Gemma text encoder in its model directory under `models/`. Use `stable-audio-3-small-sfx/` for the post-trained checkpoint and `stable-audio-3-small-sfx-base/` for Base.

Click **Growl Preset** in Main Settings to set up a single two-second render. The preset prefers **Stable Audio 3 — Small SFX** when installed, using the post-trained defaults of 8 steps, Ping-pong sampling, and guidance 1. If only **Small SFX (Base)** is installed, it uses 50 steps, Euler sampling, and guidance 7. Choose **mps** for Metal, edit the text prompt, and click **Generate**. Use seed **−1** to try different takes. [Small SFX model card](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) · [Small SFX Base model card](https://huggingface.co/stabilityai/stable-audio-3-small-sfx-base)

When you find a keeper, select it in Preview and click **Save Preset**. This saves the settings used for that render, including the actual seed even if you started with seed **−1**. Presets default to the project-local `presets/` folder. **Load Preset** restores the render controls with your current output folder. For a batch, the JSON also records the take's position in the batch.

### Headless generation preview

The headless command supports generation, variation, and interpolation with the original stereo Dance Diffusion U-Net. Add `--sampler V_IPLMS` to select the original Vextra sampler. Supply a local checkpoint with compatible EMA weights, and set the frame count and sample rate to that model's native values. For example, with a 65,536-frame, 48 kHz checkpoint:

```sh
bash scripts/uv-local.sh run --offline --no-sync python -m scripts.generate_sample \
  models/your-model.ckpt output/sample.wav --device mps \
  --frames 65536 --sample-rate 48000 --steps 20 --seed 42
```

Add `--source inputs/source.wav` for a variation. For interpolation, also add `--target inputs/target.wav --position 0.5`. Use `--noise-level` to control how far the sampler moves from the input audio. Mono is duplicated to stereo, and inputs are resampled and cropped or padded to the model's chunk size.

`--device auto` selects the available GPU backend or logs its move to CPU. An explicit GPU selection fails if unavailable. MPS uses float32 with generic CPU fallback disabled. Some legacy checkpoints contain serialized objects that restricted loading rejects. Use weights with a supported tensor-only state dictionary and plain metadata.

Run the synthetic CPU tests with `bash scripts/uv-local.sh run --offline --no-sync python -m unittest discover -s tests -v`. Set `TEST_MPS=1` for the same suite in a shell with Metal access.

To compare CPU and Metal on GWF, including checkpoint loading, denoising, WAV export, and memory, run:

```sh
bash scripts/uv-local.sh run --offline --locked python -m scripts.benchmark_render \
  models/gwf-440k_48000_65536.ckpt --compare --threads 16
```

Use `--device mps` for a Metal-only run or add `--json` to capture the per-phase measurements. See the [benchmark method and results](docs/BENCHMARKS.md).

The [experimental fine-tuning workflow](docs/USER_GUIDE.md#try-an-experimental-local-fine-tune) trains the output block of a local Dance Diffusion checkpoint on Apple Silicon and supports saving and resuming from project-local state.

### Original toolkit features

Includes additional features such as:<br>
- Model merging
- Instant input load for variation
- Batch looping
- Local model training
- Input Wave Generation
- Model Trimming

Features are made accessible through an extension API; look in the extensions folder for examples!

## Note:
- Local Model Training is not recommended for systems with less than 8GB of VRAM.
- Please import your models through the included model importer. This ensures the models are trimmed and have the correct format for the filenames for use in     auto-complete.
- ```launch_script.py``` can be ran directly from your python interpreter if you do not want to use a venv.

![alt text](https://www.dropbox.com/s/p409s4n4w1jkf4b/vextrasamplediffusion.png?raw=1 "Sample Diffusion")<br>



## Citation

Various libs and snippets taken from:<br>
https://github.com/Harmonai-org/sample-generator<br>
https://github.com/sudosilico/sample-diffusion<br>

Special Thanks to:<br>
https://github.com/twobob<br>
https://github.com/zqevans<br>
https://github.com/drscotthawley<br>



