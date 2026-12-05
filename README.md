# sample-diffusion-gui/Vextra Diffusion Toolkit

GUI toolkit for Dance Diffusion audio generation, variations, interpolation, and model utilities.

### Apple Silicon development setup

Open a native ARM64 shell with `uv` (0.12.5 was used to create this environment) and an existing `ffmpeg` on PATH. The setup uses uv's managed Python and prebuilt wheels. Run from the repository root:

```sh
bash scripts/setup-macos.sh
bash scripts/uv-local.sh run --no-sync python scripts/check_environment.py
```

Use `scripts/uv-local.sh` for this project's uv commands so Python, its packages, caches, and temporary files stay in the checkout. The setup reads `.python-version` and installs from `uv.lock`. The smoke check uses synthetic data. The lock currently covers ARM64 macOS.

Local setup data lives in `.venv/`, `.uv-python/`, `.uv-cache/`, and `tmp/`. These are disposable and can be removed when retiring the checkout. Keep personal checkpoints in `models/`, data in `datasets/`, and generated audio in `output/`. Back those up separately if needed.

The legacy launcher directs macOS users to this setup. The headless preview has been validated with Harmonai's trained `jmann-small-190k` checkpoint. GUI startup is pending validation. See [Compatibility](docs/COMPATIBILITY.md) and [Upstream source](docs/UPSTREAM.md).

### Headless generation preview

The headless command supports deterministic DDIM generation, variation, and interpolation with the original stereo Dance Diffusion U-Net. Supply a local checkpoint with compatible EMA weights, and set the frame count and sample rate to that model's native values. For example, with a 65,536-frame, 48 kHz checkpoint:

```sh
bash scripts/uv-local.sh run --offline --no-sync python -m scripts.generate_sample \
  models/your-model.ckpt output/sample.wav --device mps \
  --frames 65536 --sample-rate 48000 --steps 20 --seed 42
```

Add `--source inputs/source.wav` for a variation. For interpolation, also add `--target inputs/target.wav --position 0.5`. Use `--noise-level` to control how far the sampler moves from the input audio. Mono is duplicated to stereo, and inputs are resampled and cropped or padded to the model's chunk size.

`--device auto` selects the available GPU backend or logs its move to CPU. An explicit GPU selection fails if unavailable. MPS uses float32 with generic CPU fallback disabled. Some legacy checkpoints contain serialized objects that restricted loading rejects. Use weights with a supported tensor-only state dictionary and plain metadata.

Run the synthetic CPU tests with `bash scripts/uv-local.sh run --offline --no-sync python -m unittest discover -s tests -v`. Set `TEST_MPS=1` for the same suite in a shell with Metal access.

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



