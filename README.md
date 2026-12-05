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

The legacy launcher directs macOS users to this setup. GUI startup and model inference still require the compatibility work described in [Compatibility](docs/COMPATIBILITY.md) and [Upstream source](docs/UPSTREAM.md).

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



