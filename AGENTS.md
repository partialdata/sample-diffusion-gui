# Sample Diffusion GUI

- Keep the existing Dance Diffusion workflow and GUI layout where practical.
- Use the repository's uv wrapper for setup and development. Keep the managed interpreter, virtual environment, caches, model weights, datasets, and outputs inside the project.
- Obtain explicit approval before installing global or Homebrew packages, downloading large checkpoints, changing files outside this repository, or pushing.
- Start MPS inference in float32. An explicit GPU request must fail clearly if unavailable. Report any CPU fallback.
- Load checkpoint data on CPU with restricted deserialization and validate tensors before placement. Treat extensions as executable code. Keep training and telemetry opt-in.
- Keep changes focused and preserve upstream credits and license notices. Record verified platform and workflow results in the README or linked documentation.
- Update [the Vextra user guide](docs/USER_GUIDE.md) in the same change whenever desktop controls, defaults, setup, or user workflows change.
