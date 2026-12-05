# Vextra Studio Windows handoff

## Start here

- Repository `https://github.com/partialdata/sample-diffusion-gui.git`
- Branch `feature/apple-silicon-support`
- Mac baseline `3d1246e187544079dbe39e326a2487139427e77b`
- Target Windows laptop with an NVIDIA RTX 5090

The goal is to modernize the original Vextra app with a cleaner interface and preserve its workflows. Studio uses Tauri, Svelte, and TypeScript for the interface and the shared local Python/PyTorch engine for rendering. The original UI remains in the checkout. Windows is the last major platform milestone. Windows setup and CUDA testing were deliberately deferred during the Mac work.

## Verified on Mac

- All 21 tests passed with Metal enabled. The Svelte type check, frontend build, and locked Rust check also passed.
- Studio supports Stable Audio 3 text prompts, Dance Diffusion generation, WAV and folder variation, two-source blending, generated tone inputs, Tiny Audio Diffusion drums, checkpoint merging, and importing local Dance Diffusion checkpoints.
- Native Mac checks covered prompt generation, GWF variation and blending, drum rendering, cancellation, opening an imported keeper after restart, one-click source playback, and the preset picker. Studio also supports selecting an output folder, loading older takes stored outside the project, and restoring preset settings.
- The waveform playhead and seek control share the Web Audio playback clock. System details are sampled on demand. Render progress uses the existing engine’s status messages.
- A Finder drag-and-drop pass and a launcher build from a fresh Mac checkout are still open. The launcher has been verified from the existing Mac checkout.

## Setup constraints

- Keep managed Python, virtual environments, caches, checkpoints, and default outputs inside the checkout wherever possible. Use `uv`, a local `.venv`, `pyproject.toml`, and a committed lock. Preserve macOS ARM64 setup and Metal acceleration while adding Windows support.
- Obtain explicit approval for global installs, system or driver changes, large checkpoint downloads, and pushes. Review `AGENTS.md` before editing. Keep checkpoints and generated WAVs out of Git.
- The current `uv.lock` and `pyproject.toml` environment selectors cover macOS ARM64. The separate Stable Audio runtime has its own lock and environment. Start with project-local setup for Windows before trying to launch Studio.
- Verify a Windows PyTorch wheel and installed driver support the RTX 5090 before pinning versions. Record the exact driver, wheel, and device reported by PyTorch. Keep explicit CUDA failure visible and report CPU fallback when **Automatic** selects it.

## Order of work on Windows

1. Check the Windows checkout, available tooling, NVIDIA driver, and GPU. Create a reproducible Windows environment while keeping the Mac lock reproducible.
2. Verify a small PyTorch CUDA operation and a headless Dance Diffusion render. Exercise CPU and the failure behavior for an unavailable explicitly requested accelerator.
3. Port Studio’s renderer process launch and local development entry point. The current Rust worker launches `bash scripts/uv-local.sh`, and Stable Audio’s worker uses a POSIX interpreter path and pipe. Treat Stable Audio portability as a separate test within the Windows milestone.
4. Validate Studio with the CUDA device, generation, WAV variation, blending, cancellation, and preview. Verify presets and keepers saved on Windows reopen.
5. Record verified setup commands and results in [Compatibility](COMPATIBILITY.md), and update the [User guide](USER_GUIDE.md) for any changed controls or setup.

The system snapshot and Finder reveal have Mac-specific paths. Keep these controls meaningful on Windows and verify file picking separately. Keep experimental fine-tuning opt-in and out of the baseline CUDA release checks.
