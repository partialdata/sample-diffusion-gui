# Upstream source

This project is a fork of [Dion Timmer's Vextra Diffusion Toolkit](https://github.com/diontimmer/sample-diffusion-gui). The fork baseline is `b2ecd9854390ea7f3b004c585c7abe82a94900ec`. The local training code credits [Harmonai's sample-generator](https://github.com/Harmonai-org/sample-generator) and the trimming code credits Twobob.

Use these exact source baselines when restoring the inference integration. The desktop and headless paths reuse the repository's training U-Net and implement deterministic DDIM and improved pseudo linear multistep (IPLMS) sampling with the V_CRASH schedule. The IPLMS implementation follows the v-diffusion noise extrapolation equations and writes the first transfer in velocity form so the pure-noise endpoint stays finite in float32. Its runtime dependencies are supplied by the macOS lockfile.

| Component | Source baseline |
| --- | --- |
| Sample Diffusion request engine | [0729aaa3e1f77401008bcb89713beaeacde76781](https://github.com/sudosilico/sample-diffusion/tree/0729aaa3e1f77401008bcb89713beaeacde76781) |
| v-diffusion samplers | [439ed4caf765ec6f8fccb52213a859cac9e76d3b](https://github.com/crowsonkb/v-diffusion-pytorch/tree/439ed4caf765ec6f8fccb52213a859cac9e76d3b) |
| k-diffusion samplers | [0c6cc822e050e59d3e59128c57d350074969b267](https://github.com/crowsonkb/k-diffusion/tree/0c6cc822e050e59d3e59128c57d350074969b267) |

Preserve license notices when incorporating code. The Vextra baseline has README credits but no checked-in license text. Confirm the authoritative notice before redistribution. Code and checkpoint licenses are separate.

The Tiny drum engine uses the published `audio-diffusion-pytorch==0.1.3` and `a-unet==0.0.16` packages and the configuration and linear V-sampling schedule documented by [Christopher Landschoot's Tiny Audio Diffusion](https://github.com/crlandsc/tiny-audio-diffusion). That project credits Flavio Schneider and Archinet. Vextra reads the published configs as data and loads the EMA network tensors without importing the upstream training notebook.
