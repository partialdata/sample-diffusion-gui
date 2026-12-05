"""Render Stable Audio WAVs in the isolated inference environment."""

import json
import os
from pathlib import Path
from secrets import randbits
import shutil
import sys
from threading import Lock, Thread


class ParentWatch:
    """Exit when the desktop closes its pipe, even during inference."""

    def __init__(self):
        self.io_lock = Lock()
        self.staging = None
        fd = os.environ.get("VEXTRA_STABLE_WATCH_FD")
        if fd is not None:
            Thread(target=self._watch, args=(int(fd),), daemon=True).start()

    def _watch(self, fd):
        # Only the desktop owns the write end, so EOF also arrives on a crash.
        try:
            with os.fdopen(fd, "rb") as lifeline:
                lifeline.read(1)
            # Don't delay releasing the GPU if an interrupted write is stuck.
            if self.io_lock.acquire(timeout=0.5) and self.staging is not None:
                shutil.rmtree(self.staging, ignore_errors=True)
        finally:
            os._exit(0)


def report(staging, message):
    partial = staging / "status.partial"
    partial.write_text(message, encoding="utf-8")
    partial.replace(staging / "status")


def load_model(folder, device):
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.loading_utils import load_diffusion_cond

    config = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
    for conditioner in config["model"]["conditioning"]["configs"]:
        if conditioner["type"] == "t5gemma":
            settings = conditioner["config"]
            settings["model_path"] = str(folder / "t5gemma-b-b-ul2")
            settings.pop("repo_id", None)
            settings.pop("subfolder", None)
    diffusion = load_diffusion_cond(config, str(folder / "model.safetensors"), device=device, model_half=False)
    diffusion.use_lora = False
    diffusion.lora_names = []
    return StableAudioModel(diffusion, config, device, False), config


def generate_wavs(job, model, config, staging, device, parent):
    import torch

    from utility.inference import write_wav
    from utility.render import set_export_level

    for batch in range(1, job["loops"] + 1):
        seed = randbits(63) if job["seed"] == -1 else job["seed"]
        with parent.io_lock:
            report(staging, f"Batch {batch}/{job['loops']} on {device} • seed {seed}")
        audio = model.generate(
            prompt=job["prompt"], duration=job["duration"], steps=job["steps"],
            cfg_scale=job["guidance"], sampler_type=job["sampler"],
            seed=seed, batch_size=job["batch_size"], sample_size=config["sample_size"], disable_tqdm=True,
        )
        if not torch.isfinite(audio).all() or audio.abs().amax() <= 1 / 32768:
            raise RuntimeError("Stable Audio produced invalid or silent audio.")
        for number, sample in enumerate(audio, 1):
            name = f"{batch:02d}_01_{number:02d}_{seed}"
            audio_cpu = set_export_level(sample, normalize=job["normalize"], tame=job["tame"]).cpu()
            with parent.io_lock:
                partial = staging / f"{name}.partial"
                write_wav(partial, audio_cpu, config["sample_rate"])
                partial.rename(staging.parent / f"{name}.wav")


def main():
    parent = ParentWatch()
    checkpoint = None
    for line in sys.stdin:
        job = json.loads(line)
        staging = Path(job["staging"])
        with parent.io_lock:
            parent.staging = staging
        requested = (Path(job["model_folder"]), job["device"])
        if checkpoint is None:
            from utility.device import select_device

            folder, target = requested
            device = str(select_device(target).device)
            with parent.io_lock:
                report(staging, f"Loading Stable Audio on {device}")
            model, config = load_model(folder, device)
            checkpoint = requested
        elif checkpoint != requested:
            raise ValueError("The worker accepts only requests for its loaded checkpoint and device.")
        generate_wavs(job, model, config, staging, device, parent)
        with parent.io_lock:
            (staging / "done").touch()


if __name__ == "__main__":
    main()
