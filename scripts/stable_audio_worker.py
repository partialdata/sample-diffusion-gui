"""Render Stable Audio WAVs in the isolated inference environment."""

import json
from pathlib import Path
from secrets import randbits
import sys

import torch
from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_diffusion_cond

from utility.device import select_device
from utility.inference import write_wav
from utility.render import set_export_level


def main():
    job = json.load(sys.stdin)
    folder = Path(job["model_folder"])
    staging = Path(job["staging"])
    backend = select_device(job["device"])
    config = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
    for conditioner in config["model"]["conditioning"]["configs"]:
        if conditioner["type"] == "t5gemma":
            settings = conditioner["config"]
            settings["model_path"] = str(folder / "t5gemma-b-b-ul2")
            settings.pop("repo_id", None)
            settings.pop("subfolder", None)
    device = str(backend.device)
    def report(message):
        partial = staging / "status.partial"
        partial.write_text(message, encoding="utf-8")
        partial.replace(staging / "status")

    report(f"Loading Stable Audio on {device}")
    diffusion = load_diffusion_cond(config, str(folder / "model.safetensors"), device=device, model_half=False)
    diffusion.use_lora = False
    diffusion.lora_names = []
    model = StableAudioModel(diffusion, config, device, False)
    rate = config["sample_rate"]

    for batch in range(1, job["loops"] + 1):
        seed = randbits(63) if job["seed"] == -1 else job["seed"]
        report(f"Batch {batch}/{job['loops']} on {device} • seed {seed}")
        audio = model.generate(
            prompt=job["prompt"], duration=job["duration"], steps=job["steps"],
            cfg_scale=job["guidance"], sampler_type=job["sampler"],
            seed=seed, batch_size=job["batch_size"], sample_size=config["sample_size"], disable_tqdm=True,
        )
        if not torch.isfinite(audio).all() or audio.abs().amax() <= 1 / 32768:
            raise RuntimeError("Stable Audio produced invalid or silent audio.")
        for number, sample in enumerate(audio, 1):
            path = staging / f"{batch:02d}_01_{number:02d}_{seed}.wav"
            partial = path.with_suffix(".partial")
            write_wav(partial, set_export_level(sample, normalize=job["normalize"], tame=job["tame"]), rate)
            partial.rename(path)


if __name__ == "__main__":
    main()
