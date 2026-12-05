"""Desktop dispatch for the project-local Stable Audio 3 runtime."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event

BASE_LABEL = "Stable Audio 3 — Small SFX (Base)"
POST_TRAINED_LABEL = "Stable Audio 3 — Small SFX"
SAMPLE_RATE = 44100


@dataclass(frozen=True)
class StableModel:
    directory: str
    default_steps: int
    guidance: float
    sampler: str


STABLE_MODELS = {
    POST_TRAINED_LABEL: StableModel("stable-audio-3-small-sfx", 8, 1.0, "pingpong"),
    BASE_LABEL: StableModel("stable-audio-3-small-sfx-base", 50, 7.0, "euler"),
}


@dataclass(frozen=True)
class StablePrompt:
    prompt: str
    duration: float
    steps: int
    model: StableModel


def installed_stable_models(model_folder):
    required = (
        "model.safetensors", "model_config.json", "t5gemma-b-b-ul2/config.json",
        "t5gemma-b-b-ul2/model.safetensors", "t5gemma-b-b-ul2/tokenizer.json",
    )
    installed = {}
    for label, model in STABLE_MODELS.items():
        folder = model_folder / model.directory
        if all((folder / name).is_file() for name in required):
            installed[label] = folder
    return installed


def render_stable(root, job, backend, output, progress, file_ready, cancel):
    python = root / "runtimes" / "stable-audio" / ".venv" / "bin" / "python"
    if not python.is_file():
        raise RuntimeError("Run bash scripts/uv-local.sh --stable-audio sync --locked to set up Stable Audio.")

    stop = cancel if cancel is not None else Event()
    total = job.loops * job.batch_size
    count = 0
    stopped = False
    hf_cache = root / ".uv-cache" / "huggingface"
    environment = dict(
        os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(hf_cache), HF_HUB_CACHE=str(hf_cache / "hub"), HF_ASSETS_CACHE=str(hf_cache / "assets"),
        XDG_CACHE_HOME=str(root / ".uv-cache" / "xdg"),
        XDG_CONFIG_HOME=str(root / ".uv-cache" / "config"),
        TORCH_HOME=str(root / ".uv-cache" / "torch"),
        TORCHINDUCTOR_CACHE_DIR=str(root / ".uv-cache" / "torchinductor"),
        TMPDIR=str(root / "tmp"), PYTHONNOUSERSITE="1", HF_HUB_DISABLE_TELEMETRY="1",
    )
    scratch = root / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stable-", dir=output) as directory:
        staging = Path(directory)
        request = dict(
            model_folder=str(job.model.resolve()), staging=directory, device=backend.device.type,
            prompt=job.stable.prompt, duration=job.stable.duration, steps=job.stable.steps,
            guidance=job.stable.model.guidance, sampler=job.stable.model.sampler,
            loops=job.loops, batch_size=job.batch_size, seed=job.seed, normalize=job.normalize, tame=job.tame,
        )
        status_path = staging / "status"
        last_progress = None

        def publish():
            nonlocal count, last_progress
            for path in sorted(staging.glob("*.wav")):
                destination = output / path.name
                path.rename(destination)
                count += 1
                if file_ready is not None:
                    file_ready(destination)
            status = status_path.read_text(encoding="utf-8") if status_path.is_file() else "Starting Stable Audio"
            message = f"Saved {count}/{total} • {status}"
            if message != last_progress:
                progress(message)
                last_progress = message

        with tempfile.TemporaryFile(dir=scratch) as inputs, tempfile.TemporaryFile(dir=scratch) as log:
            inputs.write(json.dumps(request).encode("utf-8"))
            inputs.seek(0)
            process = subprocess.Popen(
                [str(python), "-m", "scripts.stable_audio_worker"],
                cwd=root, env=environment, stdin=inputs, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                while process.poll() is None:
                    if stop.wait(0.1):
                        stopped = True
                        break
                    publish()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            publish()
            if process.returncode and not stopped:
                end = log.seek(0, os.SEEK_END)
                log.seek(max(0, end - 8192))
                lines = log.read().decode(errors="replace").strip().splitlines()
                detail = lines[-1] if lines else f"Worker exit code {process.returncode}"
                raise RuntimeError(f"Stable Audio failed on {backend.device}: {detail}")
            if not stopped and count != total:
                raise RuntimeError(f"Stable Audio returned {count} of {total} expected WAVs.")
    return count, stopped and count < total
