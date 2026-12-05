"""Desktop dispatch for the project-local Stable Audio 3 runtime."""

from contextlib import suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Lock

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


def _checkpoint_key(folder, device):
    folder = folder.resolve()
    encoder = folder / "t5gemma-b-b-ul2"
    paths = [folder / "model.safetensors", folder / "model_config.json"]
    paths.extend(path for path in sorted(encoder.iterdir()) if path.is_file())
    identity = []
    for path in paths:
        stat = path.stat()
        identity.append((path.resolve(), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return folder, device, tuple(identity)


class StableWorker:
    """Serve sequential render requests with one checkpoint in an offline child process."""

    def __init__(self, root):
        self.root = root
        self._lock = Lock()
        self._process = None
        self._log = None
        self._key = None
        self._watch_write_fd = None

    def _start(self, folder, device):
        key = _checkpoint_key(folder, device)
        if self._key == key and self._process is not None and self._process.poll() is None:
            return self._process, True
        self._stop()

        python = self.root / "runtimes" / "stable-audio" / ".venv" / "bin" / "python"
        if not python.is_file():
            raise RuntimeError("Run bash scripts/uv-local.sh --stable-audio sync --locked to set up Stable Audio.")
        scratch = self.root / "tmp"
        scratch.mkdir(exist_ok=True)
        cache = self.root / ".uv-cache"
        hf_cache = cache / "huggingface"
        environment = dict(
            os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            HF_HOME=str(hf_cache), HF_HUB_CACHE=str(hf_cache / "hub"), HF_ASSETS_CACHE=str(hf_cache / "assets"),
            XDG_CACHE_HOME=str(cache / "xdg"), XDG_CONFIG_HOME=str(cache / "config"),
            TORCH_HOME=str(cache / "torch"), TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
            TMPDIR=str(scratch), PYTHONNOUSERSITE="1", HF_HUB_DISABLE_TELEMETRY="1",
        )
        log = tempfile.TemporaryFile(dir=scratch)
        read_fd, write_fd = os.pipe()
        environment["VEXTRA_STABLE_WATCH_FD"] = str(read_fd)
        try:
            self._process = subprocess.Popen(
                [str(python), "-m", "scripts.stable_audio_worker"],
                cwd=self.root, env=environment, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", pass_fds=(read_fd,),
            )
        except OSError:
            os.close(write_fd)
            log.close()
            raise
        finally:
            os.close(read_fd)
        self._watch_write_fd = write_fd
        self._log = log
        self._key = key
        return self._process, False

    def close(self):
        with self._lock:
            self._stop()

    def abort(self):
        # A closing Tk window must not wait on a background callback to that window.
        process = self._process
        if process is not None and process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()

    def _stop(self, *, terminate=False):
        process = self._process
        if process is None:
            return
        try:
            if terminate and process.poll() is None:
                process.terminate()
            with suppress(OSError):
                process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            os.close(self._watch_write_fd)
            self._log.close()
            self._watch_write_fd = None
            self._process = self._log = self._key = None

    def _error_detail(self, process):
        end = self._log.seek(0, os.SEEK_END)
        self._log.seek(max(0, end - 8192))
        lines = self._log.read().decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else f"Worker exit code {process.returncode}"

    def render(self, job, backend, output, progress, file_ready, cancel):
        stop = cancel if cancel is not None else Event()
        with self._lock:
            if stop.is_set():
                return 0, True
            return self._render(job, backend, output, progress, file_ready, stop)

    def _render(self, job, backend, output, progress, file_ready, stop):
        total = job.loops * job.batch_size
        published = set()
        stopped = False
        with tempfile.TemporaryDirectory(prefix=".stable-", dir=output) as directory:
            staging = Path(directory)
            request = dict(
                model_folder=str(job.model.resolve()), staging=directory, device=backend.device.type,
                prompt=job.stable.prompt, duration=job.stable.duration, steps=job.stable.steps,
                guidance=job.stable.model.guidance, sampler=job.stable.model.sampler,
                loops=job.loops, batch_size=job.batch_size, seed=job.seed,
                normalize=job.normalize, tame=job.tame,
            )
            status_path = staging / "status"
            done_path = staging / "done"
            process, reused = self._start(job.model, backend.device)
            initial = f"Using loaded Stable Audio on {backend.device}" if reused else "Starting Stable Audio"
            last_progress = None

            def publish():
                nonlocal last_progress
                for path in sorted(set(output.glob("*.wav")) - published):
                    published.add(path)
                    if file_ready is not None:
                        file_ready(path)
                status = status_path.read_text(encoding="utf-8") if status_path.is_file() else initial
                message = f"Saved {len(published)}/{total} • {status}"
                if message != last_progress:
                    progress(message)
                    last_progress = message

            try:
                publish()
                try:
                    process.stdin.write(json.dumps(request) + "\n")
                    process.stdin.flush()
                except BrokenPipeError as error:
                    detail = self._error_detail(process)
                    raise RuntimeError(f"Stable Audio failed on {backend.device}: {detail}") from error
                while not done_path.is_file() and process.poll() is None:
                    if stop.wait(0.05):
                        if not done_path.is_file():
                            self._stop(terminate=True)
                            stopped = True
                        break
                    publish()
                publish()
                if not stopped:
                    if not done_path.is_file():
                        detail = self._error_detail(process)
                        raise RuntimeError(f"Stable Audio failed on {backend.device}: {detail}")
                    if len(published) != total:
                        raise RuntimeError(f"Stable Audio returned {len(published)} of {total} expected WAVs.")
            except Exception:
                self._stop(terminate=True)
                raise
        return len(published), stopped and len(published) < total


def render_stable(root, job, backend, output, progress, file_ready, cancel):
    worker = StableWorker(root)
    try:
        return worker.render(job, backend, output, progress, file_ready, cancel)
    finally:
        worker.close()
