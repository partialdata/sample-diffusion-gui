"""Serve the native Vextra studio over JSON lines on a private process pipe."""

import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread

import soundfile as sf
import yaml

from utility.inference import native_frames, write_wav
from utility.render import ROOT, RenderModelCache, create_job, filename_part, import_checkpoint, render
from utility.render_settings import DEFAULTS, GROWL, growl_controls, model_choices, preset_controls, source_slice, take_preset
from utility.stable_audio import SAMPLE_RATE, STABLE_MODELS, installed_stable_models
from utility.take_history import TakeHistory
from utility.tiny_audio import installed_tiny_models

logger = logging.getLogger(__name__)
MAX_PREVIEW_BYTES = 32 * 1024 * 1024  # Matches the desktop IPC preview limit.
LONG_PREVIEW_SECONDS = 30


def describe_take(take):
    file = take.audio.resolve()
    path = file if file.is_file() else None
    settings = take.preset["settings"]
    model = str(settings.get("model") or "")
    prompt = settings.get("text_prompt")
    prompt = prompt.strip() if model in STABLE_MODELS and isinstance(prompt, str) else ""
    return {
        "id": take.folder.name,
        "title": take.name or prompt.split(".")[0] or take.title,
        "prompt": prompt,
        "seed": str(settings.get("seed") or ""),
        "model": model,
        "created": take.created // 1_000_000,
        "kept": bool(take.name),
        "path": str(path) if path else None,
    }


def prepare_preview(path, scratch):
    """Return a path for the local WAV reader and the duration if preview was limited."""
    path = path.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".wav":
        raise ValueError("Choose a take with a WAV file.")
    size = path.stat().st_size
    if size <= MAX_PREVIEW_BYTES and path.is_relative_to(ROOT):
        return path, None

    destination = Path(scratch) / "preview.wav"
    with TemporaryDirectory(dir=scratch) as stage:
        staged = Path(stage) / "preview.wav"
        seconds = None
        if size <= MAX_PREVIEW_BYTES:
            shutil.copyfile(path, staged)
        else:
            with sf.SoundFile(path) as audio:
                frames = min(audio.samplerate * LONG_PREVIEW_SECONDS,
                             (MAX_PREVIEW_BYTES - 4096) // (audio.channels * 2))
                preview = audio.read(frames, dtype="float32", always_2d=True)
                sf.write(staged, preview, audio.samplerate, subtype="PCM_16")
                if frames < audio.frames:
                    seconds = len(preview) / audio.samplerate
        staged.replace(destination)
    return destination, seconds


def catalog(folder):
    models = [dict(id=label, kind="stable", steps=STABLE_MODELS[label].default_steps, rate=SAMPLE_RATE,
                   frames=0) for label in installed_stable_models(folder)]
    for name in model_choices(folder):
        try:
            _, rate, frames = Path(name).stem.rsplit("_", 2)
            rate, frames = int(rate), native_frames(frames)
            if rate <= 0:
                raise ValueError("Invalid sample rate")
        except ValueError:
            rate, frames = 48000, 65536
        models.append(dict(id=name, kind="dance", steps=32, rate=rate, frames=frames))
    models.extend(dict(id=label, kind="tiny", steps=32, rate=model.sample_rate, frames=model.frames)
                  for label, model in installed_tiny_models(folder).items())
    return models


def controls(values):
    if not isinstance(values, dict) or any(key not in DEFAULTS or type(value) is not type(DEFAULTS[key])
                                         for key, value in values.items()):
        raise ValueError("Invalid Studio settings.")
    settings = DEFAULTS | values
    output = settings["output_path"].strip()
    if not output:
        raise ValueError("Choose an output folder.")
    path = (ROOT / Path(output).expanduser()).resolve()
    return settings | {"output_path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)}


def serve(stream):
    emit_lock = Lock()
    takes_lock = Lock()
    cache = RenderModelCache()
    history = TakeHistory(ROOT)
    preferences = ROOT / "config" / "local-studio-settings.json"
    defaults = DEFAULTS | {"device": "mps", "text_prompt": GROWL["text_prompt"]}
    config = yaml.safe_load((ROOT / "config" / "guiconfig.yaml").read_text(encoding="utf-8"))
    model_folder = ROOT / config["model_folder"]
    scratch = TemporaryDirectory(prefix="studio-audition-", dir=ROOT / "tmp")
    takes = {take.folder.name: take for take in history.load()}
    thread = None
    stop = None

    def emit(event, **data):
        with emit_lock:
            try:
                print(json.dumps({"event": event, **data}, allow_nan=False), file=stream, flush=True)
            except BrokenPipeError:
                # The desktop can close while a cancelled render is finalizing.
                pass

    def generate(job, settings, cancel):
        def save_take(path):
            take = history.new_take(path, take_preset(path, settings))
            with takes_lock:
                history.save(take)
                takes[take.folder.name] = take
            emit("take", take=describe_take(take))

        try:
            result = render(job, lambda status: emit("progress", status=status),
                            cancel=cancel, file_ready=save_take, cache=cache,
                            backend_ready=lambda backend: emit("backend", backend=backend))
            emit("finished", backend=result.backend, count=result.count, cancelled=result.cancelled)
        except Exception as error:
            logger.exception("Render failed")
            emit("error", request="generate", message=str(error))

    def add_model(request):
        try:
            source = Path(request["path"])
            if source.suffix.lower() != ".ckpt" or not source.is_file():
                raise ValueError("Choose a Dance Diffusion checkpoint (.ckpt).")
            rate = int(request["rate"])
            frames = native_frames(request["frames"])
            if rate <= 0:
                raise ValueError("Sample rate must be positive.")
            name = filename_part(request["name"] or source.stem)
            destination = model_folder / f"{name}_{rate}_{frames}.ckpt"
            import_checkpoint(source, destination, request["trim"])
            emit("imported", model=destination.name, models=catalog(model_folder))
        except (OSError, ValueError, RuntimeError) as error:
            emit("error", request="import_model", message=str(error))

    try:
        for line in sys.stdin:
            request = None
            command = None
            try:
                request = json.loads(line)
                command = request["command"]
                if command == "workspace":
                    try:
                        path = preferences if preferences.exists() else preferences.with_name("local-settings.json")
                        saved = controls(defaults | json.loads(path.read_text(encoding="utf-8")))
                    except (OSError, TypeError, ValueError):
                        saved = None
                    with takes_lock:
                        recent = [describe_take(take) for take in takes.values()]
                    recent.sort(key=lambda item: item["created"], reverse=True)
                    emit("workspace", models=catalog(model_folder), takes=recent, defaults=defaults, settings=saved,
                         stay_on_top=bool(config.get("stay_on_top", False)))
                elif command == "preferences":
                    with TemporaryDirectory(dir=preferences.parent) as stage:
                        staged = Path(stage) / preferences.name
                        staged.write_text(json.dumps(request["settings"], indent=2) + "\n", encoding="utf-8")
                        staged.replace(preferences)
                elif command == "growl_preset":
                    preset = growl_controls(model_folder)
                    emit("growl_preset", settings=preset | {"sample_rate": str(SAMPLE_RATE), "chunk_size": "0",
                                                          "secondary_model": ""})
                elif command == "import_wav":
                    source = Path(request["path"]).resolve()
                    if source.suffix.lower() != ".wav" or not source.is_file():
                        raise ValueError("Choose a WAV audio file.")
                    info = sf.info(source)
                    if info.format not in {"WAV", "WAVEX", "RF64"} or not info.frames:
                        raise ValueError("Choose a nonempty WAV audio file.")
                    with takes_lock:
                        imported = history.new_take(source, {"version": 1, "settings": {}, "wav": source.name})
                        take = takes.get(imported.folder.name, imported)
                        if not take.name or not take.keeper.is_file():
                            take = history.keep(take, take.name or source.stem)
                            takes[take.folder.name] = take
                    emit("wav_imported", take=describe_take(take))
                elif command == "preview_take":
                    with takes_lock:
                        take = takes[request["id"]]
                    path, seconds = prepare_preview(take.audio, scratch.name)
                    emit("preview_take", request_id=request["request_id"], path=str(path), seconds=seconds)
                elif command == "reveal_take":
                    with takes_lock:
                        take = takes[request["id"]]
                    path = take.audio.resolve(strict=True)
                    if sys.platform == "darwin":
                        subprocess.run(["/usr/bin/open", "-R", str(path)], check=True)
                elif command == "generate":
                    if thread is not None and thread.is_alive():
                        raise ValueError("A render is already running.")
                    settings = controls(request["settings"])
                    job = create_job(settings, model_folder)
                    stop = Event()
                    thread = Thread(target=generate, args=(job, settings, stop))
                    thread.start()
                elif command == "import_model":
                    if thread is not None and thread.is_alive():
                        raise ValueError("Wait for the current job to finish.")
                    thread = Thread(target=add_model, args=(request,))
                    thread.start()
                elif command == "audition":
                    target = request["target"]
                    samples, rate, label = source_slice(controls(request["settings"]), target=target)
                    with TemporaryDirectory(dir=scratch.name) as stage:
                        staged = Path(stage) / "audio.wav"
                        write_wav(staged, samples, rate)
                        path = Path(scratch.name) / ("target.wav" if target else "source.wav")
                        staged.replace(path)
                    emit("audition", request_id=request["request_id"], path=str(path), title=label)
                elif command in ("restore", "load_preset"):
                    if command == "restore":
                        with takes_lock:
                            preset = takes[request["id"]].preset
                    else:
                        path = Path(request["path"])
                        if path.suffix.lower() != ".json" or path.stat().st_size > 1024 * 1024:
                            raise ValueError("Choose a Vextra JSON preset.")
                        preset = json.loads(path.read_text(encoding="utf-8"))
                    settings = preset_controls(preset, request["output"], model_folder)
                    emit("settings", settings=settings)
                elif command in ("export_wav", "save_preset"):
                    with takes_lock:
                        take = takes[request["id"]]
                    path = Path(request["path"])
                    suffix = ".wav" if command == "export_wav" else ".json"
                    if path.suffix.lower() != suffix:
                        raise ValueError(f"Choose a {suffix} destination.")
                    with TemporaryDirectory(dir=path.parent) as stage:
                        staged = Path(stage) / path.name
                        if command == "export_wav":
                            shutil.copyfile(take.audio, staged)
                        else:
                            staged.write_text(json.dumps(take.preset, indent=2) + "\n", encoding="utf-8")
                        staged.replace(path)
                    emit("notice", message=f"Saved {path.name}")
                elif command == "stop":
                    if stop is not None:
                        stop.set()
                elif command == "keep":
                    with takes_lock:
                        take = takes.get(request["id"])
                        if take is None or describe_take(take)["path"] is None:
                            raise ValueError("Select a take with a WAV.")
                        name = filename_part(request["name"])
                        if len(name) > 90:
                            raise ValueError("Use a name of at most 90 characters.")
                        take = history.keep(take, name)
                        takes[take.folder.name] = take
                    emit("kept", take=describe_take(take))
                else:
                    raise ValueError("Unknown desktop command.")
            except (KeyError, AttributeError, TypeError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                emit("error", request=command, request_id=request.get("request_id") if isinstance(request, dict) else None,
                     message=str(error))
    finally:
        if stop is not None:
            stop.set()
        if thread is not None:
            thread.join()
        cache.clear()
        scratch.cleanup()


if __name__ == "__main__":
    protocol = sys.stdout
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    serve(protocol)
