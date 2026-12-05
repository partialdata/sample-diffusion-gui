"""Vextra's desktop controls for native Dance Diffusion inference."""

import json
import logging
from pathlib import Path
import shutil
import tempfile
from threading import Event, Thread
from tkinter import filedialog

import PySimpleGUI as sg
import yaml

from utility.device import BACKENDS
from utility.inference import native_frames, write_wav
from utility.render import MODES, ROOT, RenderModelCache, create_job, filename_part, import_checkpoint, render, waveform
from utility.stable_audio import LABEL as STABLE_LABEL, SAMPLE_RATE as STABLE_RATE, installed_stable_model
from utility.tiny_audio import installed_tiny_models

SETTINGS = ROOT / "config" / "local-settings.json"
DEFAULTS = {
    "model": "", "device": "auto", "mode": "Generation",
    "output_path": "output", "batch_loop": "1", "batch_size": "1", "custom_batch_name": "",
    "sample_rate": "48000", "chunk_size": "65536", "seed": "-1", "secondary_model": "", "merge_ratio": "0.5",
    "steps": "32", "noise_level": "0.7", "interpolations_linear": "3", "crop_offset": "0",
    "audio_source": "", "audio_source_folder": "", "audio_target": "", "tame": True, "normalize": True,
    "gen_wave": "None", "gen_keys": "C4, C5, C6", "gen_amp": "25",
    "text_prompt": "", "duration": "2", "stable_steps": "50",
}


def load_settings():
    settings = DEFAULTS.copy()
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    if isinstance(saved, dict):
        for key, default in DEFAULTS.items():
            if type(saved.get(key)) is type(default):
                settings[key] = saved[key]
    return settings


def save_settings(values):
    settings = {key: values[key] for key in DEFAULTS if key in values}
    temp = SETTINGS.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temp.replace(SETTINGS)


def model_choices(folder):
    return sorted(path.name for path in folder.glob("*.ckpt") if path.is_file())


def all_model_choices(folder):
    choices = [*model_choices(folder), *installed_tiny_models(folder)]
    if installed_stable_model(folder):
        choices.append(STABLE_LABEL)
    return choices


def build_window(model_folder, *, visible=True):
    config = yaml.safe_load((ROOT / "config" / "guiconfig.yaml").read_text(encoding="utf-8"))
    settings = load_settings()
    dance_models = model_choices(model_folder)
    models = all_model_choices(model_folder)
    for key, choices in (("model", ["", *models]), ("secondary_model", ["", *dance_models]),
                         ("device", BACKENDS), ("mode", MODES), ("gen_wave", ("None", "Sine", "Square", "Saw"))):
        if settings[key] not in choices:
            settings[key] = DEFAULTS[key]
    sg.set_options(
        font=("Helvetica", 11),
        user_settings_path=str(ROOT / "config"),
        pysimplegui_settings_path=str(ROOT / "config"),
        pysimplegui_settings_filename="local-pysimplegui.json",
    )
    theme = config["theme"]
    if theme == "Custom":
        sg.theme_add_new("Custom", {key: config[key] for key in (
            "BACKGROUND", "TEXT", "INPUT", "TEXT_INPUT", "SCROLL", "BUTTON",
            "PROGRESS", "BORDER", "SLIDER_DEPTH", "PROGRESS_DEPTH",
        )})
    sg.theme(theme)

    def field(label, key, width=12):
        return [sg.Text(label), sg.Input(settings[key], key=key, size=(width, 1))]

    def path_field(label, key, folder=False):
        if folder:
            picker = sg.FolderBrowse("Choose Folder…", target=key)
        else:
            picker = sg.FileBrowse("Choose Audio File…", target=key)
        return [*field(label, key, 36), picker]

    def choice(label, key, choices):
        return [sg.Text(label), sg.Combo(choices, default_value=settings[key], key=key,
                                       readonly=True, enable_events=True, size=(28, 1))]

    main = [
        choice("Model File", "model", ["", *models]),
        choice("Mode", "mode", MODES),
        choice("Compute Backend", "device", BACKENDS),
        path_field("Output Path", "output_path", folder=True),
        [*field("Batch Loop", "batch_loop"), *field("Internal Batch Size", "batch_size")],
        field("Custom Batch Name", "custom_batch_name", 25),
        [*field("Sample Rate", "sample_rate"), *field("Chunk Size", "chunk_size")],
        field("Seed (-1 for random)", "seed"),
        choice("Secondary Model", "secondary_model", ["", *dance_models]),
        field("Secondary Merge Ratio", "merge_ratio"),
        [sg.pin(sg.Column([
            field("Text Prompt", "text_prompt", 58),
            [*field("Duration (seconds)", "duration"), *field("Stable Audio Steps", "stable_steps")],
        ], key="stable_controls", visible=False, pad=(0, 0)))],
    ]
    audio = [
        path_field("Input Audio Path", "audio_source"),
        path_field("Input Folder for Variation (if no file)", "audio_source_folder", folder=True),
        choice("Generate Wave Input", "gen_wave", ("None", "Sine", "Square", "Saw")),
        [*field("Wave Notes", "gen_keys", 23), sg.Button("Preview Keys")],
        field("Wave Amplitude (%)", "gen_amp"),
        path_field("Interpolation Target", "audio_target"),
        [*field("Interpolation Count", "interpolations_linear"), *field("Crop Offset", "crop_offset")],
        [*field("Noise Level", "noise_level"),
         sg.Checkbox("Normalize WAV", default=settings["normalize"], key="normalize",
                     tooltip="Adjust peak level for easier auditioning while preserving stereo balance."),
         sg.Checkbox("Extra headroom", default=settings["tame"], key="tame",
                     tooltip="Use a −3 dBFS peak with normalization, or reduce raw output by 6 dB.")],
    ]
    sampler = [field("Steps", "steps"), [sg.Text("", key="sampler_text")]]
    importer = [
        [sg.Text("Import a Dance Diffusion checkpoint into this project's models folder.")],
        [sg.Text("Checkpoint"), sg.Input(key="import_path", size=(35, 1)), sg.FileBrowse(target="import_path")],
        [sg.Text("Model Name"), sg.Input(key="import_name", size=(25, 1))],
        [sg.Text("Sample Rate"), sg.Input("48000", key="import_rate", size=(10, 1)),
         sg.Text("Chunk Size"), sg.Input("65536", key="import_frames", size=(10, 1))],
        [sg.Checkbox("Trim training state", default=True, key="import_trim"), sg.Button("Import")],
    ]
    preview = [
        [sg.Button("Play"), sg.Button("Save"), sg.Button("Locate"), sg.Button("Load As Input"),
         sg.Text("Volume"), sg.Slider((0, 100), default_value=100, orientation="h", key="volume", enable_events=True)],
        [sg.Tree(sg.TreeData(), headings=[], key="file_tree", show_expanded=True, num_rows=5,
                 expand_x=True, expand_y=True, enable_events=True)],
    ]
    layout = [
        [sg.Frame("Preview", preview, expand_x=True, expand_y=True)],
        [sg.TabGroup([[sg.Tab("Main Settings", main), sg.Tab("Additional Settings", audio),
                       sg.Tab("Sampler Settings", sampler), sg.Tab("Importer", importer)]], expand_x=True)],
        [sg.Button("Generate"), sg.Button("Stop", disabled=True), sg.Text("Ready", key="status", expand_x=True)],
    ]
    window = sg.Window("Vextra Diffusion Toolkit", layout, finalize=True, resizable=True,
                       keep_on_top=config["stay_on_top"], enable_close_attempted_event=True,
                       alpha_channel=1 if visible else 0)
    window["file_tree"].bind("<Double-Button-1>", "_play")
    set_model_fields(window, settings["model"], model_folder)
    return window


def set_model_fields(window, model, model_folder):
    tiny = installed_tiny_models(model_folder).get(model)
    stable = model == STABLE_LABEL
    generation_only = stable or bool(tiny)
    window["mode"].update(disabled=generation_only)
    window["secondary_model"].update(disabled=generation_only)
    window["chunk_size"].update(disabled=generation_only)
    window["sample_rate"].update(disabled=generation_only)
    window["steps"].update(disabled=stable)
    window["Preview Keys"].update(disabled=stable)
    window["stable_controls"].update(visible=stable)
    if generation_only:
        window["mode"].update("Generation")
        window["secondary_model"].update("")
    if stable:
        window["sample_rate"].update(STABLE_RATE)
        window["chunk_size"].update("By duration")
        window["sampler_text"].update("Set Stable Audio Steps in Main Settings.")
        return
    if tiny:
        window["sample_rate"].update(tiny.sample_rate)
        window["chunk_size"].update(tiny.frames)
        window["sampler_text"].update("Tiny Audio Diffusion  •  Linear V-sampling  •  float32")
        return

    window["sampler_text"].update("Dance Diffusion  •  DDIM / V_CRASH  •  float32")
    try:
        _, sample_rate, frames = Path(model).stem.rsplit("_", 2)
        rate = int(sample_rate)
        size = native_frames(frames)
    except ValueError:
        return
    if rate > 0:
        window["sample_rate"].update(rate)
        window["chunk_size"].update(size)


def start_job(window, work):
    def worker():
        try:
            result = work()
        except Exception as error:
            logging.exception("Background job failed")
            window.write_event_value("job_result", (None, str(error)))
        else:
            window.write_event_value("job_result", (result, None))

    window["Generate"].update(disabled=True)
    window["Import"].update(disabled=True)
    window["status"].update("Starting…")
    Thread(target=worker, daemon=True).start()


def add_result(window, path):
    tree = window["file_tree"]
    key = str(path)
    tree.TreeData.insert("", key, path.name, [])
    tree.add_treeview_data(tree.TreeData.tree_dict[key])
    if len(tree.TreeData.root_node.children) == 1:
        tree.update(select_node_keys=[key])


class AudioPreview:
    def __init__(self):
        self.volume = 1.0
        self.channel = None

    def play(self, path):
        from pygame import mixer
        if not mixer.get_init():
            mixer.init()
        self.channel = mixer.Channel(0)
        self.channel.set_volume(self.volume)
        self.channel.play(mixer.Sound(str(path)))

    def set_volume(self, volume):
        self.volume = volume
        if self.channel is not None:
            self.channel.set_volume(volume)


def run_gui():
    model_folder = ROOT / yaml.safe_load((ROOT / "config" / "guiconfig.yaml").read_text(encoding="utf-8"))["model_folder"]
    window = build_window(model_folder)
    preview = AudioPreview()
    cache = RenderModelCache()
    cancel = None
    completed = 0
    busy = False
    try:
        while True:
            event, values = window.read()
            if event in (sg.WIN_CLOSED, sg.WINDOW_CLOSE_ATTEMPTED_EVENT):
                if busy and event != sg.WIN_CLOSED:
                    if cancel is not None:
                        window["status"].update("Use Stop to cancel the render before closing.")
                    else:
                        window["status"].update("Wait for the import to finish before closing.")
                    continue
                if values:
                    save_settings(values)
                break
            if event == "Stop" and cancel is not None:
                cancel.set()
                window["Stop"].update(disabled=True)
                window["status"].update(f"Stopping… {completed} saved")
                continue
            if event == "job_progress":
                if cancel is not None and not cancel.is_set():
                    window["status"].update(values[event])
                continue
            if event == "job_file":
                if completed == 0:
                    window["file_tree"].update(values=sg.TreeData())
                completed += 1
                add_result(window, values[event])
                continue
            if event == "job_result":
                busy = False
                cancel = None
                window["Generate"].update(disabled=False)
                window["Stop"].update(disabled=True)
                window["Import"].update(disabled=False)
                result, error = values[event]
                if error:
                    window["status"].update(f"Job failed • {completed} saved" if completed else "Job failed")
                    sg.popup_error(error, title="Vextra")
                elif isinstance(result, Path):
                    models = ["", *all_model_choices(model_folder)]
                    window["model"].update(values=models, value=result.name)
                    window["secondary_model"].update(values=["", *model_choices(model_folder)])
                    set_model_fields(window, result.name, model_folder)
                    window["status"].update(f"Imported {result.name}")
                else:
                    prefix = "Stopped • saved" if result.cancelled else "Saved"
                    window["status"].update(f"{prefix} {result.count} WAV file(s) using {result.backend}")
                continue

            selected = values.get("file_tree") or []
            try:
                if event == "Generate" and not busy:
                    job = create_job(values, model_folder)
                    cancel = Event()
                    completed = 0
                    window["Stop"].update(disabled=False)
                    start_job(window, lambda: render(
                        job, lambda status: window.write_event_value("job_progress", status),
                        cancel=cancel, file_ready=lambda path: window.write_event_value("job_file", path), cache=cache,
                    ))
                    busy = True
                elif event == "Import" and not busy:
                    source = Path(values["import_path"])
                    if not source.is_file() or source.suffix.lower() != ".ckpt":
                        raise ValueError("Choose a .ckpt file.")
                    name = filename_part(values["import_name"] or source.stem)
                    rate, size = int(values["import_rate"]), native_frames(values["import_frames"])
                    if rate <= 0:
                        raise ValueError("Sample rate must be positive.")
                    destination = model_folder / f"{name}_{rate}_{size}.ckpt"
                    trim = values["import_trim"]
                    completed = 0
                    start_job(window, lambda: import_checkpoint(source, destination, trim))
                    busy = True
                elif event == "model":
                    set_model_fields(window, values["model"], model_folder)
                elif event == "volume":
                    preview.set_volume(values["volume"] / 100)
                elif event == "Preview Keys" and values["gen_wave"] != "None":
                    rate, frames = int(values["sample_rate"]), native_frames(values["chunk_size"])
                    if rate <= 0:
                        raise ValueError("Sample rate must be positive.")
                    audio = waveform(values["gen_keys"], values["gen_wave"], frames, rate, float(values["gen_amp"]))
                    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
                        path = Path(directory) / "preview.wav"
                        write_wav(path, audio, rate)
                        preview.play(path)
                elif selected:
                    path = Path(selected[0])
                    if event in ("Play", "file_tree_play"):
                        preview.play(path)
                    elif event == "Save":
                        destination = filedialog.asksaveasfilename(
                            parent=window.TKroot, initialfile=path.name, defaultextension=".wav",
                            filetypes=[("WAV audio", "*.wav")],
                        )
                        if destination and Path(destination).resolve() != path.resolve():
                            shutil.copyfile(path, destination)
                    elif event == "Locate":
                        import subprocess
                        import sys
                        if sys.platform == "darwin":
                            subprocess.Popen(["open", "-R", str(path)])
                        elif sys.platform == "win32":
                            subprocess.Popen(["explorer", "/select,", str(path)])
                        else:
                            subprocess.Popen(["xdg-open", str(path.parent)])
                    elif event == "Load As Input":
                        if values["model"] == STABLE_LABEL or values["model"] in installed_tiny_models(model_folder):
                            window["status"].update("Select a Dance Diffusion model to vary an input WAV.")
                        else:
                            window["audio_source"].update(str(path))
                            window["mode"].update("Variation")
            except (RuntimeError, ValueError, OSError) as error:
                sg.popup_error(str(error), title="Vextra")
    finally:
        window.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    (ROOT / "tmp").mkdir(exist_ok=True)
    run_gui()
