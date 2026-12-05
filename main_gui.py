"""Vextra's desktop controls for native Dance Diffusion inference."""

import json
import logging
from pathlib import Path
import shutil
import tempfile
from threading import Event, Thread
from tkinter import TclError, filedialog, simpledialog

import PySimpleGUI as sg
import yaml

from utility.device import BACKENDS
from utility.inference import DANCE_SAMPLERS, DDIM, native_frames, read_audio, write_wav
from utility.render import (
    AUDIO_SUFFIXES, MODES, ROOT, RenderModelCache, create_job, filename_part, import_checkpoint,
    render, variation_files, waveform,
)
from utility.stable_audio import SAMPLE_RATE as STABLE_RATE
from utility.stable_audio import BASE_LABEL, STABLE_MODELS, installed_stable_models
from utility.take_history import TakeHistory
from utility.tiny_audio import installed_tiny_models

SETTINGS = ROOT / "config" / "local-settings.json"
PRESETS = ROOT / "presets"
WAVE_SHAPES = ("None", "Sine", "Square", "Saw")
TAKE_VIEWS = ("Latest Batch", "History", "Keepers")
GROWL = {
    "model": BASE_LABEL, "mode": "Generation", "batch_loop": "1", "batch_size": "1",
    "seed": "-1", "duration": "2", "stable_steps": "50", "normalize": True, "tame": True,
    "text_prompt": (
        "Single distorted neuro dubstep bass growl, guttural talking formant sweep and a short heavy sub tail. "
        "Isolated synthesizer sound effect, dry and centered."
    ),
}
DEFAULTS = {
    "model": "", "device": "auto", "mode": "Generation",
    "output_path": "output", "batch_loop": "1", "batch_size": "1", "custom_batch_name": "",
    "sample_rate": "48000", "chunk_size": "65536", "seed": "-1", "secondary_model": "", "merge_ratio": "0.5",
    "steps": "32", "sampler": DDIM, "noise_level": "0.7", "interpolations_linear": "3", "crop_offset": "0",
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
    return [*model_choices(folder), *installed_tiny_models(folder), *installed_stable_models(folder)]


def growl_controls(model_folder):
    label = next(iter(installed_stable_models(model_folder)), None)
    if label is None:
        raise ValueError("Install a local Stable Audio Small SFX model to use the Growl preset.")
    return GROWL | {"model": label, "stable_steps": str(STABLE_MODELS[label].default_steps)}


def take_preset(path, values):
    # Both renderers include the actual seed and take coordinates in the WAV name.
    batch, source, sample, seed = map(int, path.stem.split("_"))
    controls = {key: values[key] for key in DEFAULTS if key != "output_path"}
    controls["seed"] = str(seed)
    return {
        "version": 1, "settings": controls, "wav": path.name,
        "batch": batch, "source": source, "sample": sample,
    }


def load_preset(path, output, model_folder):
    preset = json.loads(path.read_text(encoding="utf-8"))
    return preset_controls(preset, output, model_folder)


def preset_controls(preset, output, model_folder):
    if not isinstance(preset, dict) or preset.get("version") != 1 or not isinstance(preset.get("settings"), dict):
        raise ValueError("Choose a Vextra render preset.")
    settings = preset["settings"]
    controls = {key: settings.get(key, default) for key, default in DEFAULTS.items()}
    controls["output_path"] = output
    if any(type(controls[key]) is not type(default) for key, default in DEFAULTS.items()):
        raise ValueError("The preset contains invalid settings.")
    if controls["device"] not in BACKENDS or controls["gen_wave"] not in WAVE_SHAPES:
        raise ValueError("The preset uses an unsupported backend or waveform.")
    create_job(controls, model_folder)
    return controls


def apply_controls(window, controls, model_folder):
    if "model" in controls:
        set_model_fields(window, controls["model"], model_folder)
    for key, value in controls.items():
        window[key].update(value)


def enable_audio_drop(window):
    try:
        from tkinterdnd2 import COPY, DND_FILES, REFUSE_DROP, TkinterDnD

        TkinterDnD.require(window.TKroot)
    except (ImportError, RuntimeError, TclError):
        logging.warning("Native drag and drop is unavailable. Use the audio file picker.")
        return

    def drop(event, key):
        files = window.TKroot.tk.splitlist(event.data)
        path = Path(files[0]) if len(files) == 1 else None
        if key == "audio_source_folder":
            valid = path is not None and path.is_dir()
        else:
            valid = path is not None and path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
        if not valid:
            window["status"].update("Drop one audio folder here." if key == "audio_source_folder"
                                    else "Drop one supported audio file here.")
            return REFUSE_DROP
        window[key].update(str(path))
        return COPY

    for key in ("audio_source", "audio_source_folder", "audio_target"):
        widget = window[key].Widget
        widget.drop_target_register(DND_FILES)
        widget.dnd_bind("<<Drop>>", lambda event, target=key: drop(event, target))


def build_window(model_folder, *, visible=True):
    config = yaml.safe_load((ROOT / "config" / "guiconfig.yaml").read_text(encoding="utf-8"))
    settings = load_settings()
    dance_models = model_choices(model_folder)
    models = all_model_choices(model_folder)
    for key, choices in (("model", ["", *models]), ("secondary_model", ["", *dance_models]),
                         ("device", BACKENDS), ("mode", MODES), ("gen_wave", WAVE_SHAPES),
                         ("sampler", DANCE_SAMPLERS)):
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

    def field(label, key, width=12, tooltip=None):
        return [sg.Text(label), sg.Input(settings[key], key=key, size=(width, 1), tooltip=tooltip)]

    def path_field(label, key, folder=False):
        if folder:
            picker = sg.FolderBrowse("Choose Folder…", target=key)
        else:
            picker = sg.FileBrowse("Choose Audio File…", target=key)
        drop_hint = {
            "audio_source": "Drop an audio file here.",
            "audio_source_folder": "Drop a folder of audio files here.",
            "audio_target": "Drop the second audio file here.",
        }.get(key)
        return [*field(label, key, 36, tooltip=drop_hint), picker]

    def choice(label, key, choices):
        return [sg.Text(label), sg.Combo(choices, default_value=settings[key], key=key,
                                       readonly=True, enable_events=True, size=(28, 1))]

    main = [
        [sg.Button("Growl Preset", disabled=not any(model in STABLE_MODELS for model in models)),
         sg.Button("Load Preset")],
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
        choice("Generate Wave Input", "gen_wave", WAVE_SHAPES),
        [*field("Wave Notes", "gen_keys", 23), sg.Button("Preview Keys")],
        field("Wave Amplitude (%)", "gen_amp"),
        path_field("Interpolation Target", "audio_target"),
        [*field("Interpolation Count", "interpolations_linear"),
         *field("Crop Offset (frames)", "crop_offset", tooltip="Offset after resampling to the model sample rate.")],
        [sg.Button("Play Source Slice"), sg.Button("Play Target Slice")],
        [*field("Noise Level", "noise_level"),
         sg.Checkbox("Normalize WAV", default=settings["normalize"], key="normalize",
                     tooltip="Adjust peak level for easier auditioning while preserving stereo balance."),
         sg.Checkbox("Extra headroom", default=settings["tame"], key="tame",
                     tooltip="Use a −3 dBFS peak with normalization, or reduce raw output by 6 dB.")],
    ]
    sampler = [
        [sg.pin(sg.Column([choice("Sampler", "sampler", DANCE_SAMPLERS)], key="dance_sampler_controls", pad=(0, 0)))],
        [sg.pin(sg.Column([field("Steps", "steps")], key="generic_step_controls", pad=(0, 0)))],
        [sg.Text("", key="sampler_text")],
    ]
    importer = [
        [sg.Text("Import a Dance Diffusion checkpoint into this project's models folder.")],
        [sg.Text("Checkpoint"), sg.Input(key="import_path", size=(35, 1)), sg.FileBrowse(target="import_path")],
        [sg.Text("Model Name"), sg.Input(key="import_name", size=(25, 1))],
        [sg.Text("Sample Rate"), sg.Input("48000", key="import_rate", size=(10, 1)),
         sg.Text("Chunk Size"), sg.Input("65536", key="import_frames", size=(10, 1))],
        [sg.Checkbox("Trim training state", default=True, key="import_trim"), sg.Button("Import")],
    ]
    preview = [
        [sg.Button("Play"), sg.Button("Save WAV", key="Save"), sg.Button("Save Preset"),
         sg.Button("Locate"), sg.Button("Load As Input"),
         sg.Text("Volume"), sg.Slider((0, 100), default_value=100, orientation="h", key="volume", enable_events=True)],
        [sg.Combo(TAKE_VIEWS, default_value=TAKE_VIEWS[0], readonly=True, enable_events=True, key="take_view"),
         sg.Button("Keep Take"), sg.Button("Use Settings")],
        [sg.Tree(sg.TreeData(), headings=[], key="file_tree", show_expanded=True, num_rows=5,
                 expand_x=True, expand_y=True, enable_events=True)],
        [sg.Text("", key="take_details", size=(80, 3), expand_x=True)],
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
    enable_audio_drop(window)
    return window


def set_model_fields(window, model, model_folder, *, reset_stable_steps=False):
    tiny = installed_tiny_models(model_folder).get(model)
    stable = model in STABLE_MODELS
    generation_only = stable or bool(tiny)
    window["mode"].update(disabled=generation_only)
    window["secondary_model"].update(disabled=generation_only)
    window["chunk_size"].update(disabled=generation_only)
    window["sample_rate"].update(disabled=generation_only)
    window["generic_step_controls"].update(visible=not stable)
    window["dance_sampler_controls"].update(visible=not generation_only)
    window["Preview Keys"].update(disabled=stable)
    window["Play Source Slice"].update(disabled=generation_only)
    window["Play Target Slice"].update(disabled=generation_only)
    window["stable_controls"].update(visible=stable)
    if generation_only:
        window["mode"].update("Generation")
        window["secondary_model"].update("")
    if stable:
        profile = STABLE_MODELS[model]
        if reset_stable_steps:
            window["stable_steps"].update(str(profile.default_steps))
        window["sample_rate"].update(STABLE_RATE)
        window["chunk_size"].update("By duration")
        sampler_name = {"euler": "Euler", "pingpong": "Ping-pong"}[profile.sampler]
        window["sampler_text"].update(f"{sampler_name} sampler. Adjust Stable Audio Steps in Main Settings.")
        return
    if tiny:
        window["sample_rate"].update(tiny.sample_rate)
        window["chunk_size"].update(tiny.frames)
        window["sampler_text"].update("Tiny Audio Diffusion  •  Linear V-sampling  •  float32")
        return

    window["sampler_text"].update("Dance Diffusion  •  V_CRASH schedule  •  float32")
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


def add_result(window, take):
    tree = window["file_tree"]
    key = str(take.original)
    tree.TreeData.insert("", key, take.title, [])
    tree.add_treeview_data(tree.TreeData.tree_dict[key])
    if len(tree.TreeData.root_node.children) == 1:
        tree.update(select_node_keys=[key])
        show_take_details(window, take)


def show_takes(window, takes):
    tree = sg.TreeData()
    displayed = {str(take.original): take for take in takes}
    for key, take in displayed.items():
        tree.insert("", key, take.title, [])
    selected = next(iter(displayed), None)
    window["file_tree"].update(values=tree, select_node_keys=[selected] if selected else [])
    show_take_details(window, displayed.get(selected))
    return displayed


def show_take_details(window, take):
    details = ""
    if take is not None:
        settings = take.preset["settings"]
        model = settings.get("model", "")
        details = f"{model}  •  Seed {settings.get('seed', '')}"
        if not take.audio.is_file():
            details += "  •  WAV missing"
        prompt = settings.get("text_prompt")
        if isinstance(model, str) and model in STABLE_MODELS and prompt:
            details += f"\n{prompt}"
    window["take_details"].update(details)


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

    def play_audio(self, audio, rate):
        scratch = ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory) / "preview.wav"
            write_wav(path, audio, rate)
            self.play(path)


def source_slice(values, *, target=False):
    rate = int(values["sample_rate"])
    frames = native_frames(values["chunk_size"])
    if rate <= 0:
        raise ValueError("Sample rate must be positive.")
    if not target and values["gen_wave"] != "None":
        audio = waveform(values["gen_keys"], values["gen_wave"], frames, rate, float(values["gen_amp"]))
        return audio, rate, "Generated waveform"

    name = values["audio_target" if target else "audio_source"].strip()
    folder = values["audio_source_folder"].strip()
    if not target and not name and folder and values["mode"] == "Variation":
        path = variation_files(folder)[0]
    elif name:
        path = ROOT / name
    else:
        raise ValueError("Choose an interpolation target." if target else "Choose a source file or variation folder.")
    offset = int(values["crop_offset"])
    audio = read_audio(path, frames=frames, sample_rate=rate, crop_offset=offset)
    return audio, rate, f"{path.name} at {offset / rate:.2f} s"


def run_gui():
    model_folder = ROOT / yaml.safe_load((ROOT / "config" / "guiconfig.yaml").read_text(encoding="utf-8"))["model_folder"]
    window = build_window(model_folder)
    preview = AudioPreview()
    cache = RenderModelCache()
    history = TakeHistory(ROOT)
    cancel = None
    completed = 0
    busy = False
    closing = False
    latest = {}
    displayed = {}
    view = TAKE_VIEWS[0]
    unsaved_history = False
    render_controls = None
    try:
        while True:
            event, values = window.read()
            if event in (sg.WIN_CLOSED, sg.WINDOW_CLOSE_ATTEMPTED_EVENT):
                if busy and event != sg.WIN_CLOSED:
                    closing = True
                    if cancel is not None:
                        cancel.set()
                        window["Stop"].update(disabled=True)
                        window["status"].update(f"Stopping before closing… {completed} saved")
                    else:
                        window["status"].update("Finishing import before closing…")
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
                    latest.clear()
                    if view == TAKE_VIEWS[0]:
                        displayed = show_takes(window, ())
                completed += 1
                path = values[event]
                take = history.new_take(path, take_preset(path, render_controls))
                try:
                    history.save(take)
                except OSError:
                    logging.exception("Could not record take history")
                    unsaved_history = True
                key = str(take.original)
                latest[key] = take
                if view == TAKE_VIEWS[0] or view == "History":
                    displayed[key] = take
                    add_result(window, take)
                continue
            if event == "job_result":
                busy = False
                cancel = None
                if closing:
                    save_settings(values)
                    break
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
                    status = f"{prefix} {result.count} WAV file(s) using {result.backend}"
                    if unsaved_history:
                        status += " • History write failed"
                    window["status"].update(status)
                continue
            if closing:
                continue

            selected = values.get("file_tree") or []
            take = displayed.get(selected[0]) if selected else None
            try:
                if event == "Generate" and not busy:
                    job = create_job(values, model_folder)
                    render_controls = {key: values[key] for key in DEFAULTS}
                    cancel = Event()
                    completed = 0
                    unsaved_history = False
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
                    set_model_fields(window, values["model"], model_folder, reset_stable_steps=True)
                elif event == "take_view":
                    view = values[event]
                    takes = latest.values() if view == TAKE_VIEWS[0] else history.load(keepers_only=view == "Keepers")
                    displayed = show_takes(window, takes)
                elif event == "file_tree":
                    show_take_details(window, take)
                elif event == "Growl Preset":
                    apply_controls(window, growl_controls(model_folder), model_folder)
                    if not busy:
                        window["status"].update("Growl preset loaded")
                elif event == "Load Preset":
                    PRESETS.mkdir(exist_ok=True)
                    source = filedialog.askopenfilename(
                        parent=window.TKroot, initialdir=PRESETS, filetypes=[("Vextra preset", "*.json")],
                    )
                    if source:
                        controls = load_preset(Path(source), values["output_path"], model_folder)
                        apply_controls(window, controls, model_folder)
                        if not busy:
                            window["status"].update(f"Loaded {Path(source).stem}")
                elif event == "volume":
                    preview.set_volume(values["volume"] / 100)
                elif event == "Preview Keys" and values["gen_wave"] != "None":
                    rate, frames = int(values["sample_rate"]), native_frames(values["chunk_size"])
                    if rate <= 0:
                        raise ValueError("Sample rate must be positive.")
                    audio = waveform(values["gen_keys"], values["gen_wave"], frames, rate, float(values["gen_amp"]))
                    preview.play_audio(audio, rate)
                elif event in ("Play Source Slice", "Play Target Slice"):
                    audio, rate, label = source_slice(values, target=event == "Play Target Slice")
                    preview.play_audio(audio, rate)
                    if not busy:
                        window["status"].update(f"Playing {label}")
                elif event in ("Save Preset", "Keep Take", "Use Settings") and take is None:
                    if not busy:
                        window["status"].update("Select a WAV in Preview first.")
                elif event == "Keep Take":
                    name = simpledialog.askstring("Keep Take", "Name this take", parent=window.TKroot,
                                                  initialvalue=take.name or take.original.stem)
                    if name is not None:
                        kept = history.keep(take, filename_part(name))
                        key = str(kept.original)
                        displayed[key] = kept
                        if key in latest:
                            latest[key] = kept
                        window["file_tree"].update(key=key, text=kept.title)
                        show_take_details(window, kept)
                        if not busy:
                            window["status"].update(f"Kept {kept.name}")
                elif event == "Use Settings":
                    controls = preset_controls(take.preset, values["output_path"], model_folder)
                    apply_controls(window, controls, model_folder)
                    if not busy:
                        window["status"].update(f"Loaded settings for {take.title}")
                elif event == "Save Preset":
                    PRESETS.mkdir(exist_ok=True)
                    destination = filedialog.asksaveasfilename(
                        parent=window.TKroot, initialdir=PRESETS, initialfile=(take.name or take.original.stem) + ".json",
                        defaultextension=".json", filetypes=[("Vextra preset", "*.json")],
                    )
                    if destination:
                        Path(destination).write_text(json.dumps(take.preset, indent=2) + "\n", encoding="utf-8")
                        if not busy:
                            window["status"].update(f"Saved preset {Path(destination).stem}")
                elif take is not None and event in ("Play", "file_tree_play", "Save", "Locate", "Load As Input"):
                    path = take.audio
                    if not path.is_file():
                        raise ValueError("This take’s WAV is missing. Use Settings to restore its render settings.")
                    if event in ("Play", "file_tree_play"):
                        preview.play(path)
                    elif event == "Save":
                        destination = filedialog.asksaveasfilename(
                            parent=window.TKroot, initialfile=(take.name or take.original.stem) + ".wav",
                            defaultextension=".wav",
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
                        if values["model"] in STABLE_MODELS or values["model"] in installed_tiny_models(model_folder):
                            window["status"].update("Select a Dance Diffusion model to vary an input WAV.")
                        else:
                            window["audio_source"].update(str(path))
                            window["mode"].update("Variation")
            except (RuntimeError, ValueError, OSError) as error:
                sg.popup_error(str(error), title="Vextra")
    finally:
        if cancel is not None:
            cancel.set()
            cache.stable_worker.abort()
        else:
            cache.clear()
        window.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    (ROOT / "tmp").mkdir(exist_ok=True)
    run_gui()
