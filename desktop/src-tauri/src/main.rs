mod system_info;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tauri::{ipc::Response, AppHandle, Emitter, Manager, RunEvent, State};
use tauri_plugin_dialog::DialogExt;

const ENGINE_EVENT: &str = "vextra-message";
const MAX_PREVIEW_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Workspace,
    GrowlPreset,
    ImportWav {
        path: PathBuf,
    },
    PreviewTake {
        id: String,
        request_id: u64,
    },
    RevealTake {
        id: String,
    },
    Preferences {
        settings: Value,
    },
    Generate {
        settings: Value,
    },
    Audition {
        settings: Value,
        target: bool,
        request_id: u64,
    },
    ImportModel {
        path: PathBuf,
        name: String,
        rate: u32,
        frames: u32,
        trim: bool,
    },
    Restore {
        id: String,
        output: String,
    },
    LoadPreset {
        path: PathBuf,
        output: String,
    },
    SavePreset {
        id: String,
        path: PathBuf,
    },
    ExportWav {
        id: String,
        path: PathBuf,
    },
    Stop,
    Keep {
        id: String,
        name: String,
    },
}

struct Worker {
    child: Child,
    input: ChildStdin,
}

impl Worker {
    fn start(root: &Path, app: AppHandle) -> Result<Self, String> {
        if !root.join(".venv").is_dir() {
            return Err("Run bash scripts/setup-macos.sh from the project first.".into());
        }
        let mut child = Command::new("bash")
            .args([
                "scripts/uv-local.sh",
                "--exec-python",
                "-m",
                "scripts.desktop_bridge",
            ])
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| format!("Unable to start the local renderer: {error}"))?;
        let input = child.stdin.take().expect("renderer stdin is piped");
        let output = child.stdout.take().expect("renderer stdout is piped");
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if let Ok(message) = serde_json::from_str::<Value>(&line) {
                    if message["event"] == "workspace" {
                        if let (Some(value), Some(window)) = (
                            message["stay_on_top"].as_bool(),
                            app.get_webview_window("main"),
                        ) {
                            let _ = window.set_always_on_top(value);
                        }
                    }
                    let _ = app.emit(ENGINE_EVENT, message);
                }
            }
            let _ = app.emit(ENGINE_EVENT, json!({ "event": "offline" }));
        });
        Ok(Self { child, input })
    }

    fn send(&mut self, request: &Request) -> Result<(), String> {
        let json = serde_json::to_string(request).map_err(|error| error.to_string())?;
        writeln!(self.input, "{json}").map_err(|error| format!("Renderer disconnected: {error}"))
    }

    fn shutdown(self) {
        let Self { mut child, input } = self;
        // EOF lets Python stop the render, finish publishing WAVs, and close its Metal worker.
        drop(input);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            match child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => thread::sleep(Duration::from_millis(30)),
                Err(_) => break,
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

struct Engine {
    root: PathBuf,
    worker: Mutex<Option<Worker>>,
}

#[tauri::command]
async fn system_snapshot(engine: State<'_, Engine>) -> Result<system_info::SystemSnapshot, String> {
    let worker_pid = engine
        .worker
        .lock()
        .map_err(|error| error.to_string())?
        .as_ref()
        .map(|worker| worker.child.id());
    tauri::async_runtime::spawn_blocking(move || system_info::sample(worker_pid))
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
fn engine_request(
    app: AppHandle,
    engine: State<'_, Engine>,
    request: Request,
) -> Result<(), String> {
    let mut slot = engine.worker.lock().map_err(|error| error.to_string())?;
    if let Some(worker) = slot.as_mut() {
        if worker
            .child
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_some()
        {
            *slot = None;
        }
    }
    if slot.is_none() && !matches!(request, Request::Workspace) {
        return Err("The local engine is offline. Reopen Vextra to reconnect.".into());
    }
    if slot.is_none() {
        *slot = Some(Worker::start(&engine.root, app)?);
    }
    slot.as_mut().expect("renderer was started").send(&request)
}

fn local_wav(root: &Path, path: PathBuf) -> Result<PathBuf, String> {
    let path = path
        .canonicalize()
        .map_err(|_| "The take's WAV is missing.")?;
    let is_wav = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"));
    if !path.starts_with(root) || !is_wav || !path.is_file() {
        return Err("Preview is available for WAVs in the local Vextra library.".into());
    }
    Ok(path)
}

fn read_wav(root: &Path, path: PathBuf) -> Result<Response, String> {
    let path = local_wav(root, path)?;
    let metadata = path.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_PREVIEW_BYTES {
        return Err("This WAV is too large to preview.".into());
    }
    fs::read(path)
        .map(Response::new)
        .map_err(|error| error.to_string())
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Picker {
    Audio,
    Wav,
    Folder,
    Checkpoint,
    Preset,
    SaveWav,
    SavePreset,
}

#[tauri::command]
async fn pick_path(
    app: AppHandle,
    engine: State<'_, Engine>,
    kind: Picker,
    name: Option<String>,
) -> Result<Option<PathBuf>, String> {
    let presets = engine.root.join("presets");
    tauri::async_runtime::spawn_blocking(move || {
        let mut dialog = app.dialog().file();
        if matches!(kind, Picker::Preset | Picker::SavePreset) {
            fs::create_dir_all(&presets).map_err(|error| error.to_string())?;
            dialog = dialog.set_directory(presets);
        }
        let choice = match kind {
            Picker::Audio => dialog
                .add_filter("Audio", &["wav", "flac", "ogg", "aif", "aiff", "mp3"])
                .blocking_pick_file(),
            Picker::Wav => dialog
                .add_filter("WAV audio", &["wav"])
                .blocking_pick_file(),
            Picker::Folder => dialog.blocking_pick_folder(),
            Picker::Checkpoint => dialog
                .add_filter("Dance Diffusion checkpoint", &["ckpt"])
                .blocking_pick_file(),
            Picker::Preset => dialog
                .add_filter("Vextra preset", &["json"])
                .blocking_pick_file(),
            Picker::SaveWav => dialog
                .add_filter("WAV audio", &["wav"])
                .set_file_name(name.unwrap_or_else(|| "Take.wav".into()))
                .blocking_save_file(),
            Picker::SavePreset => dialog
                .add_filter("Vextra preset", &["json"])
                .set_file_name(name.unwrap_or_else(|| "Take.json".into()))
                .blocking_save_file(),
        };
        choice
            .map(|path| path.into_path().map_err(|error| error.to_string()))
            .transpose()
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn take_audio(engine: State<'_, Engine>, path: PathBuf) -> Result<Response, String> {
    let root = engine.root.clone();
    tauri::async_runtime::spawn_blocking(move || read_wav(&root, path))
        .await
        .map_err(|error| error.to_string())?
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("Vextra is launched from its source checkout");
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Engine {
            root,
            worker: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            engine_request,
            take_audio,
            pick_path,
            system_snapshot
        ])
        .build(tauri::generate_context!())
        .expect("unable to build the Vextra desktop")
        .run(|app, event| {
            if matches!(event, RunEvent::Exit) {
                let engine = app.state::<Engine>();
                if let Ok(mut slot) = engine.worker.lock() {
                    if let Some(worker) = slot.take() {
                        worker.shutdown();
                    }
                };
            }
        });
}
