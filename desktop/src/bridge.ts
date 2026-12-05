import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type Take = {
  id: string;
  title: string;
  prompt: string;
  seed: string;
  model: string;
  created: number;
  kept: boolean;
  path: string | null;
};

export type Model = { id: string; kind: "stable" | "dance" | "tiny"; steps: number; rate: number; frames: number };

export type Settings = {
  model: string;
  device: string;
  mode: "Generation" | "Variation" | "Interpolation";
  output_path: string;
  batch_loop: string;
  batch_size: string;
  custom_batch_name: string;
  sample_rate: string;
  chunk_size: string;
  seed: string;
  secondary_model: string;
  merge_ratio: string;
  steps: string;
  sampler: string;
  noise_level: string;
  interpolations_linear: string;
  crop_offset: string;
  audio_source: string;
  audio_source_folder: string;
  audio_target: string;
  tame: boolean;
  normalize: boolean;
  gen_wave: string;
  gen_keys: string;
  gen_amp: string;
  text_prompt: string;
  duration: string;
  stable_steps: string;
};

type Request =
  | { command: "workspace" | "stop" | "growl_preset" }
  | { command: "import_wav"; path: string }
  | { command: "preview_take"; id: string; request_id: number }
  | { command: "reveal_take"; id: string }
  | { command: "keep"; id: string; name: string }
  | { command: "generate" | "preferences"; settings: Settings }
  | { command: "audition"; settings: Settings; target: boolean; request_id: number }
  | { command: "import_model"; path: string; name: string; rate: number; frames: number; trim: boolean }
  | { command: "restore"; id: string; output: string }
  | { command: "load_preset"; path: string; output: string }
  | { command: "export_wav" | "save_preset"; id: string; path: string };

export type Message =
  | { event: "workspace"; models: Model[]; takes: Take[]; defaults: Settings; settings: Settings | null }
  | { event: "take" | "kept" | "wav_imported"; take: Take }
  | { event: "growl_preset"; settings: Partial<Settings> }
  | { event: "preview_take"; request_id: number; path: string; seconds: number | null }
  | { event: "imported"; models: Model[]; model: string }
  | { event: "settings"; settings: Settings }
  | { event: "audition"; request_id: number; path: string; title: string }
  | { event: "notice"; message: string }
  | { event: "backend"; backend: string }
  | { event: "progress"; status: string }
  | { event: "finished"; backend: string; count: number; cancelled: boolean }
  | { event: "offline" }
  | { event: "error"; request: string; request_id?: number | null; message: string };

export function send(request: Request) {
  return invoke<void>("engine_request", { request });
}

export function subscribe(receive: (message: Message) => void) {
  return listen<Message>("vextra-message", ({ payload }) => receive(payload));
}

export function pickPath(kind: "audio" | "wav" | "folder" | "checkpoint" | "preset" | "save_wav" | "save_preset", name?: string) {
  return invoke<string | null>("pick_path", { kind, name });
}

export async function readAudio(path: string) {
  const bytes = await invoke<ArrayBuffer | number[]>("take_audio", { path });
  return bytes instanceof ArrayBuffer ? bytes : new Uint8Array(bytes).buffer;
}
