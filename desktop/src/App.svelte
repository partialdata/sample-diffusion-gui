<script lang="ts">
  import { onMount } from "svelte";
  import { pickPath, readAudio, send, subscribe, type Message, type Model, type Settings, type Take } from "./bridge";
  import { PreviewAudio } from "./preview-audio";
  import Waveform from "./Waveform.svelte";
  import RenderControls from "./RenderControls.svelte";
  import ModelImporter from "./ModelImporter.svelte";
  import SystemDetails from "./SystemDetails.svelte";

  let models = $state<Model[]>([]);
  let takes = $state<Take[]>([]);
  let settings = $state<Settings>();
  let ready = $state(false);
  let importing = $state(false);
  let rendering = $state(false);
  let stopping = $state(false);
  let jobStatus = $state("");
  let activeBackend = $state("");
  let previousBackend = $state("");
  let status = $state("Connecting to the local engine…");
  let engineError = $state(false);
  let takeView = $state<"recent" | "latest" | "keepers">("recent");
  let latest = $state<string[]>([]);
  let auditionTitle = $state("");
  let previewSeconds = $state(0);
  let importingWav = $state(false);
  let volume = $state(100);

  let selected = $state<Take | null>(null);
  let name = $state("");
  let saving = $state(false);
  let preview: HTMLElement;
  const audio = new PreviewAudio(playbackStopped);
  let loading = $state(false);
  let peaks = $state<number[]>([]);
  let position = $state(0);
  let length = $state(0);
  let playing = $state(false);
  let previewError = $state("");
  let selection = 0;
  let playOnLoad = false;
  let playbackFrame: number | undefined;
  let lastTransportUpdate = 0;

  let visibleTakes = $derived(takes.filter(take => takeView === "recent" ||
    (takeView === "keepers" ? take.kept : latest.includes(take.id))));

  $effect(() => {
    if (!ready || !settings) return;
    const snapshot = { ...settings };
    const timer = window.setTimeout(() => void send({ command: "preferences", settings: snapshot }).catch(report), 350);
    return () => window.clearTimeout(timer);
  });

  function backendName(device: string) {
    if (device === "mps") return "Metal";
    if (device === "cpu") return "CPU";
    if (device.startsWith("cuda")) return "CUDA";
    return "Automatic";
  }

  function applyModel(values: Settings, id: string): Settings {
    const model = models.find(item => item.id === id);
    if (!model) return values;
    return {
      ...values, model: id, mode: "Generation", secondary_model: "",
      sample_rate: String(model.rate), chunk_size: String(model.frames),
      [model.kind === "stable" ? "stable_steps" : "steps"]: String(model.steps),
    };
  }

  function report(error: unknown) {
    engineError = true;
    status = String(error);
  }

  function putTake(take: Take) {
    const index = takes.findIndex(item => item.id === take.id);
    if (index < 0) takes = [take, ...takes];
    else takes[index] = take;
  }

  function receive(message: Message) {
    switch (message.event) {
      case "workspace":
        ready = true;
        models = message.models;
        takes = message.takes;
        const saved = message.settings ?? message.defaults;
        settings = models.some(item => item.id === saved.model) ? saved : applyModel(saved, models[0]?.id ?? "");
        status = models.length ? "Ready" : "No models found in the project.";
        if (takes[0]) void selectTake(takes[0]);
        break;
      case "backend":
        activeBackend = message.backend;
        break;
      case "progress":
        if (!stopping) jobStatus = message.status;
        break;
      case "take":
        if (!latest.length) void selectTake(message.take);
        latest = [...latest, message.take.id];
        putTake(message.take);
        break;
      case "kept":
        saving = false;
        putTake(message.take);
        if (selected?.id === message.take.id) {
          selected = message.take;
          name = message.take.title;
        }
        status = "Keeper saved";
        break;
      case "settings":
        settings = message.settings;
        engineError = false;
        status = "Render settings loaded";
        break;
      case "growl_preset":
        if (settings) settings = { ...settings, ...message.settings };
        engineError = false;
        status = "Growl preset loaded";
        break;
      case "wav_imported":
        importingWav = false;
        engineError = false;
        takeView = "keepers";
        putTake(message.take);
        void selectTake(message.take);
        status = "WAV imported into Keepers";
        break;
      case "preview_take":
        if (message.request_id === selection) {
          previewSeconds = message.seconds ?? 0;
          void loadPreview(message.path, message.request_id);
        }
        break;
      case "audition":
        if (message.request_id === selection) {
          auditionTitle = message.title;
          void loadPreview(message.path, message.request_id);
        }
        break;
      case "imported":
        importing = false;
        models = message.models;
        if (settings) settings = applyModel(settings, message.model);
        status = `Imported ${message.model}`;
        break;
      case "notice":
        engineError = false;
        status = message.message;
        break;
      case "finished":
        rendering = stopping = false;
        previousBackend = message.backend;
        activeBackend = "";
        status = `${message.cancelled ? "Stopped · saved" : "Saved"} ${message.count} WAV · ${message.backend === "mps" ? "Metal" : message.backend}`;
        break;
      case "error":
        if (message.request === "generate") {
          rendering = stopping = false;
          activeBackend = "";
        }
        if (message.request === "stop") {
          stopping = false;
          jobStatus = message.message;
        }
        if (message.request === "keep") saving = false;
        if (message.request === "import_model") importing = false;
        if (message.request === "import_wav") importingWav = false;
        if (message.request === "preview_take" || message.request === "audition") {
          if (message.request_id === selection) {
            loading = false;
            previewError = message.message;
          }
          break;
        }
        report(message.message);
        break;
      case "offline":
        ready = rendering = stopping = saving = importing = false;
        activeBackend = "";
        importingWav = false;
        report("The local engine exited. Reopen Vextra to reconnect.");
        break;
    }
  }

  onMount(() => {
    let closed = false;
    let dispose: (() => void) | undefined;
    void subscribe(receive).then(unlisten => {
      if (closed) unlisten();
      else {
        dispose = unlisten;
        return send({ command: "workspace" });
      }
    }).catch(report);
    return () => {
      closed = true;
      dispose?.();
      selection++;
      stopTracking();
      void audio.close();
    };
  });

  async function selectTake(take: Take, autoplay = false) {
    auditionTitle = "";
    selected = take;
    name = take.kept ? take.title : "";
    const request = beginPreview(autoplay);
    if (!take.path) {
      previewError = "This take’s WAV is missing. Use settings to restore the render.";
      loading = false;
      return;
    }
    try {
      if (autoplay) await audio.preparePlayback();
      if (request === selection) await send({ command: "preview_take", id: take.id, request_id: request });
    } catch (error) {
      if (request === selection) {
        loading = false;
        previewError = String(error);
      }
    }
  }

  function beginPreview(autoplay: boolean) {
    const request = ++selection;
    playOnLoad = autoplay;
    audio.setBuffer();
    stopTracking();
    position = length = 0;
    previewSeconds = 0;
    paintProgress(0);
    peaks = [];
    playing = false;
    previewError = "";
    loading = true;
    return request;
  }

  async function loadPreview(path: string, request: number) {
    try {
      const bytes = await readAudio(path);
      if (request !== selection) return;
      const decoded = await audio.decode(bytes);
      if (request !== selection) return;
      const values = Array<number>(144).fill(0);
      for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
        const data = decoded.getChannelData(channel);
        for (let frame = 0; frame < data.length; frame++) {
          const column = Math.floor(frame * values.length / data.length);
          values[column] = Math.max(values[column], Math.abs(data[frame]));
        }
      }
      audio.setBuffer(decoded);
      length = decoded.duration;
      peaks = values;
      if (playOnLoad) await togglePlayback();
    } catch (error) {
      if (request === selection) previewError = String(error);
    } finally {
      if (request === selection) loading = false;
    }
  }

  async function generate(event: SubmitEvent) {
    event.preventDefault();
    if (rendering || importing || !settings?.model) return;
    rendering = true;
    latest = [];
    engineError = false;
    activeBackend = "";
    jobStatus = "Preparing render…";
    try {
      await send({ command: "generate", settings: { ...settings, seed: settings.seed.trim() || "-1" } });
    } catch (error) {
      rendering = false;
      report(error);
    }
  }

  async function audition(target: boolean) {
    if (!settings) return;
    const controls = { ...settings };
    selected = null;
    auditionTitle = "";
    const request = beginPreview(true);
    try {
      await audio.preparePlayback();
      if (request === selection) await send({ command: "audition", settings: controls, target, request_id: request });
    } catch (error) {
      if (request === selection) {
        loading = false;
        previewError = String(error);
      }
    }
  }

  async function loadPreset() {
    if (!settings) return;
    try {
      const path = await pickPath("preset");
      if (path) await send({ command: "load_preset", path, output: settings.output_path });
    } catch (error) {
      report(error);
    }
  }

  async function loadGrowlPreset() {
    try {
      await send({ command: "growl_preset" });
    } catch (error) {
      report(error);
    }
  }

  async function importWav() {
    importingWav = true;
    try {
      const path = await pickPath("wav");
      if (path) await send({ command: "import_wav", path });
      else importingWav = false;
    } catch (error) {
      importingWav = false;
      report(error);
    }
  }

  async function restoreTake() {
    if (!selected || !settings) return;
    try {
      await send({ command: "restore", id: selected.id, output: settings.output_path });
    } catch (error) {
      report(error);
    }
  }

  async function exportTake(asPreset: boolean) {
    const take = selected;
    if (!take || (!asPreset && !take.path)) return;
    try {
      const base = take.kept ? take.title : take.path?.split(/[\\/]/).at(-1)?.replace(/\.wav$/i, "") ?? take.title;
      const path = await pickPath(asPreset ? "save_preset" : "save_wav", base + (asPreset ? ".json" : ".wav"));
      if (path) await send({ command: asPreset ? "save_preset" : "export_wav", id: take.id, path });
    } catch (error) {
      report(error);
    }
  }

  function useAsInput() {
    if (!selected?.path || !settings) return;
    const model = models.find(item => item.kind === "dance" && item.id === settings?.model) ??
      models.find(item => item.kind === "dance");
    if (!model) return;
    const values = settings.model === model.id ? settings : applyModel(settings, model.id);
    settings = { ...values, mode: "Variation", gen_wave: "None", audio_source: selected.path, audio_source_folder: "" };
  }

  async function locate() {
    try {
      if (selected?.path) await send({ command: "reveal_take", id: selected.id });
    } catch (error) {
      report(error);
    }
  }

  async function stop() {
    stopping = true;
    jobStatus = "Stopping…";
    try {
      await send({ command: "stop" });
    } catch (error) {
      stopping = false;
      jobStatus = String(error);
      report(error);
    }
  }

  async function keep(event: SubmitEvent) {
    event.preventDefault();
    if (!selected || !name.trim() || saving || !ready) return;
    saving = true;
    engineError = false;
    try {
      await send({ command: "keep", id: selected.id, name: name.trim() });
    } catch (error) {
      saving = false;
      report(error);
    }
  }

  function paintProgress(seconds: number) {
    const fraction = length ? seconds / length : 0;
    preview.style.setProperty("--playback-progress", `${fraction * 100}%`);
  }

  function syncPosition() {
    position = audio.position;
    paintProgress(position);
  }

  function trackPosition(now: number) {
    const seconds = audio.position;
    paintProgress(seconds);
    if (now - lastTransportUpdate >= 100) {
      position = seconds;
      lastTransportUpdate = now;
    }
    playbackFrame = audio.playing ? requestAnimationFrame(trackPosition) : undefined;
  }

  function stopTracking() {
    if (playbackFrame !== undefined) cancelAnimationFrame(playbackFrame);
    playbackFrame = undefined;
  }

  function playbackStopped() {
    stopTracking();
    syncPosition();
    playing = false;
  }

  function seek(seconds: number) {
    audio.seek(seconds);
    syncPosition();
  }

  async function togglePlayback() {
    if (audio.playing) {
      audio.pause();
      playbackStopped();
      return;
    }
    try {
      await audio.play();
      if (!audio.playing || playbackFrame !== undefined) return;
      playing = true;
      syncPosition();
      playbackFrame = requestAnimationFrame(trackPosition);
    } catch (error) {
      previewError = String(error);
    }
  }

  function time(seconds: number) {
    const minutes = Math.floor(seconds / 60);
    return `${minutes}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;
  }
</script>

<header class="topbar">
  <div class="brand">
    <span class="mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
    Vextra
  </div>
  <SystemDetails backend={backendName(activeBackend || settings?.device || "mps")} {ready}
    active={rendering && Boolean(activeBackend)} previous={previousBackend ? backendName(previousBackend) : ""} />
</header>

<main>
  <h1>Sound Studio</h1>
  <div class="workspace">
    <section class="panel generator" aria-labelledby="generate-heading">
      <div class="section-heading">
        <h2 id="generate-heading">Generate</h2>
        <div class="heading-actions">
          <button type="button" onclick={loadGrowlPreset} disabled={!ready || !models.some(item => item.kind === "stable")}>Growl preset</button>
          <button type="button" onclick={loadPreset} disabled={!ready}>Load preset</button>
        </div>
      </div>
      <form class="controls" onsubmit={generate}>
        {#if settings}
          <RenderControls bind:settings {models} {report} {audition} />
        {/if}
        {#if rendering}
          <button type="button" class="primary" disabled={stopping} onclick={stop}>
            {stopping ? "Stopping…" : "Stop generation"}
          </button>
        {:else}
          <button type="submit" class="primary" disabled={!ready || !settings?.model || importing}>Generate sound</button>
        {/if}
      </form>
      <div class="render-status" role="status">
        {#if rendering}
          <span class="render-pulse" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
        {/if}
        <p class="status" class:error={engineError}>{rendering ? jobStatus : status}</p>
      </div>
      <ModelImporter busy={!ready || importing || rendering} {report} started={() => {
        importing = true;
        engineError = false;
        status = "Importing checkpoint…";
      }} />
    </section>

    <div class="results">
      <section class="panel preview" bind:this={preview} aria-labelledby="preview-heading">
        <h2 id="preview-heading">Preview</h2>
        {#if selected}
          <p class="current" title={selected.prompt || selected.title}>{selected.title}</p>
          {#if selected.model || selected.seed}
            <p class="take-meta">{[selected.model, selected.seed ? `Seed ${selected.seed}` : ""].filter(Boolean).join(" · ")}</p>
          {/if}
        {:else}
          <p class="current muted">{auditionTitle || "No take selected"}</p>
        {/if}
        {#if previewSeconds}<p class="take-meta">Previewing the first {Math.round(previewSeconds)} seconds</p>{/if}
        <div class="wave">
          <Waveform {peaks} />
          {#if loading || (!selected && !auditionTitle && !previewError)}
            <span>{loading ? "Loading WAV…" : "Your waveform appears here"}</span>
          {/if}
        </div>
        <div class="transport">
          <button type="button" disabled={!length} onclick={togglePlayback}>
            {playing ? "Pause" : "Play"}
          </button>
          <div class="seek">
            <div class="seek-track" aria-hidden="true">
              <div class="seek-fill"></div>
              <div class="seek-thumb"></div>
            </div>
            <input aria-label="Playback position" type="range" min="0" max={length || 1} step="0.01"
              value={position} disabled={!length}
              oninput={event => seek(Number(event.currentTarget.value))}>
          </div>
          <span>{time(position)} / {time(length)}</span>
        </div>
        <div class="preview-actions">
          <label for="preview-volume">Volume</label>
          <input id="preview-volume" type="range" min="0" max="100" value={volume}
            oninput={event => { volume = Number(event.currentTarget.value); audio.setVolume(volume / 100); }}>
          {#if selected}
            <details class="take-actions">
              <summary>Take actions</summary>
              <div class="ideas">
                <button type="button" disabled={!selected.model} onclick={restoreTake}>Use settings</button>
                <button type="button" onclick={useAsInput} disabled={!selected.path || !models.some(item => item.kind === "dance")}>Use as input</button>
                <button type="button" disabled={!selected.path} onclick={() => exportTake(false)}>Save WAV</button>
                <button type="button" disabled={!selected.model} onclick={() => exportTake(true)}>Save preset</button>
                <button type="button" disabled={!selected.path} onclick={locate}>Show in Finder</button>
              </div>
            </details>
          {/if}
        </div>
        {#if previewError}<p class="error" role="alert">{previewError}</p>{/if}
        {#if selected}
          <form class="keeper" onsubmit={keep}>
            <input aria-label="Keeper name" placeholder="Name this take…" maxlength="90" required bind:value={name}>
            <button type="submit" disabled={!ready || saving || !name.trim() || !selected.path}>
              {selected.kept ? "Rename" : "Keep"}
            </button>
          </form>
        {/if}
      </section>

      <section class="panel takes" aria-labelledby="takes-heading">
        <div class="takes-header">
          <div class="heading-actions">
            <h2 id="takes-heading">Takes</h2>
            <button type="button" disabled={!ready || importingWav} onclick={importWav}>
              {importingWav ? "Importing…" : "Import WAV"}
            </button>
          </div>
          <div class="filter" aria-label="Filter takes">
            <button type="button" aria-pressed={takeView === "recent"} onclick={() => takeView = "recent"}>Recent</button>
            <button type="button" aria-pressed={takeView === "latest"} onclick={() => takeView = "latest"}>Latest batch</button>
            <button type="button" aria-pressed={takeView === "keepers"} onclick={() => takeView = "keepers"}>Keepers</button>
          </div>
        </div>
        {#if visibleTakes.length}
          <ul>
            {#each visibleTakes as take (take.id)}
              <li>
                <button type="button" class="take-row" aria-pressed={take.id === selected?.id}
                  onclick={() => selectTake(take)} ondblclick={() => selectTake(take, true)}>
                  <span class="take-name">{take.title}</span>
                  {#if take.kept}<span class="kept">Kept</span>{/if}
                  <span class="take-date">{new Date(take.created).toLocaleDateString(undefined, { month: "short", day: "numeric" })}</span>
                </button>
              </li>
            {/each}
          </ul>
        {:else}
          <p class="empty">{takeView === "keepers" ? "Named keepers will appear here." : "Generate a sound to see your takes here."}</p>
        {/if}
      </section>
    </div>
  </div>
</main>
