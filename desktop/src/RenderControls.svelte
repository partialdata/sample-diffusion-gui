<script lang="ts">
  import { onMount } from "svelte";
  import { getCurrentWebview } from "@tauri-apps/api/webview";
  import { pickPath, type Model, type Settings } from "./bridge";

  type Workflow = "text" | "generate" | "variation" | "blend" | "drums";
  type Input = "audio_source" | "audio_source_folder" | "audio_target" | "output_path";
  type NumberField = keyof Pick<Settings, "duration" | "steps" | "stable_steps" | "batch_loop" | "batch_size"
    | "noise_level" | "interpolations_linear" | "crop_offset" | "gen_amp" | "sample_rate" | "chunk_size" | "merge_ratio">;

  let { settings = $bindable(), models, report, audition }: {
    settings: Settings;
    models: Model[];
    report: (error: unknown) => void;
    audition: (target: boolean) => void;
  } = $props();

  const workflows: { id: Workflow; label: string; kind: Model["kind"]; mode: Settings["mode"] }[] = [
    { id: "text", label: "Text to sound", kind: "stable", mode: "Generation" },
    { id: "generate", label: "Checkpoint generation", kind: "dance", mode: "Generation" },
    { id: "variation", label: "WAV variation", kind: "dance", mode: "Variation" },
    { id: "blend", label: "Blend two sounds", kind: "dance", mode: "Interpolation" },
    { id: "drums", label: "Drum one-shot", kind: "tiny", mode: "Generation" },
  ];
  const ideas = {
    Reese: "One dark sustained wide reese bass one-shot, detuned saws, throbbing stereo mids and a clean sub, dry and isolated.",
    Metallic: "One short metallic neuro bass stab with a sharp transient and a twisting resonant tail, dry and isolated.",
  };

  const model = $derived(models.find(item => item.id === settings.model));
  const workflow = $derived(workflows.find(item => item.kind === model?.kind && item.mode === settings.mode));
  const choices = $derived(models.filter(item => item.kind === model?.kind));
  const hasSource = $derived(settings.mode !== "Generation");
  const hasTarget = $derived(settings.mode === "Interpolation");

  onMount(() => {
    let disposed = false;
    let unsubscribe: (() => void) | undefined;
    void getCurrentWebview().onDragDropEvent(({ payload }) => {
      if (payload.type !== "drop") return;
      const scale = window.devicePixelRatio || 1;
      const zone = document.elementFromPoint(payload.position.x / scale, payload.position.y / scale)
        ?.closest<HTMLElement>("[data-audio-drop]");
      const key = zone?.dataset.audioDrop;
      if (key !== "audio_source" && key !== "audio_source_folder" && key !== "audio_target") return;
      const [path] = payload.paths;
      if (payload.paths.length !== 1 || (key !== "audio_source_folder" && !/\.(wav|flac|ogg|aiff?|mp3)$/i.test(path))) {
        report(key === "audio_source_folder" ? "Drop one variation folder." : "Drop one supported audio file.");
        return;
      }
      assignPath(key, path);
    }).then(unlisten => {
      if (disposed) unlisten();
      else unsubscribe = unlisten;
    }).catch(report);
    return () => {
      disposed = true;
      unsubscribe?.();
    };
  });

  function selectWorkflow(id: string) {
    const choice = workflows.find(item => item.id === id);
    if (!choice) return;
    settings.mode = choice.mode;
    const selected = model?.kind === choice.kind ? model : models.find(item => item.kind === choice.kind);
    if (selected && settings.model !== selected.id) selectModel(selected.id);
  }

  function selectModel(id: string) {
    const selected = models.find(item => item.id === id);
    if (!selected) return;
    settings.model = id;
    if (selected.kind !== "dance") {
      settings.secondary_model = "";
      settings.mode = "Generation";
    }
    settings.sample_rate = String(selected.rate);
    settings.chunk_size = String(selected.frames);
    if (selected.kind === "stable") settings.stable_steps = String(selected.steps);
    else settings.steps = String(selected.steps);
  }

  async function choose(key: Input) {
    try {
      const path = await pickPath(key === "audio_source_folder" || key === "output_path" ? "folder" : "audio");
      if (path) assignPath(key, path);
    } catch (error) {
      report(error);
    }
  }

  function assignPath(key: Input, path: string) {
    settings[key] = path;
    if (!path) return;
    if (key === "audio_source") settings.audio_source_folder = "";
    if (key === "audio_source_folder") settings.audio_source = "";
  }
</script>

{#snippet numberField(key: NumberField, label: string, min = 1, step: number | "any" = 1, max?: number)}
  <div>
    <label for={key}>{label}</label>
    <input id={key} type="number" {min} {max} {step} required value={settings[key]}
      oninput={event => settings[key] = event.currentTarget.value}>
  </div>
{/snippet}

{#snippet waveFields()}
  <div class="studio-fields">
    <div><label for="wave-notes">Wave notes</label><input id="wave-notes" bind:value={settings.gen_keys}></div>
    {@render numberField("gen_amp", "Wave amplitude (%)", 0, "any")}
  </div>
{/snippet}

{#snippet fileField(key: Input, label: string, button: string)}
  <div data-audio-drop={key === "output_path" ? undefined : key}>
    <label for={key}>{label}</label>
    <div class="file-row">
      <input id={key} type="text" title={settings[key]} value={settings[key]}
        oninput={event => assignPath(key, event.currentTarget.value)}>
      <button type="button" onclick={() => choose(key)}>{button}</button>
    </div>
  </div>
{/snippet}

<div class="studio-fields">
  <div>
    <label for="workflow">Workflow</label>
    <select id="workflow" value={workflow?.id ?? ""} onchange={event => selectWorkflow(event.currentTarget.value)}>
      {#if !workflow}<option value="" disabled>Choose an installed model</option>{/if}
      {#each workflows as item}
        <option value={item.id} disabled={!models.some(installed => installed.kind === item.kind)}>{item.label}</option>
      {/each}
    </select>
  </div>
  <div>
    <label for="model">Model</label>
    <select id="model" value={settings.model} onchange={event => selectModel(event.currentTarget.value)}>
      {#if !choices.length}<option value="">No models available</option>{/if}
      {#each choices as item}<option value={item.id}>{item.id}</option>{/each}
    </select>
  </div>
</div>

{#if model?.kind === "stable"}
  <div>
    <label for="prompt">Prompt</label>
    <textarea id="prompt" maxlength="2000" required bind:value={settings.text_prompt}
      placeholder="Describe the sound you want…"></textarea>
    <div class="ideas" aria-label="Prompt examples">
      {#each Object.entries(ideas) as [label, idea]}
        <button type="button" onclick={() => settings.text_prompt = idea}>{label}</button>
      {/each}
    </div>
  </div>
  {@render numberField("duration", "Duration (s)", 0.1, "any", 120)}
{:else if hasSource}
  <div>
    <label for="wave-source">Source</label>
    <select id="wave-source" bind:value={settings.gen_wave}>
      <option value="None">{hasTarget ? "Audio file" : "Audio file or folder"}</option>
      {#each ["Sine", "Square", "Saw"] as shape}<option value={shape}>{shape} wave</option>{/each}
    </select>
  </div>
  {#if settings.gen_wave === "None"}
    {@render fileField("audio_source", "Source audio", "Choose file")}
    {#if !hasTarget}{@render fileField("audio_source_folder", "Variation folder", "Choose folder")}{/if}
  {:else}
    {@render waveFields()}
  {/if}
  {#if hasTarget}{@render fileField("audio_target", "Target audio", "Choose file")}{/if}
  <div class="ideas">
    <button type="button" onclick={() => audition(false)} disabled={settings.gen_wave === "None" && !settings.audio_source && (!settings.audio_source_folder || hasTarget)}>Play source slice</button>
    {#if hasTarget}<button type="button" onclick={() => audition(true)} disabled={!settings.audio_target}>Play target slice</button>{/if}
  </div>
  <div class="studio-fields">
    {@render numberField("noise_level", "Noise level", 0, "any", 1)}
    {#if hasTarget}{@render numberField("interpolations_linear", "Blend count")}{/if}
  </div>
{/if}

<details>
  <summary>Advanced</summary>
  <div class="advanced-controls">
    <div class="studio-fields">
      {@render numberField(model?.kind === "stable" ? "stable_steps" : "steps", "Steps")}
      <div><label for="seed">Seed</label><input id="seed" pattern="-?[0-9]+" placeholder="Random" bind:value={settings.seed}></div>
      <div>
        <label for="device">Compute backend</label>
        <select id="device" bind:value={settings.device}>
          <option value="mps">Metal</option><option value="cpu">CPU</option><option value="auto">Automatic</option>
        </select>
      </div>
      {@render numberField("batch_loop", "Batch loops")}
      {@render numberField("batch_size", "Batch size")}
      <div><label for="batch-name">Batch name</label><input id="batch-name" bind:value={settings.custom_batch_name}></div>
    </div>
    {#if model?.kind === "dance"}
      <div class="studio-fields">
        <div>
          <label for="sampler">Sampler</label>
          <select id="sampler" bind:value={settings.sampler}><option value="V_DDIM">DDIM</option><option value="V_IPLMS">IPLMS</option></select>
        </div>
        {@render numberField("sample_rate", "Sample rate (Hz)")}
        {@render numberField("chunk_size", "Chunk size (frames)", 24576, 8192)}
        {#if hasSource}{@render numberField("crop_offset", "Crop offset (frames)", 0)}{/if}
        <div>
          <label for="secondary">Secondary model</label>
          <select id="secondary" bind:value={settings.secondary_model}>
            <option value="">None</option>
            {#each choices as item}<option value={item.id}>{item.id}</option>{/each}
          </select>
        </div>
        {#if settings.secondary_model}{@render numberField("merge_ratio", "Merge ratio", 0, "any", 1)}{/if}
      </div>
    {/if}
    {#if model?.kind !== "stable" && !hasSource}
      <div>
        <label for="wave-source">Tone audition</label>
        <select id="wave-source" bind:value={settings.gen_wave}>
          <option value="None">None</option>
          {#each ["Sine", "Square", "Saw"] as shape}<option value={shape}>{shape} wave</option>{/each}
        </select>
      </div>
      {#if settings.gen_wave !== "None"}
        {@render waveFields()}
        <button type="button" onclick={() => audition(false)}>Preview keys</button>
      {/if}
    {/if}
    {@render fileField("output_path", "Output folder", "Choose folder")}
    <div class="checks">
      <label><input type="checkbox" bind:checked={settings.normalize}> Normalize WAV</label>
      <label><input type="checkbox" bind:checked={settings.tame}> Extra headroom</label>
    </div>
  </div>
</details>
