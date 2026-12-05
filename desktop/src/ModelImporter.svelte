<script lang="ts">
  import { pickPath, send } from "./bridge";

  let { busy, report, started }: { busy: boolean; report: (error: unknown) => void; started: () => void } = $props();
  let path = $state("");
  let name = $state("");
  let rate = $state(48000);
  let frames = $state(65536);
  let trim = $state(true);

  async function choose() {
    try {
      path = await pickPath("checkpoint") ?? path;
    } catch (error) {
      report(error);
    }
  }

  async function importModel(event: SubmitEvent) {
    event.preventDefault();
    if (!path || !rate || !frames || busy) return;
    try {
      await send({ command: "import_model", path, name, rate, frames, trim });
      started();
    } catch (error) {
      report(error);
    }
  }
</script>

<details class="importer">
  <summary>Import checkpoint</summary>
  <form class="advanced-controls" onsubmit={importModel}>
    <div>
      <label for="checkpoint-file">Checkpoint</label>
      <div class="file-row">
        <input id="checkpoint-file" required bind:value={path} title={path}>
        <button type="button" onclick={choose}>Browse</button>
      </div>
    </div>
    <div><label for="checkpoint-name">Model name</label><input id="checkpoint-name" bind:value={name}></div>
    <div class="studio-fields">
      <div><label for="checkpoint-rate">Sample rate (Hz)</label><input id="checkpoint-rate" type="number" min="1" required bind:value={rate}></div>
      <div><label for="checkpoint-frames">Chunk size (frames)</label><input id="checkpoint-frames" type="number" min="24576" step="8192" required bind:value={frames}></div>
    </div>
    <label><input type="checkbox" bind:checked={trim}> Trim training state</label>
    <button type="submit" disabled={busy || !path}>Import model</button>
  </form>
</details>
