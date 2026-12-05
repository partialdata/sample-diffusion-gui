<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";

  type Snapshot = {
    chip: string | null;
    memoryBytes: number | null;
    logicalCores: number | null;
    renderer: { cpuPercent: number; residentBytes: number } | null;
  };

  let { backend, ready, active, previous }: {
    backend: string;
    ready: boolean;
    active: boolean;
    previous: string;
  } = $props();

  let open = $state(false);
  let loading = $state(false);
  let snapshot = $state<Snapshot>();
  let unavailable = $state(false);

  const units = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
  const size = (bytes: number) => bytes >= 1024 ** 3
    ? `${units.format(bytes / 1024 ** 3)} GiB`
    : `${units.format(bytes / 1024 ** 2)} MiB`;

  async function refresh() {
    if (loading) return;
    loading = true;
    unavailable = false;
    try {
      snapshot = await invoke<Snapshot>("system_snapshot");
    } catch {
      unavailable = true;
    } finally {
      loading = false;
    }
  }

  function toggled(event: Event) {
    if ((event.currentTarget as HTMLDetailsElement).open) void refresh();
  }
</script>

<details class="system-details" bind:open ontoggle={toggled}>
  <summary class="engine" aria-label={`System details · ${backend}`}>
    <i class:online={ready}></i>{ready ? backend : "Engine offline"}
    <span aria-hidden="true">⌄</span>
  </summary>
  {#if open}
    <div class="system-popup">
      <div class="section-heading">
        <h2>System</h2>
        <button type="button" disabled={loading} onclick={refresh}>Refresh</button>
      </div>
      <dl>
        <dt>{active ? "Active backend" : "Configured backend"}</dt><dd>{backend}</dd>
        {#if previous && !active}<dt>Last render</dt><dd>{previous}</dd>{/if}
        {#if snapshot?.chip}<dt>Chip</dt><dd>{snapshot.chip}</dd>{/if}
        {#if snapshot?.logicalCores}<dt>CPU cores</dt><dd>{snapshot.logicalCores}</dd>{/if}
        {#if snapshot?.memoryBytes}<dt>System memory</dt><dd>{size(snapshot.memoryBytes)}</dd>{/if}
        {#if snapshot?.renderer}
          <dt>Renderer CPU</dt><dd>{units.format(snapshot.renderer.cpuPercent)}%</dd>
          <dt>Renderer memory</dt><dd>{size(snapshot.renderer.residentBytes)}</dd>
        {/if}
      </dl>
      {#if unavailable}
        <p class="status">System snapshot unavailable.</p>
      {:else if loading}
        <p class="status">Reading system snapshot…</p>
      {:else if snapshot?.renderer}
        <p class="status">Renderer snapshot · 100% CPU is one core</p>
      {/if}
    </div>
  {/if}
</details>
