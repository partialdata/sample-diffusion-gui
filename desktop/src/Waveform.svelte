<script lang="ts">
  let { peaks }: { peaks: number[] } = $props();
  let track: HTMLDivElement;
  let waveform: HTMLCanvasElement;
  let played: HTMLCanvasElement;

  $effect(() => {
    const values = peaks;
    const layers = [
      { canvas: waveform, color: "#db9369" },
      { canvas: played, color: "#ffd0ad" },
    ];

    function draw() {
      const w = track.clientWidth;
      const h = track.clientHeight;
      const scale = window.devicePixelRatio || 1;
      for (const { canvas, color } of layers) {
        const context = canvas.getContext("2d");
        if (!context) continue;
        canvas.width = Math.round(w * scale);
        canvas.height = Math.round(h * scale);
        context.scale(scale, scale);

        if (canvas === waveform) {
          context.fillStyle = "#25252c";
          for (let i = 1; i < 8; i++) context.fillRect(w * i / 8, 0, 1, h);
          context.fillRect(0, h / 2, w, 1);
        }

        const slot = w / values.length;
        context.fillStyle = color;
        for (let i = 0; i < values.length; i++) {
          const height = Math.max(2, values[i] * h * 0.92);
          context.fillRect(i * slot, (h - height) / 2, Math.max(1, slot - 2), height);
        }
      }
    }

    const observer = new ResizeObserver(draw);
    observer.observe(track);
    draw();
    return () => observer.disconnect();
  });
</script>

<div class="track" bind:this={track} aria-hidden="true">
  <canvas bind:this={waveform}></canvas>
  <div class="played"><canvas bind:this={played}></canvas></div>
  <div class="playhead"></div>
</div>

<style>
  .track {
    position: relative;
    width: 100%;
    height: 100%;
    overflow: hidden;
  }
  canvas, .played, .playhead {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
  }
  .played {
    overflow: hidden;
    transform: translateX(calc(var(--playback-progress) - 100%));
  }
  .played canvas { transform: translateX(calc(100% - var(--playback-progress))); }
  .playhead {
    transform: translateX(var(--playback-progress));
    will-change: transform;
  }
  .playhead::before {
    content: "";
    position: absolute;
    inset: 0 auto 0 -1px;
    width: 1px;
    background: #ffe2cd;
  }
</style>
