"""Time cold and warm Dance Diffusion generation using a fixed seed."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from main_gui import DEFAULTS
from utility.device import BACKENDS, select_device
from utility.inference import generate_ddim, write_wav
from utility.render import ROOT, RenderModelCache, create_job, set_export_level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=BACKENDS, default="mps")
    parser.add_argument("--frames", type=int, default=65536)
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("use at least two runs to measure both cold and warm generation")

    values = dict(DEFAULTS, model=args.checkpoint.name, device=args.device, steps=str(args.steps),
                  chunk_size=str(args.frames), sample_rate=str(args.sample_rate))
    job = create_job(values, args.checkpoint.parent)
    backend = select_device(job.device)
    cache = RenderModelCache()

    def timed(work):
        backend.synchronize()
        start = perf_counter()
        result = work()
        backend.synchronize()
        return result, perf_counter() - start

    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    print(f"{job.model.name} • {backend.device} • float32 • {job.frames} frames • {job.steps} steps • seed 42")
    print("Run    Load (s)  Denoise (s)  Export (s)")
    with TemporaryDirectory(dir=scratch) as directory:
        for run in range(args.runs):
            path = Path(directory) / f"benchmark-{run}.wav"
            model, load_time = timed(lambda: cache.load(job, backend, lambda _: None))
            audio, denoise_time = timed(lambda: generate_ddim(
                model, backend, frames=job.frames, steps=job.steps, seed=42,
            ))
            _, export_time = timed(lambda: write_wav(
                path, set_export_level(audio[0], normalize=job.normalize, tame=job.tame), job.sample_rate,
            ))
            label = "warm" if run else "cold"
            print(f"{label:5} {load_time:9.4f} {denoise_time:12.4f} {export_time:11.4f}", flush=True)


if __name__ == "__main__":
    main()
