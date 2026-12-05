"""Benchmark fixed-seed Dance Diffusion generation and measure memory use."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def process_peak_rss():
    """Return peak process resident memory in bytes on supported platforms."""
    if sys.platform not in ("darwin", "linux"):
        return None

    import resource

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def memory_snapshot(torch, device):
    snapshot = {"process_peak_rss_bytes": process_peak_rss()}
    if device.type == "mps":
        snapshot["mps_tensor_bytes"] = torch.mps.current_allocated_memory()
        snapshot["mps_driver_bytes"] = torch.mps.driver_allocated_memory()
    return snapshot


def benchmark(args):
    import torch

    from main_gui import DEFAULTS
    from utility.device import select_device
    from utility.inference import generate_ddim, write_wav
    from utility.render import ROOT, RenderModelCache, create_job, set_export_level

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    values = dict(DEFAULTS, model=args.checkpoint.name, device=args.device or "mps", steps=str(args.steps),
                  chunk_size=str(args.frames), sample_rate=str(args.sample_rate), batch_size=str(args.batch_size),
                  seed=str(args.seed))
    job = create_job(values, args.checkpoint.parent)
    backend = select_device(job.device)
    cache = RenderModelCache()

    def timed(work):
        backend.synchronize()
        start = perf_counter()
        result = work()
        backend.synchronize()
        elapsed = perf_counter() - start
        return result, {"seconds": elapsed, **memory_snapshot(torch, backend.device)}

    def export(audio, folder, run):
        for index, sample in enumerate(audio, 1):
            path = folder / f"benchmark-{run}-{index}.wav"
            write_wav(path, set_export_level(sample, normalize=job.normalize, tame=job.tame), job.sample_rate)

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "checkpoint": str(job.model),
        "sample_rate": job.sample_rate,
        "frames": job.frames,
        "seconds_per_clip": job.frames / job.sample_rate,
        "steps": job.steps,
        "batch_size": job.batch_size,
        "seed": job.seed,
        "sampler": job.sampler,
        "schedule": "V_CRASH",
        "dtype": str(backend.dtype).removeprefix("torch."),
        "cpu_threads": torch.get_num_threads(),
        "requested_device": job.device,
        "actual_device": str(backend.device),
        "generic_mps_cpu_fallback": False if backend.device.type == "mps" else None,
        "baseline_memory": memory_snapshot(torch, backend.device),
        "runs": [],
    }

    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as directory:
        folder = Path(directory)
        for run in range(1, args.runs + 1):
            model, load = timed(lambda: cache.load(job, backend, lambda _: None))
            audio, denoise = timed(lambda: generate_ddim(
                model, backend, frames=job.frames, steps=job.steps, seed=job.seed, batch_size=job.batch_size,
            ))
            if audio.device.type != backend.device.type:
                raise RuntimeError(f"Audio tensor is on {audio.device} instead of {backend.device}.")
            _, wav = timed(lambda: export(audio, folder, run))
            del audio
            phase = "cold" if run == 1 else "warm"
            report["runs"].append({
                "run": run, "cache": phase, "load": load, "denoise": denoise, "export": wav,
            })
            print(f"{backend.device} run {run} ({phase}) completed", file=sys.stderr, flush=True)
    return report


def compare_backends(args):
    workload = [
        str(args.checkpoint), "--frames", str(args.frames), "--sample-rate", str(args.sample_rate),
        "--steps", str(args.steps), "--runs", str(args.runs), "--batch-size", str(args.batch_size),
        "--seed", str(args.seed),
    ]
    if args.threads is not None:
        workload.extend(("--threads", str(args.threads)))
    reports = []
    for device in ("cpu", "mps"):
        print(f"Benchmarking {device} in a fresh process", file=sys.stderr, flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "scripts.benchmark_render", *workload, "--device", device, "--json"],
            check=True, stdout=subprocess.PIPE, text=True,
        )
        reports.append(json.loads(result.stdout)[0])
    return reports


def warm_denoise(report):
    return median(run["denoise"]["seconds"] for run in report["runs"] if run["cache"] == "warm")


def memory_gib(value):
    return "—" if value is None else f"{value / 2**30:.3f}"


def print_report(reports):
    job = reports[0]
    print(f"{job['checkpoint']} • {job['dtype']} • {job['sampler']} / {job['schedule']}")
    print(f"{job['steps']} steps • batch {job['batch_size']} • seed {job['seed']} • "
          f"{job['frames']} frames / {job['seconds_per_clip']:.3f} s at {job['sample_rate']} Hz")
    if any(report["generic_mps_cpu_fallback"] is False for report in reports):
        print("Generic MPS-to-CPU fallback is disabled.")
    print("All memory columns are in GiB, recorded after WAV export. Full phase snapshots are available with --json.")
    print("Device  Run   Cache      Load (s)  Denoise (s)  Export (s)   Peak RSS  MPS tensors  Metal driver")
    for report in reports:
        device = report["actual_device"]
        if report["requested_device"] == "auto":
            print(f"Auto selected {device}.")
        for run in report["runs"]:
            load, denoise, wav = (run[stage]["seconds"] for stage in ("load", "denoise", "export"))
            rss = memory_gib(run["export"]["process_peak_rss_bytes"])
            tensors = memory_gib(run["export"].get("mps_tensor_bytes"))
            driver = memory_gib(run["export"].get("mps_driver_bytes"))
            print(f"{device:7} {run['run']:>3}   {run['cache']:5} {load:11.4f} {denoise:12.4f} {wav:11.4f}"
                  f" {rss:>10} {tensors:>12} {driver:>13}")
        print(f"{device} warm denoise median: {warm_denoise(report):.3f} s "
              f"(PyTorch CPU threads: {report['cpu_threads']})")
    if len(reports) == 2:
        speedup = warm_denoise(reports[0]) / warm_denoise(reports[1])
        print(f"Metal speedup for warm denoising: {speedup:.2f}×")


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--device", metavar="BACKEND", help="auto, cpu, cuda, or mps (default: mps)")
    target.add_argument("--compare", action="store_true", help="measure CPU and Metal in separate processes")
    parser.add_argument("--frames", type=positive_int, default=65536)
    parser.add_argument("--sample-rate", type=positive_int, default=48000)
    parser.add_argument("--steps", type=positive_int, default=32)
    parser.add_argument("--runs", type=positive_int, default=3)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, help="set the PyTorch CPU intra-op thread count")
    parser.add_argument("--json", action="store_true", help="print the complete report as JSON")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("use at least two runs to measure both cold and warm generation")
    if not 0 <= args.seed <= 2**63 - 1:
        parser.error("use a fixed seed between zero and 2**63 - 1")

    try:
        reports = compare_backends(args) if args.compare else [benchmark(args)]
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        print_report(reports)


if __name__ == "__main__":
    main()
