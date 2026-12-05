"""Generate one stereo WAV from local Dance Diffusion EMA weights."""

import argparse
import logging
from pathlib import Path

from utility.device import BACKENDS, select_device
from utility.inference import generate_ddim, load_dance_diffusion, write_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=BACKENDS, default="auto")
    parser.add_argument("--frames", type=int, required=True, help="Native checkpoint chunk size")
    parser.add_argument("--sample-rate", type=int, required=True, help="Native checkpoint sample rate")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if min(args.sample_rate, args.steps) < 1 or not 0 <= args.seed <= 2**63 - 1:
        parser.error("sample rate, steps, or seed out of range")
    # The original 14-stage model downsamples 13 times. The deepest
    # reflection padding needs more than three frames before downsampling.
    stride = 2**13
    if args.frames < 2 * stride or args.frames % stride:
        parser.error("frames must be a multiple of 8192 and at least 16384")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        backend = select_device(args.device)
        model = load_dance_diffusion(args.checkpoint, backend)
        audio = generate_ddim(model, backend, frames=args.frames, steps=args.steps, seed=args.seed)
        write_wav(args.output, audio[0], args.sample_rate)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Generation failed: {exc}\n")
    print(f"Wrote {args.output} using {backend.device}")


if __name__ == "__main__":
    main()
