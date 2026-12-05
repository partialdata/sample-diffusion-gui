"""Generate one stereo WAV from local Dance Diffusion EMA weights."""

import argparse
import logging
from pathlib import Path

from utility.device import BACKENDS, select_device
from utility.inference import (
    generate_ddim,
    interpolate_ddim,
    load_dance_diffusion,
    read_audio,
    vary_ddim,
    write_wav,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=BACKENDS, default="auto")
    parser.add_argument("--frames", type=int, required=True, help="Native checkpoint chunk size")
    parser.add_argument("--sample-rate", type=int, required=True, help="Native checkpoint sample rate")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for generation or variation")
    parser.add_argument("--source", type=Path, help="Audio input for variation or interpolation")
    parser.add_argument("--target", type=Path, help="Second audio input for interpolation")
    parser.add_argument("--noise-level", type=float, default=0.7, help="Noise level for audio inputs, in (0, 1]")
    parser.add_argument("--position", type=float, default=0.5, help="Interpolation position from source (0) to target (1)")
    parser.add_argument("--crop-offset", type=int, default=0, help="Offset in frames after resampling each input")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if min(args.sample_rate, args.steps) < 1 or not 0 <= args.seed <= 2**63 - 1:
        parser.error("sample rate, steps, or seed out of range")
    # The original 14-stage model downsamples 13 times. Its deepest upsampler
    # needs at least three frames for reflection padding.
    stride = 2**13
    if args.frames < 3 * stride or args.frames % stride:
        parser.error("frames must be a multiple of 8192 and at least 24576")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.target is not None and args.source is None:
        parser.error("--target requires --source")
    if args.source is not None and (not 0 < args.noise_level <= 1 or args.crop_offset < 0):
        parser.error("noise level or crop offset out of range")
    if args.target is not None and not 0 <= args.position <= 1:
        parser.error("position must be between 0 and 1")
    try:
        backend = select_device(args.device)
        input_options = dict(frames=args.frames, sample_rate=args.sample_rate, crop_offset=args.crop_offset)
        source = read_audio(args.source, **input_options) if args.source is not None else None
        target = read_audio(args.target, **input_options) if args.target is not None else None
        model = load_dance_diffusion(args.checkpoint, backend)
        if target is not None:
            audio = interpolate_ddim(
                model, backend, source, target,
                steps=args.steps, noise_level=args.noise_level, position=args.position,
            )
        elif source is not None:
            audio = vary_ddim(
                model, backend, source, steps=args.steps, seed=args.seed, noise_level=args.noise_level,
            )
        else:
            audio = generate_ddim(model, backend, frames=args.frames, steps=args.steps, seed=args.seed)
        write_wav(args.output, audio[0], args.sample_rate)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Generation failed: {exc}\n")
    print(f"Wrote {args.output} using {backend.device}")


if __name__ == "__main__":
    main()
