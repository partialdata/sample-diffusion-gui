"""Fine-tune the output block of a local Dance Diffusion model without telemetry."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest
import math
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import mse_loss

from utility.device import BACKENDS, select_device
from utility.inference import crash_coefficients, native_frames, place_dance_diffusion, read_audio, read_ema_weights

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_checkpoint(path, state, *, replace=False):
    with TemporaryDirectory(dir=path.parent) as directory:
        stage = Path(directory) / path.name
        torch.save(state, stage)
        if replace:
            stage.replace(path)
        else:
            path.hardlink_to(stage)


def finetune(args):
    frames = native_frames(args.frames)
    if args.steps < 1 or args.sample_rate < 1 or not 0 <= args.seed <= 2**63 - 1:
        raise ValueError("Use positive steps and sample rate, and a nonnegative 63-bit seed.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    output = args.run_dir.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        raise ValueError("Choose a run directory inside the checkout.")
    state_path = output / "state.pt"
    if args.resume and not state_path.is_file():
        raise ValueError("No state.pt found in the run directory to resume.")
    if not args.resume and output.exists():
        raise ValueError("Choose a new run directory or pass --resume.")

    device = select_device(args.device)
    sources = sorted(path for path in args.dataset.iterdir() if path.is_file() and path.suffix.lower() == ".wav")
    if not sources:
        raise ValueError("Add at least one WAV directly inside the dataset directory.")
    settings = {
        "checkpoint_sha256": digest(args.checkpoint),
        "dataset": {path.name: digest(path) for path in sources},
        "frames": frames,
        "sample_rate": args.sample_rate,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "device": str(device.device),
    }
    if not args.resume:
        output.mkdir(parents=True)
    with (output / ".train.lock").open("a+b") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another training process is using this run directory.") from error
        train(args, output, device, sources, settings)


def train(args, output, device, sources, settings):
    frames = settings["frames"]
    state_path = output / "state.pt"
    export_path = output / f"finetuned-{args.steps}_{args.sample_rate}_{frames}.ckpt"
    if args.export and export_path.exists():
        raise FileExistsError(export_path)

    state = None
    step = 0
    if args.resume:
        try:
            state = torch.load(state_path, weights_only=True, map_location="cpu")
        except (EOFError, UnpicklingError) as error:
            raise ValueError(f"Cannot safely read training state: {state_path}") from error
        if not isinstance(state, dict) or state.get("version") != 1 or state.get("settings") != settings:
            raise ValueError("Resume requires the same checkpoint, WAVs, audio format, optimizer settings and device.")
        if not {"step", "output_block", "optimizer", "rng"} <= state.keys():
            raise ValueError("The training state is incomplete.")
        step = state["step"]
        if type(step) is not int or step < 1 or step > args.steps or (step == args.steps and not args.export):
            raise ValueError("--steps specifies the total number of updates. Increase it to continue training.")
    print(f"Training output block on {device.device} in float32 • {len(sources)} WAV(s) • step {step}/{args.steps}",
          flush=True)
    weights, attention = read_ema_weights(args.checkpoint)
    model = place_dance_diffusion(weights, attention, device)
    del weights
    head = model.net[-1].requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.learning_rate, foreach=False, fused=False)
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    if state is not None:
        head.load_state_dict(state["output_block"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])

    for index in range(step, args.steps):
        source = sources[index % len(sources)]
        audio = read_audio(source, frames=frames, sample_rate=args.sample_rate).unsqueeze(0).to(device.device)
        time = torch.rand(1, generator=rng, dtype=torch.float32).to(device.device)
        noise = torch.randn(audio.shape, generator=rng, dtype=torch.float32).to(device.device)
        timestep, alpha, sigma = crash_coefficients(time)
        noised = alpha * audio + sigma * noise
        target = alpha * noise - sigma * audio
        optimizer.zero_grad(set_to_none=True)
        loss = mse_loss(model(noised, timestep), target)
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced non-finite loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1, error_if_nonfinite=True, foreach=False)
        optimizer.step()
        device.synchronize()
        write_checkpoint(state_path, {
            "version": 1, "settings": settings, "step": index + 1,
            "output_block": {name: tensor.cpu() for name, tensor in head.state_dict().items()},
            "optimizer": optimizer.state_dict(), "rng": rng.get_state(),
        }, replace=True)
        print(f"Step {index + 1}/{args.steps} • loss {loss.item():.6f} • {source.name}", flush=True)

    if args.export:
        # Vextra reads inference weights under the checkpoint's historical EMA key.
        write_checkpoint(export_path, {
            "state_dict": {f"diffusion_ema.{name}": tensor.cpu() for name, tensor in model.state_dict().items()},
            "model_config": {"diffusion_config": {"n_attn_layers": attention}},
        })
        print(f"Exported {export_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path, help="Directory containing the local WAVs")
    parser.add_argument("run_dir", type=Path, help="Project-local directory for resumable state")
    parser.add_argument("--steps", type=int, required=True, help="Total updates including any saved steps")
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--device", choices=BACKENDS, default="mps")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export", action="store_true", help="Write a compatible inference checkpoint")
    args = parser.parse_args()
    try:
        finetune(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Fine-tuning failed: {error}\n")


if __name__ == "__main__":
    main()
