import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import soundfile as sf
import torch

from library.audio_diffusion.models import DiffusionAttnUnet1D
from utility.device import select_device
from utility.inference import generate_ddim, load_dance_diffusion, write_wav


def tiny_dance_diffusion():
    return DiffusionAttnUnet1D(SimpleNamespace(latent_dim=0), depth=3, n_attn_layers=1, c_mults=[32] * 3)


class InferenceTests(unittest.TestCase):
    def test_backend_overrides(self):
        self.assertEqual(select_device("cpu").device.type, "cpu")
        with patch("utility.device._is_available", return_value=False):
            with self.assertLogs("utility.device", level="WARNING"):
                self.assertEqual(select_device("auto").device.type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                select_device("cuda")

    def test_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.ckpt"
            torch.save({"state_dict": {"diffusion_ema.invalid": torch.zeros(1)}}, path)
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_dance_diffusion(path, select_device("cpu"), model=tiny_dance_diffusion())
            torch.save({"state_dict": {}, "extra": SimpleNamespace(value=1)}, path)
            with self.assertRaisesRegex(ValueError, "safely load"):
                load_dance_diffusion(path, select_device("cpu"), model=tiny_dance_diffusion())

    def check_generation(self, backend_name):
        backend = select_device(backend_name)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "fixture.ckpt"
            torch.manual_seed(17)
            weights = tiny_dance_diffusion().state_dict()
            torch.save(
                {"state_dict": {f"diffusion_ema.{name}": tensor.half() for name, tensor in weights.items()}},
                checkpoint,
            )
            model = load_dance_diffusion(checkpoint, backend, model=tiny_dance_diffusion())
            for tensor in (*model.parameters(), *model.buffers()):
                self.assertEqual(tensor.device.type, backend_name)
                self.assertEqual(tensor.dtype, torch.float32)
            first = generate_ddim(model, backend, frames=1024, steps=4, seed=41, batch_size=2)
            second = generate_ddim(model, backend, frames=1024, steps=4, seed=41, batch_size=2)
            backend.synchronize()
            torch.testing.assert_close(first.cpu(), second.cpu())
            self.assertEqual(first.shape, (2, 2, 1024))
            self.assertEqual(first.device.type, backend_name)

            wav = directory / "sample.wav"
            write_wav(wav, first[0], 48000)
            info = sf.info(wav)
            self.assertEqual((info.frames, info.channels, info.samplerate, info.subtype), (1024, 2, 48000, "PCM_16"))
            samples, _ = sf.read(wav)
            self.assertGreater(abs(samples).max(), 0)
            with self.assertRaises(FileExistsError):
                write_wav(wav, first[1], 48000)

    def test_cpu_generation(self):
        self.check_generation("cpu")

    @unittest.skipUnless(os.environ.get("TEST_MPS") == "1", "Set TEST_MPS=1 on a Metal-enabled host")
    def test_mps_generation(self):
        self.check_generation("mps")
