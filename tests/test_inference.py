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
from utility.inference import (
    generate_dance, generate_ddim, interpolate_dance, interpolate_ddim, load_dance_diffusion,
    read_audio, vary_dance, vary_ddim, write_wav,
)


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

    def check_audio_inputs(self, backend_name):
        backend = select_device(backend_name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            time = torch.arange(240, dtype=torch.float32) / 24000
            sf.write(path, (0.25 * (2 * torch.pi * 440 * time).sin()).numpy(), 24000)
            source = read_audio(path, frames=512, sample_rate=48000, crop_offset=16)
            self.assertEqual(source.shape, (2, 512))
            torch.testing.assert_close(source[0], source[1])
            self.assertTrue(torch.all(source[:, 464:] == 0))
            with self.assertRaisesRegex(ValueError, "beyond"):
                read_audio(path, frames=512, sample_rate=48000, crop_offset=480)

            torch.manual_seed(17)
            model = tiny_dance_diffusion().eval().to(backend.device)
            options = dict(steps=6, noise_level=0.7)
            first = vary_ddim(model, backend, source, seed=41, batch_size=2, **options)
            second = vary_ddim(model, backend, source, seed=41, batch_size=2, **options)
            torch.testing.assert_close(first.cpu(), second.cpu())
            self.assertFalse(torch.allclose(first[0].cpu(), first[1].cpu()))
            self.assertEqual((first.device.type, first.shape), (backend_name, (2, 2, 512)))

            target = torch.stack((torch.zeros(512), -source[1]))
            endpoints = [
                interpolate_ddim(model, backend, source, target, position=pos, **options)
                for pos in (0, 0.5, 1)
            ]
            for audio in endpoints:
                self.assertEqual((audio.device.type, audio.shape), (backend_name, (1, 2, 512)))
                self.assertTrue(torch.isfinite(audio.cpu()).all())
            self.assertFalse(torch.allclose(endpoints[0].cpu(), endpoints[1].cpu()))
            self.assertFalse(torch.allclose(endpoints[1].cpu(), endpoints[2].cpu()))
            with self.assertRaisesRegex(ValueError, "Increase steps"):
                vary_ddim(model, backend, source, steps=2, seed=41, noise_level=0.001)

    def test_cpu_audio_inputs(self):
        self.check_audio_inputs("cpu")

    def check_iplms(self, backend_name):
        backend = select_device(backend_name)
        torch.manual_seed(17)
        model = tiny_dance_diffusion().eval().to(backend.device)
        settings = dict(steps=12, seed=41, frames=512)
        first = generate_dance(model, backend, sampler="V_IPLMS", **settings)
        second = generate_dance(model, backend, sampler="V_IPLMS", **settings)
        baseline = generate_ddim(model, backend, **settings)
        torch.testing.assert_close(first, second)
        self.assertFalse(torch.allclose(first, baseline))
        self.assertEqual((first.device.type, first.dtype), (backend_name, torch.float32))
        # Use a partial noise level to exercise the multistep history on both
        # the reversed interpolation schedule and the forward schedule.
        source = torch.linspace(-0.1, 0.1, 512).repeat(2, 1)
        audio_options = dict(steps=16, noise_level=0.7, sampler="V_IPLMS")
        variation = vary_dance(model, backend, source, seed=41, **audio_options)
        blended = interpolate_dance(model, backend, source, source.roll(64), position=0.5, **audio_options)
        for result in (variation, blended):
            self.assertEqual((result.device.type, result.shape), (backend_name, (1, 2, 512)))
            self.assertTrue(torch.isfinite(result).all())

    def test_cpu_iplms(self):
        self.check_iplms("cpu")

    @unittest.skipUnless(os.environ.get("TEST_MPS") == "1", "Set TEST_MPS=1 on a Metal-enabled host")
    def test_mps_iplms(self):
        self.check_iplms("mps")

    @unittest.skipUnless(os.environ.get("TEST_MPS") == "1", "Set TEST_MPS=1 on a Metal-enabled host")
    def test_mps_generation(self):
        self.check_generation("mps")

    @unittest.skipUnless(os.environ.get("TEST_MPS") == "1", "Set TEST_MPS=1 on a Metal-enabled host")
    def test_mps_audio_inputs(self):
        self.check_audio_inputs("mps")
