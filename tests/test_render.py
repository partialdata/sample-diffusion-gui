from pathlib import Path
import tempfile
import unittest

import torch

from main_gui import DEFAULTS
from utility.inference import read_ema_weights
from utility.render import create_job, import_checkpoint, set_export_level


class CheckpointImportTests(unittest.TestCase):
    def test_trimmed_import_preserves_ema_and_protects_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "original.ckpt"
            destination = Path(directory) / "models" / "trimmed.ckpt"
            weight = torch.arange(4, dtype=torch.float16)
            torch.save({
                "state_dict": {"diffusion_ema.weight": weight, "diffusion.weight": weight + 1},
                "optimizer_states": [{"step": 12}],
                "model_config": {"diffusion_config": {"n_attn_layers": 3}},
            }, source)
            original = source.read_bytes()
            self.assertEqual(import_checkpoint(source, destination, trim=True), destination)
            weights, attention = read_ema_weights(destination)
            self.assertEqual(attention, 3)
            self.assertEqual(weights["weight"].dtype, torch.float16)
            torch.testing.assert_close(weights["weight"], weight)
            trimmed = destination.read_bytes()
            with self.assertRaises(FileExistsError):
                import_checkpoint(source, destination, trim=False)
            self.assertEqual(destination.read_bytes(), trimmed)
            self.assertEqual(source.read_bytes(), original)


class ExportLevelTests(unittest.TestCase):
    def test_quiet_stereo_audio_gets_one_gain_and_preserves_silence(self):
        sample = torch.tensor([[0.02, -0.01], [0.01, -0.005]])
        result = set_export_level(sample, normalize=True, tame=True)
        self.assertAlmostEqual(result.abs().max().item(), 10 ** (-3 / 20), places=6)
        torch.testing.assert_close(result[0], 2 * result[1])
        torch.testing.assert_close(set_export_level(sample, normalize=False, tame=True), sample * 0.5)
        silence = torch.zeros_like(sample)
        torch.testing.assert_close(set_export_level(silence, normalize=True, tame=True), silence)


class TinyRenderTests(unittest.TestCase):
    def test_tiny_choice_uses_native_clip_format_and_rejects_variation(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            folder = models / "tiny-audio-diffusion" / "kicks"
            folder.mkdir(parents=True)
            (folder / "kicks_v7.ckpt").touch()
            (folder / "config.yaml").touch()
            controls = dict(DEFAULTS, model="Tiny Audio Diffusion — Kicks")
            job = create_job(controls, models)
            self.assertEqual(job.model, folder / "kicks_v7.ckpt")
            self.assertEqual((job.sample_rate, job.frames), (44100, 32768))
            with self.assertRaisesRegex(ValueError, "supports Generation"):
                create_job(dict(controls, mode="Variation"), models)
