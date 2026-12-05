from pathlib import Path
import json
import os
import select
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import torch

from main_gui import DEFAULTS, GROWL, growl_controls, load_preset, source_slice, take_preset
from utility.device import select_device
from utility.inference import read_audio, read_ema_weights, write_wav
from utility.render import RenderModelCache, create_job, import_checkpoint, render, set_export_level
from utility.stable_audio import BASE_LABEL, POST_TRAINED_LABEL, StableWorker
from utility.take_history import TakeHistory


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


class BatchRenderTests(unittest.TestCase):
    def test_stop_keeps_completed_wav_and_cache_reloads_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.ckpt"
            path.touch()
            job = create_job(dict(DEFAULTS, model=path.name, output_path=str(root), device="cpu",
                                  batch_loop="3", steps="2"), root)
            cancel = Event()
            files = []

            def completed(path):
                files.append(path)
                cancel.set()

            def zero_velocity(signal, timestep):
                return torch.zeros_like(signal)

            cache = RenderModelCache()
            with patch("utility.render._load_render_model", return_value=zero_velocity) as load:
                result = render(job, lambda _: None, cancel=cancel, file_ready=completed, cache=cache)
                self.assertTrue(result.cancelled)
                self.assertEqual(result.count, 1)
                self.assertEqual(list(job.output.glob("batch-*/*.wav")), files)
                self.assertTrue(files[0].is_file())
                self.assertEqual(render(job, lambda _: None, cache=cache).count, 3)
                self.assertEqual(load.call_count, 1)
                path.write_text("updated")
                render(job, lambda _: None, cache=cache)
                self.assertEqual(load.call_count, 2)

    def test_stop_interrupts_ddim_before_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.ckpt"
            path.touch()
            job = create_job(dict(DEFAULTS, model=path.name, output_path=str(root), device="cpu", steps="3"), root)
            cancel = Event()

            def zero_velocity(signal, timestep):
                cancel.set()
                return torch.zeros_like(signal)

            with patch("utility.render._load_render_model", return_value=zero_velocity):
                result = render(job, lambda _: None, cancel=cancel)
            self.assertTrue(result.cancelled)
            self.assertEqual(result.count, 0)
            self.assertEqual(list(job.output.iterdir()), [])


class StableWorkerTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "the local Metal worker uses a POSIX pipe")
    def test_worker_parent_pipe_closure_cleans_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / ".stable-test"
            staging.mkdir()
            wav = root / "completed.wav"
            wav.write_bytes(b"completed audio")
            (staging / "incomplete.partial").write_bytes(b"partial audio")
            script = (
                "from pathlib import Path\n"
                "import sys, time\n"
                "from scripts.stable_audio_worker import ParentWatch\n"
                "parent = ParentWatch()\n"
                "with parent.io_lock:\n"
                "    parent.staging = Path(sys.argv[1])\n"
                "print('ready', flush=True)\n"
                "time.sleep(20)\n"
            )
            read_fd, write_fd = os.pipe()
            try:
                env = dict(os.environ, VEXTRA_STABLE_WATCH_FD=str(read_fd))
                with subprocess.Popen([sys.executable, "-c", script, str(staging)], env=env,
                                      pass_fds=(read_fd,), stdout=subprocess.PIPE) as process:
                    try:
                        self.assertTrue(select.select([process.stdout], [], [], 5)[0])
                        self.assertEqual(process.stdout.readline(), b"ready\n")
                        os.close(write_fd)
                        write_fd = None
                        self.assertEqual(process.wait(timeout=5), 0)
                        self.assertFalse(staging.exists())
                        self.assertEqual(wav.read_bytes(), b"completed audio")
                    finally:
                        if process.poll() is None:
                            process.kill()
            finally:
                os.close(read_fd)
                if write_fd is not None:
                    os.close(write_fd)

    def test_worker_reuse_cancel_recovery_and_checkpoint_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / "runtimes" / "stable-audio" / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            script = root / "scripts" / "stable_audio_worker.py"
            script.parent.mkdir()
            script.write_text(
                "import json, sys, time, uuid\n"
                "from pathlib import Path\n"
                "tag = uuid.uuid4().hex\n"
                "for line in sys.stdin:\n"
                "    job = json.loads(line)\n"
                "    staging = Path(job['staging'])\n"
                "    path = staging.parent / '01_01_01_42.wav'\n"
                "    partial = staging / '01_01_01_42.partial'\n"
                "    partial.write_text(tag)\n"
                "    partial.rename(path)\n"
                "    if job['loops'] > 1:\n"
                "        time.sleep(10)\n"
                "    (staging / 'done').touch()\n",
                encoding="utf-8",
            )
            model = root / "stable-audio-3-small-sfx-base"
            encoder = model / "t5gemma-b-b-ul2"
            encoder.mkdir(parents=True)
            config = model / "model_config.json"
            for path in (model / "model.safetensors", config, encoder / "config.json",
                         encoder / "model.safetensors", encoder / "tokenizer.json"):
                path.touch()

            worker = StableWorker(root)
            backend = select_device("cpu")
            values = DEFAULTS | GROWL | {"device": "cpu", "seed": "42"}

            def run(label, *, stop_early=False):
                stop = Event()
                job = create_job(dict(values, batch_loop="2" if stop_early else "1"), root)
                output = root / label
                output.mkdir()
                files = []

                def ready(path):
                    files.append(path)
                    if stop_early:
                        stop.set()

                self.assertEqual(worker.render(job, backend, output, lambda _: None, ready, stop),
                                 (1, stop_early))
                return files[0].read_text(encoding="utf-8")

            try:
                original = run("first")
                self.assertEqual(original, run("reused"))
                self.assertEqual(original, run("cancelled", stop_early=True))
                restarted = run("restarted")
                self.assertNotEqual(original, restarted)
                config.write_text("updated", encoding="utf-8")
                self.assertNotEqual(restarted, run("checkpoint-replaced"))
            finally:
                worker.close()


class DesktopWorkflowTests(unittest.TestCase):
    def test_named_take_reopens_after_the_checkout_moves_and_original_is_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkout"
            output = root / "output"
            output.mkdir(parents=True)
            path = output / "01_01_01_42.wav"
            write_wav(path, torch.full((2, 64), 0.1), 44100)
            wav = path.read_bytes()
            preset = take_preset(path, DEFAULTS | GROWL)
            history = TakeHistory(root)
            take = history.new_take(path, preset)
            history.save(take)
            self.assertEqual(history.load(), [take])
            self.assertEqual(history.load(keepers_only=True), [])

            history.keep(take, "Talking bass")
            path.unlink()
            moved = root.rename(root.with_name("moved"))
            reopened = TakeHistory(moved).load(keepers_only=True)[0]
            self.assertEqual(reopened.title, "Talking bass")
            self.assertEqual(reopened.audio.read_bytes(), wav)
            self.assertEqual(reopened.preset, preset)
            self.assertEqual(reopened.original, moved / "output" / path.name)

    def test_preset_uses_render_seed_and_current_output_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "stable-audio-3-small-sfx-base"
            encoder = model / "t5gemma-b-b-ul2"
            encoder.mkdir(parents=True)
            for path in (model / "model.safetensors", model / "model_config.json", encoder / "config.json",
                         encoder / "model.safetensors", encoder / "tokenizer.json"):
                path.touch()
            controls = DEFAULTS | GROWL
            preset = take_preset(Path("02_01_03_123.wav"), controls)
            controls["text_prompt"] = "Changed after rendering"
            path = root / "growl.json"
            path.write_text(json.dumps(preset), encoding="utf-8")
            restored = load_preset(path, "current/output", root)
            self.assertEqual(restored["seed"], "123")
            self.assertEqual(restored["text_prompt"], GROWL["text_prompt"])
            self.assertEqual(restored["output_path"], "current/output")
            self.assertEqual(preset["sample"], 3)

            self.assertEqual(growl_controls(root)["model"], BASE_LABEL)
            upgraded_model = root / "stable-audio-3-small-sfx"
            upgraded_model.mkdir()
            (upgraded_model / "t5gemma-b-b-ul2").symlink_to(encoder, target_is_directory=True)
            (upgraded_model / "model.safetensors").touch()
            (upgraded_model / "model_config.json").touch()
            upgraded_controls = DEFAULTS | growl_controls(root)
            self.assertEqual(upgraded_controls["model"], POST_TRAINED_LABEL)
            upgraded = create_job(upgraded_controls, root)
            self.assertEqual((upgraded.model, upgraded.steps), (upgraded_model, 8))
            self.assertEqual((upgraded.stable.model.sampler, upgraded.stable.model.guidance), ("pingpong", 1))
            restored = create_job(load_preset(path, "current/output", root), root)
            self.assertEqual((restored.model, restored.steps), (model, 50))
            self.assertEqual((restored.stable.model.sampler, restored.stable.model.guidance), ("euler", 7))

    def test_source_audition_uses_render_crop_after_resampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source with spaces.wav"
            audio = torch.linspace(-0.5, 0.5, 16000).repeat(2, 1)
            write_wav(path, audio, 16000)
            values = dict(DEFAULTS, audio_source=str(path), sample_rate="48000", chunk_size="24576",
                          crop_offset="12000")
            preview, rate, label = source_slice(values)
            self.assertEqual(rate, 48000)
            self.assertEqual(label, "source with spaces.wav at 0.25 s")
            expected = read_audio(path, frames=24576, sample_rate=48000, crop_offset=12000)
            torch.testing.assert_close(preview, expected, rtol=0, atol=0)
