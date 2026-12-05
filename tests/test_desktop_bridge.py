"""Regression coverage for Studio's pre-existing render destinations and history."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import desktop_bridge
from utility import render
from utility.render import ROOT
from utility.take_history import TakeHistory


class StudioCompatibilityTests(unittest.TestCase):
    def test_preserves_explicit_output_outside_the_project_and_local_default(self):
        with TemporaryDirectory(dir=ROOT / "tmp") as fixture:
            project = Path(fixture) / "checkout"
            model_folder = project / "models"
            model_folder.mkdir(parents=True)
            (model_folder / "example.ckpt").touch()
            external = Path(fixture) / "Sample Library"
            with patch.object(desktop_bridge, "ROOT", project), patch.object(render, "ROOT", project):
                default = desktop_bridge.controls({"model": "example.ckpt"})
                external_settings = desktop_bridge.controls({"model": "example.ckpt", "output_path": str(external)})
                self.assertEqual(render.create_job(default, model_folder).output,
                                 project / "output" / "Generation" / "example")
                self.assertEqual(render.create_job(external_settings, model_folder).output,
                                 external / "Generation" / "example")

    def test_existing_external_take_is_visible_and_previews_from_a_local_copy(self):
        with TemporaryDirectory(dir=ROOT / "tmp") as fixture:
            library = Path(fixture)
            project = library / "project"
            project.mkdir()
            original = library / "old take.wav"
            sf.write(original, np.zeros(256), 44100)
            history = TakeHistory(project)
            take = history.new_take(original, {"version": 1, "settings": {}})
            history.save(take)

            with patch.object(desktop_bridge, "ROOT", project):
                saved = history.load()[0]
                self.assertEqual(desktop_bridge.describe_take(saved)["path"], str(original))
                preview, seconds = desktop_bridge.prepare_preview(saved.audio, project)
                self.assertIsNone(seconds)
                self.assertTrue(preview.is_relative_to(project))
                self.assertEqual(preview.read_bytes(), original.read_bytes())

                original.unlink()
                self.assertIsNone(desktop_bridge.describe_take(history.load()[0])["path"])

    def test_large_take_preview_keeps_full_source(self):
        with TemporaryDirectory(dir=ROOT / "tmp") as fixture:
            project = Path(fixture)
            original = project / "long take.wav"
            sf.write(original, np.zeros(44100 * 2), 44100)

            with (
                patch.object(desktop_bridge, "ROOT", project),
                patch.object(desktop_bridge, "MAX_PREVIEW_BYTES", 100_000),
                patch.object(desktop_bridge, "LONG_PREVIEW_SECONDS", 1),
            ):
                preview, seconds = desktop_bridge.prepare_preview(original, project)
                self.assertEqual(seconds, 1)
                self.assertEqual(sf.info(preview).frames, 44100)
                self.assertEqual(sf.info(original).frames, 88200)
