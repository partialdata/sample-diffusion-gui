"""Project-local history and audio storage for completed renders."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import time_ns


@dataclass(frozen=True)
class Take:
    folder: Path
    original: Path
    preset: dict
    created: int
    name: str = ""

    @property
    def keeper(self):
        return self.folder / "audio.wav"

    @property
    def audio(self):
        return self.keeper if self.keeper.is_file() else self.original

    @property
    def title(self):
        batch_name = self.preset["settings"].get("custom_batch_name")
        return self.name or (f"{batch_name} • {self.original.name}" if batch_name else self.original.name)


class TakeHistory:
    def __init__(self, project):
        self.project = project.resolve()
        self.directory = self.project / "takes"

    def new_take(self, path, preset):
        # Relative paths keep history portable when the checkout moves.
        path = path.resolve()
        identity = sha256(str(self._stored_path(path)).encode()).hexdigest()
        return Take(self.directory / identity, path, preset, time_ns())

    def _stored_path(self, path):
        return path.relative_to(self.project) if path.is_relative_to(self.project) else path

    def save(self, take):
        take.folder.mkdir(parents=True, exist_ok=True)
        data = dict(version=1, original=str(self._stored_path(take.original)), preset=take.preset,
                    created=take.created, name=take.name)
        with TemporaryDirectory(dir=take.folder) as directory:
            staged = Path(directory) / "take.json"
            staged.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            staged.replace(take.folder / "take.json")

    def keep(self, take, name):
        take.folder.mkdir(parents=True, exist_ok=True)
        if not take.keeper.is_file():
            with TemporaryDirectory(dir=take.folder) as directory:
                staged = Path(directory) / "audio.wav"
                shutil.copyfile(take.original, staged)
                staged.replace(take.keeper)
        keeper = replace(take, name=name)
        self.save(keeper)
        return keeper

    def load(self, *, keepers_only=False):
        takes = []
        for record in self.directory.glob("*/take.json"):
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
                if not self._valid_record(data):
                    continue
                take = Take(record.parent, self.project / data["original"], data["preset"],
                            data["created"], data["name"])
            except (OSError, ValueError):
                continue
            if not keepers_only or take.name:
                takes.append(take)
        return sorted(takes, key=lambda take: take.created, reverse=True)

    @staticmethod
    def _valid_record(data):
        if not isinstance(data, dict) or data.get("version") != 1:
            return False
        preset = data.get("preset")
        return (
            isinstance(data.get("original"), str) and bool(data["original"])
            and type(data.get("created")) is int and isinstance(data.get("name"), str)
            and isinstance(preset, dict) and preset.get("version") == 1
            and isinstance(preset.get("settings"), dict)
        )
