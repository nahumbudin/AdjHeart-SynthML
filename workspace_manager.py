from pathlib import Path
from dataclasses import dataclass


@dataclass
class ModelWorkspace:
    root_dir: Path
    model_name: str

    @property
    def base_dir(self) -> Path:
        return self.root_dir / "Models" / self.model_name

    @property
    def config_dir(self) -> Path:
        return self.base_dir / "Config"

    @property
    def audio_dir(self) -> Path:
        return self.base_dir / "Audio"

    @property
    def npy_dir(self) -> Path:
        return self.base_dir / "SpectogramNumPy"

    @property
    def jpg_dir(self) -> Path:
        return self.base_dir / "SpectogramsJpg"

    @property
    def checkpoints_dir(self) -> Path:
        return self.base_dir / "Checkpoints"

    def ensure_structure(self):
        """Creates all required subfolders for this model if missing."""
        for folder in (
            self.config_dir,
            self.audio_dir,
            self.npy_dir,
            self.jpg_dir,
            self.checkpoints_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)
