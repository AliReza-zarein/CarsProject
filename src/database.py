from pathlib import Path

import numpy as np
import pandas as pd


class EmbeddingDatabase:

    def __init__(self) -> None:

        self.manifest: pd.DataFrame | None = None

        self.embeddings: np.ndarray | None = None

    def save(self, directory: Path) -> None:

        directory.mkdir(parents=True, exist_ok=True)

        np.save(directory / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, directory: Path) -> "EmbeddingDatabase":

        db = cls()

        db.embeddings = np.load(directory / "embeddings.npy")

        db.manifest = pd.read_csv(
            directory.parent / "manifest.csv"
        )

        return db