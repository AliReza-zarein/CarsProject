from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.database import EmbeddingDatabase
from src.feature_extractor import FeatureExtractor

from src.factory import get_feature_extractor


@dataclass(slots=True)
class SearchResult:
    path: Path
    score: float


class LogoRetriever:
    def __init__(self, database: EmbeddingDatabase, extractor: FeatureExtractor) -> None:

        self.database = database
        self.extractor = extractor

        # self.extractor = get_feature_extractor()

    def search(self, image: np.ndarray, top_k: int = 10) -> list[SearchResult]:

        query_embedding = self.extractor.extract(image)

        similarities = self.database.embeddings @ query_embedding

        indices = np.argsort(similarities)[::-1][:top_k]

        return [
            SearchResult(
                path=Path(self.database.manifest.iloc[index]["image"]),
                score=float(similarities[index]),)
            for index in indices
        ]

    def search_file(self, image_path: str | Path, top_k: int = 10) -> list[SearchResult]:

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(image_path)

        return self.search(image, top_k)