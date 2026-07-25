from pathlib import Path

import cv2

from src.database import EmbeddingDatabase
from src.feature_extractor import FeatureExtractor
from src.preprocessing import LogoPreprocessor
from src.retriever import LogoRetriever
from src.detectors import CenterCropDetector, YoloLogoDetector


class SearchEngine:

    def __init__(
        self,
        database: EmbeddingDatabase,
        extractor: FeatureExtractor,
        yolo: YoloLogoDetector,
        fallback: CenterCropDetector,
        preprocessor: LogoPreprocessor,
    ) -> None:

        self.database = database
        self.extractor = extractor
        self.yolo = yolo
        self.fallback = fallback
        self.preprocessor = preprocessor

    def search(self, image, top_k: int = 10):

        crop, bbox = self.yolo.detect(image)

        detector = "YOLO"

        if bbox is None:

            crop, bbox = self.fallback.detect(image)

            detector = "Fallback"

        crop = self.preprocessor.preprocess(crop)

        retriever = LogoRetriever(
            self.database,
            self.extractor,
        )

        results = retriever.search(
            crop,
            top_k,
        )

        return detector, crop, bbox, results