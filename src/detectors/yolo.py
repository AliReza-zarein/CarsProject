from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.detectors.base import BaseLogoDetector


class YoloLogoDetector(BaseLogoDetector):

    def __init__(self, model_path: Path, confidence: float = 0.35) -> None:

        self.model = YOLO(str(model_path))

        self.confidence = confidence

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:

        result = self.model.predict(
            image,
            verbose=False,
            conf=self.confidence,
        )[0]

        if len(result.boxes) == 0:
            return image, None

        boxes = result.boxes
        best_index = int(boxes.conf.argmax())
        box = boxes.xyxy[best_index].cpu().numpy().astype(int)

        x1, y1, x2, y2 = box

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        crop = image[y1:y2, x1:x2]

        return crop, (x1, y1, x2, y2)