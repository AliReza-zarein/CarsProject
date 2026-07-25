import numpy as np

from config import FALLBACK_HEIGHT_RATIO, FALLBACK_WIDTH_RATIO
from src.detectors.base import BaseLogoDetector


class CenterCropDetector(BaseLogoDetector):

    def __init__(
        self,
        width_ratio: float = FALLBACK_WIDTH_RATIO,
        height_ratio: float = FALLBACK_HEIGHT_RATIO,
    ) -> None:

        self.width_ratio = width_ratio
        self.height_ratio = height_ratio

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:

        h, w = image.shape[:2]

        crop_w = int(w * self.width_ratio)
        crop_h = int(h * self.height_ratio)

        x1 = (w - crop_w) // 2

        # از بالای کاپوت شروع شود
        y1 = int(h * 0.10)

        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)

        return image[y1:y2, x1:x2], (x1, y1, x2, y2)