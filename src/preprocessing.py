import cv2
import numpy as np


class LogoPreprocessor:

    def __init__(self, image_size: tuple[int, int] = (224, 224)) -> None:
        self.image_size = image_size

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Enhance a logo image before feature extraction."""

        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_CUBIC)

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))

        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        kernel = np.array(
            [
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0],
            ],
            dtype=np.float32,
        )

        image = cv2.filter2D(image, -1, kernel)

        return image