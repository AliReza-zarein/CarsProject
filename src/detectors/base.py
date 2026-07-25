from abc import ABC, abstractmethod

import numpy as np


class BaseLogoDetector(ABC):

    @abstractmethod
    def detect(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """Return logo crop and its bounding box."""
        raise NotImplementedError