from pathlib import Path

import cv2
import numpy as np

from config import SUPPORTED_EXTENSIONS


def list_images(directory: Path) -> list[Path]:
    """Return every image inside the dataset directory."""

    return sorted(
        file
        for file in directory.iterdir()
        if file.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_image(path: Path) -> np.ndarray:
    """Load image using OpenCV."""

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    return image

def ensure_directory(path: Path) -> None:
    """Create parent directory if it does not already exist."""

    path.parent.mkdir(parents=True, exist_ok=True)


def save_image(path: Path, image: np.ndarray) -> None:
    """Save image creating parent directories if needed."""

    ensure_directory(path)

    cv2.imwrite(str(path), image)