from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import DATASET_DIR, DATABASE_DIR, LOGO_DIR, YOLO_CONFIDENCE, YOLO_MODEL_PATH
from src.detectors import CenterCropDetector, YoloLogoDetector
from src.utils import list_images, load_image, save_image


def main() -> None:

    yolo = YoloLogoDetector(
        YOLO_MODEL_PATH,
        YOLO_CONFIDENCE,
    )

    fallback = CenterCropDetector()

    rows: list[dict] = []

    images = list_images(DATASET_DIR)

    for image_path in tqdm(images):

        image = load_image(image_path)

        crop, bbox = yolo.detect(image)

        detector = "yolo"

        if bbox is None:

            crop, bbox = fallback.detect(image)

            detector = "fallback"

        output_path = LOGO_DIR / image_path.name

        save_image(output_path, crop)

        rows.append(
            {
                "image": str(image_path),
                "logo": str(output_path),
                "detector": detector,
                "x1": bbox[0],
                "y1": bbox[1],
                "x2": bbox[2],
                "y2": bbox[3],
            }
        )

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(
        DATABASE_DIR / "manifest.csv",
        index=False,
    )


if __name__ == "__main__":
    main()