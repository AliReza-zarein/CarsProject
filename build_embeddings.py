import pandas as pd
import numpy as np
from tqdm import tqdm

from config import DATABASE_DIR, EMBEDDING_DIR
from src.database import EmbeddingDatabase
from src.feature_extractor import FeatureExtractor
from src.preprocessing import LogoPreprocessor
from src.utils import load_image


def main() -> None:

    manifest = pd.read_csv(
        DATABASE_DIR / "manifest.csv"
    )

    extractor = FeatureExtractor()

    preprocessor = LogoPreprocessor()

    embeddings = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):

        image = load_image(row.logo)

        image = preprocessor.preprocess(image)

        embeddings.append(
            extractor.extract(image)
        )

    database = EmbeddingDatabase()

    database.embeddings = np.vstack(embeddings).astype(np.float32)

    database.save(
        EMBEDDING_DIR
    )


if __name__ == "__main__":
    main()