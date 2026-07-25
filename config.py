from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset" / "Car-front-face-datasets"

DATABASE_DIR: Path = PROJECT_ROOT / "database"

LOGO_DIR: Path = DATABASE_DIR / "logos"

EMBEDDING_DIR: Path = DATABASE_DIR / "embeddings"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")

LOGO_CROP_RATIO: float = 0.28

input_SIZE: tuple[int, int] = (224, 224)

EMBEDDING_DIR: Path = DATABASE_DIR / "embeddings"

TOP_K: int = 100

USE_GPU: bool = True

SHOW_DEBUG_IMAGES: bool = True

INPUT_SIZE: tuple[int, int] = (224, 224)

MODEL_DIR: Path = PROJECT_ROOT / "models"

YOLO_MODEL_PATH: Path = MODEL_DIR / "best.pt"

YOLO_CONFIDENCE: float = 0.35

FALLBACK_WIDTH_RATIO: float = 0.30

FALLBACK_HEIGHT_RATIO: float = 0.65

SIMILARITY_THRESHOLD = 0.72