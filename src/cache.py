import streamlit as st

from config import EMBEDDING_DIR, YOLO_CONFIDENCE, YOLO_MODEL_PATH
from src.database import EmbeddingDatabase
from src.detectors import CenterCropDetector, YoloLogoDetector
from src.feature_extractor import FeatureExtractor
from src.preprocessing import LogoPreprocessor
from src.search_engine import SearchEngine


@st.cache_resource
def get_engine() -> SearchEngine:

    database = EmbeddingDatabase.load(
        EMBEDDING_DIR,
    )

    return SearchEngine(
        database=database,
        extractor=FeatureExtractor(),
        yolo=YoloLogoDetector(
            YOLO_MODEL_PATH,
            YOLO_CONFIDENCE,
        ),
        fallback=CenterCropDetector(),
        preprocessor=LogoPreprocessor(),
    )