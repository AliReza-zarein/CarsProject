from pathlib import Path

import cv2
import streamlit as st

from config import EMBEDDING_DIR, YOLO_CONFIDENCE, YOLO_MODEL_PATH, TOP_K
from src.database import EmbeddingDatabase
from src.detectors import CenterCropDetector, YoloLogoDetector
from src.feature_extractor import FeatureExtractor
from src.preprocessing import LogoPreprocessor
from src.search_engine import SearchEngine
from src.cache import get_engine
import numpy as np


st.set_page_config(
    page_title="Car Logo Retrieval",
    layout="wide",
)

st.title("🚗 Car Logo Retrieval")


database = EmbeddingDatabase.load(
    EMBEDDING_DIR,
)

engine = get_engine()

uploaded = st.file_uploader(
    "Upload Logo",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:

    file_bytes = uploaded.read()

    image = cv2.imdecode(
        np.frombuffer(file_bytes, np.uint8),
        cv2.IMREAD_COLOR,
    )

    detector, crop, bbox, results = engine.search(image,  TOP_K)

    st.write(f"Detector : {detector}")

    st.image(
        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        width=250,
    )

    st.divider()

    cols = st.columns(5)

    for index, result in enumerate(results):

        img = cv2.imread(str(result.path))

        cols[index % 5].image(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            caption=f"{result.score:.3f}",
            use_container_width=True,
        )