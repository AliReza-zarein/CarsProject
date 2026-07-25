from functools import lru_cache

from src.feature_extractor import FeatureExtractor
from src.preprocessing import LogoPreprocessor


@lru_cache(maxsize=1)
def get_feature_extractor() -> FeatureExtractor:
    return FeatureExtractor()


@lru_cache(maxsize=1)
def get_preprocessor() -> LogoPreprocessor:
    return LogoPreprocessor()