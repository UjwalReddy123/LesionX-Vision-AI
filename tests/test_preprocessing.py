"""Synthetic preprocessing tests."""
import pandas as pd
from src.data.metadata_processor import MetadataPreprocessor


def test_metadata_preprocessing_trains_only_from_supplied_train_frame():
    train = pd.DataFrame({"age": [10.0, 20.0, None], "site": ["face", "arm", None]})
    processor = MetadataPreprocessor(["age"], ["site"])
    matrix = processor.fit_transform(train)
    assert matrix.shape[0] == 3
    test = pd.DataFrame({"age": [30.0], "site": ["unknown_new_category"]})
    assert processor.transform(test).shape[0] == 1
