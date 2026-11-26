"""Leakage-safe tabular metadata preprocessing."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class MetadataPreprocessor:
    def __init__(self, numeric_columns: list[str], categorical_columns: list[str]):
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
        categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        self.numeric_columns = list(numeric_columns); self.categorical_columns = list(categorical_columns)
        self.transformer = ColumnTransformer([("numeric", numeric, self.numeric_columns),
                                              ("categorical", categorical, self.categorical_columns)], verbose_feature_names_out=False)
        self._fitted = False
    def fit(self, frame: pd.DataFrame):
        self.transformer.fit(frame); self._fitted = True; return self
    def transform(self, frame: pd.DataFrame):
        if not self._fitted: raise RuntimeError("Fit preprocessing on training data first")
        return self.transformer.transform(frame)
    def fit_transform(self, frame: pd.DataFrame): return self.fit(frame).transform(frame)
