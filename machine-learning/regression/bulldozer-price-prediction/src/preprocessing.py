import numpy as np

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from src.feature_engineering import engineer_features


def normalize_categories(df):
    """Normalize categorical values and preserve missingness."""
    return df.astype("string").fillna("__MISSING__").astype(object)


def build_preprocessing_pipeline() -> Pipeline:

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True,
            keep_empty_features=True
        ))
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("normalize", FunctionTransformer(normalize_categories)),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    # Apply transformations according to feature types
    preprocessor = ColumnTransformer([
        (
            "num",
            numerical_pipeline,
            make_column_selector(dtype_include=np.number)
        ),
        (
            "cat",
            categorical_pipeline,
            make_column_selector(dtype_exclude=np.number)
        )
    ])

    return Pipeline([
        ("features", FunctionTransformer(engineer_features)),
        ("preprocessor", preprocessor)
    ])


def build_pipeline(regressor) -> Pipeline:
    """Combine preprocessing and model training."""

    return Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("regressor", regressor)
    ])