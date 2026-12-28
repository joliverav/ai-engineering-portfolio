from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

BINARY_FEATURES = [
    "sex",
    "fbs",
    "exang"
]

CATEGORICAL_FEATURES = [
    "cp",
    "restecg",
    "slope",
    "ca",
    "thal"
]

FEATURES = (
    NUMERICAL_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
)

TARGET = "target"


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted feature preprocessing transformer."""

    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )