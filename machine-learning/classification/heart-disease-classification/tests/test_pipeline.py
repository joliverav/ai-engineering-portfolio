import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, FEATURES
from predict import predict


@pytest.fixture
def sample():
    return {
        "age": 57,
        "sex": 1,
        "cp": 0,
        "trestbps": 150,
        "chol": 276,
        "fbs": 0,
        "restecg": 0,
        "thalach": 112,
        "exang": 1,
        "oldpeak": 0.6,
        "slope": 1,
        "ca": 1,
        "thal": 1
    }


@pytest.fixture
def model(sample):

    X = pd.DataFrame([
        sample,
        {**sample, "age": 45, "cp": 2}
    ])[FEATURES]

    y = [0, 1]

    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior"))
    ])

    return pipeline.fit(X, y)


def test_preprocessing(sample):

    preprocessor = build_preprocessor()
    X = pd.DataFrame([sample])

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == 13


def test_prediction(model, sample):

    result = predict(model, sample)

    assert result["prediction"] in [0, 1]
    assert set(result["probabilities"]) == {"0", "1"}


def test_probability_sum(model, sample):

    result = predict(model, sample)

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0)


def test_missing_feature(model, sample):

    del sample["age"]

    with pytest.raises(ValueError, match="Missing features"):
        predict(model, sample)


def test_unexpected_feature(model, sample):

    sample["unknown_feature"] = 100

    with pytest.raises(ValueError, match="Unexpected features"):
        predict(model, sample)