import joblib
import pandas as pd

from preprocessing import FEATURES
from train import MODEL_PATH


def predict(model, input_data: dict) -> dict:
    """Generate a prediction from a single observation."""

    missing_features = set(FEATURES) - set(input_data)
    unexpected_features = set(input_data) - set(FEATURES)

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected_features)}"
        )

    sample = pd.DataFrame([input_data])[FEATURES]

    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]

    return {
        "prediction": int(prediction),
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(
                model.classes_,
                probabilities
            )
        }
    }


def main():

    model = joblib.load(MODEL_PATH)

    sample = {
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

    result = predict(model, sample)

    print("Prediction:", result)


if __name__ == "__main__":
    main()