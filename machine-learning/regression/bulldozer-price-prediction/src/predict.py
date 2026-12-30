from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def predict_prices(model, df: pd.DataFrame) -> pd.DataFrame:
    """Predict sale prices and preserve transaction identifiers."""

    predictions = model.predict(df)

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions detected")

    if (predictions < 0).any():
        raise ValueError("Negative sale prices detected")

    return pd.DataFrame({
        "SalesID": df["SalesID"].to_numpy(),
        "SalePrice": predictions
    })


def main():

    # Load the previously trained pipeline
    model = joblib.load(MODEL_PATH)

    # Load unseen test data
    test = pd.read_csv(
        DATA_DIR / "Test.csv",
        parse_dates=["saledate"],
        low_memory=False
    )

    # Generate predictions
    predictions = predict_prices(model, test)

    # Save predictions
    RESULTS_DIR.mkdir(exist_ok=True)

    output_path = RESULTS_DIR / "test_predictions.csv"

    predictions.to_csv(output_path, index=False)

    print(predictions.head())
    print(f"\nTotal predictions: {len(predictions)}")
    print(f"Predictions saved: {output_path}")


if __name__ == "__main__":
    main()