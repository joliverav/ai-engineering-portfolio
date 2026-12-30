from pathlib import Path
from pprint import pprint

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_log_error,
    r2_score
)

from src.data import load_data, validate_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42


def evaluate_regression(y_true, y_pred):
    """Calculate regression performance metrics."""

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSLE": root_mean_squared_log_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }


def build_error_report(df, predictions):
    """Create an observation-level prediction error report."""

    report = pd.DataFrame({
        "SalesID": df["SalesID"].to_numpy(),
        "ProductGroup": df["ProductGroup"].to_numpy(),
        "actual_price": df["SalePrice"].to_numpy(),
        "predicted_price": predictions
    })

    report["error"] = (
        report["predicted_price"] - report["actual_price"]
    )

    report["absolute_error"] = report["error"].abs()

    report["squared_log_error"] = (
        np.log1p(report["predicted_price"])
        - np.log1p(report["actual_price"])
    ) ** 2

    report["price_band"] = pd.qcut(
        report["actual_price"],
        q=4,
        duplicates="drop"
    )

    return report


def summarize_errors(report, group_column):
    """Calculate error metrics for data segments."""

    summary = report.groupby(
        group_column,
        observed=True,
        dropna=False
    ).agg(
        samples=("actual_price", "size"),
        MAE=("absolute_error", "mean"),
        mean_bias=("error", "mean"),
        MSLE=("squared_log_error", "mean")
    )

    summary["RMSLE"] = np.sqrt(summary["MSLE"])

    return (
        summary
        .drop(columns="MSLE")
        .sort_values("RMSLE", ascending=False)
    )


def calculate_feature_importance(model, X_valid, y_valid):
    """Calculate permutation importance using validation data."""

    X_sample = X_valid.sample(
        n=min(2000, len(X_valid)),
        random_state=RANDOM_STATE
    )

    y_sample = y_valid.loc[X_sample.index]

    importance = permutation_importance(
        estimator=model,
        X=X_sample,
        y=y_sample,
        scoring="neg_root_mean_squared_log_error",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    return pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )


def plot_feature_importance(importance_df, output_path):
    """Plot the top 15 features by permutation importance."""

    top_features = (
        importance_df
        .head(15)
        .sort_values("importance_mean")
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        top_features["feature"],
        top_features["importance_mean"],
        xerr=top_features["importance_std"]
    )

    ax.set_title("Permutation Feature Importance")
    ax.set_xlabel("Increase in RMSLE")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():

    # 1. Load and validate datasets
    train, valid, test = load_data()

    validate_data(train, valid, test)

    # 2. Load the fitted pipeline
    model = joblib.load(MODEL_PATH)

    # 3. Separate features and targets
    X_valid = valid.drop(columns="SalePrice")
    y_valid = valid["SalePrice"]

    # 4. Generate validation predictions
    predictions = model.predict(X_valid)

    # 5. Calculate overall metrics
    print("\nValidation metrics:")
    pprint(evaluate_regression(y_valid, predictions))

    # 6. Build individual error report
    report = build_error_report(valid, predictions)

    # 7. Analyze prediction errors by segment
    price_errors = summarize_errors(
        report, "price_band"
    )

    product_errors = summarize_errors(
        report, "ProductGroup"
    )

    print("\nErrors by price band:")
    print(price_errors)

    print("\nErrors by product group:")
    print(product_errors)

    # 8. Save error analysis
    RESULTS_DIR.mkdir(exist_ok=True)

    report.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False
    )

    price_errors.to_csv(
        RESULTS_DIR / "errors_by_price_band.csv"
    )

    product_errors.to_csv(
        RESULTS_DIR / "errors_by_product_group.csv"
    )

    # 9. Calculate feature importance
    print("\nCalculating feature importance...")

    importance_df = calculate_feature_importance(
        model,
        X_valid,
        y_valid
    )

    importance_df.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False
    )

    # 10. Generate visualization
    plot_feature_importance(
        importance_df,
        RESULTS_DIR / "feature_importance.png"
    )

    print("\nTop 15 features:")
    print(importance_df.head(15))

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()