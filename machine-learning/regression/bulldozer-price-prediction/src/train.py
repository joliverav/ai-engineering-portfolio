import json
from pathlib import Path
from pprint import pprint
from time import perf_counter

import joblib
import numpy as np

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    TimeSeriesSplit,
    RandomizedSearchCV
)

from src.data import load_data, validate_data
from src.evaluate import evaluate_regression
from src.preprocessing import build_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42


def build_temporal_splits(X, n_splits=3):
    """Create chronological cross-validation folds."""

    sale_dates = X["saledate"].dt.normalize()

    unique_dates = (
        sale_dates
        .drop_duplicates()
        .sort_values()
    )

    splitter = TimeSeriesSplit(n_splits=n_splits)

    splits = []

    for train_idx, valid_idx in splitter.split(unique_dates):

        train_dates = unique_dates.iloc[train_idx]
        valid_dates = unique_dates.iloc[valid_idx]

        train_rows = np.flatnonzero(
            sale_dates.isin(train_dates)
        )

        valid_rows = np.flatnonzero(
            sale_dates.isin(valid_dates)
        )

        splits.append((train_rows, valid_rows))

    return splits


def tune_random_forest(X_train, y_train):
    """Tune Random Forest using temporal cross-validation."""

    pipeline = build_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

    param_grid = {
        "regressor__n_estimators": [40, 70, 100],
        "regressor__max_depth": [None, 20, 40],
        "regressor__min_samples_leaf": [1, 2, 4],
        "regressor__max_features": [0.5, 0.8, 1.0],
        "regressor__max_samples": [0.1, 0.25, 0.5]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=8,
        cv=build_temporal_splits(X_train),
        scoring="neg_root_mean_squared_log_error",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    return search


def evaluate_model(
    model,
    X_train,
    y_train,
    X_valid,
    y_valid
):
    """Evaluate a fitted model on training and validation data."""

    train_predictions = model.predict(X_train)
    valid_predictions = model.predict(X_valid)

    return {
        "train": evaluate_regression(
            y_train, train_predictions
        ),
        "validation": evaluate_regression(
            y_valid, valid_predictions
        )
    }


def main():

    # 1. Load and validate datasets
    train, valid, test = load_data()

    validate_data(train, valid, test)

    # 2. Separate features and targets
    X_train = train.drop(columns="SalePrice")
    y_train = train["SalePrice"]

    X_valid = valid.drop(columns="SalePrice")
    y_valid = valid["SalePrice"]

    # 3. Define initial models
    models = {

        "baseline": DummyRegressor(
            strategy="median"
        ),

        "random_forest": build_pipeline(
            RandomForestRegressor(
                n_estimators=50,
                max_samples=10_000,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    }

    results = {}

    # 4. Train and evaluate initial models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        start = perf_counter()

        model.fit(X_train, y_train)

        training_time = perf_counter() - start

        results[name] = evaluate_model(
            model,
            X_train,
            y_train,
            X_valid,
            y_valid
        )

        results[name]["training_time"] = round(
            training_time, 2
        )

    # 5. Hyperparameter tuning
    print("\nTuning Random Forest...")

    start = perf_counter()

    search = tune_random_forest(X_train, y_train)

    tuning_time = perf_counter() - start

    tuned_model = search.best_estimator_

    models["tuned_random_forest"] = tuned_model

    results["tuned_random_forest"] = evaluate_model(
        tuned_model,
        X_train,
        y_train,
        X_valid,
        y_valid
    )

    results["tuned_random_forest"]["training_time"] = round(
        tuning_time, 2
    )

    results["tuned_random_forest"]["cv_rmsle"] = float(
        -search.best_score_
    )

    results["tuned_random_forest"]["best_params"] = (
        search.best_params_
    )

    # 6. Compare model performance
    print("\nModel comparison:")
    pprint(results)

    # 7. Select the best Random Forest candidate
    best_model_name = min(
        ["random_forest", "tuned_random_forest"],
        key=lambda name: results[name]["validation"]["RMSLE"]
    )

    best_model = models[best_model_name]

    best_rmsle = results[best_model_name]["validation"]["RMSLE"]
    baseline_rmsle = results["baseline"]["validation"]["RMSLE"]

    print(f"\nSelected model: {best_model_name}")
    print(f"Validation RMSLE: {best_rmsle:.4f}")

    if best_rmsle >= baseline_rmsle:
        print("WARNING: Selected model did not outperform baseline.")

    # 8. Create output directories
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # 9. Save the complete fitted pipeline
    model_path = MODELS_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path, compress=3)

    # 10. Save evaluation results
    results["selected_model"] = best_model_name

    metrics_path = RESULTS_DIR / "training_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nModel saved: {model_path}")
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()