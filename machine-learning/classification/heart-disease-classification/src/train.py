from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from preprocessing import build_preprocessor, FEATURES, TARGET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "heart-disease.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "heart_disease_pipeline.joblib"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42

SCORING = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]


def load_and_split_data():

    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )


def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE
        )
    }


def build_pipeline(model):

    return Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", model)
    ])


def compare_models(X_train, y_train, cv):

    candidates = {
        "Baseline": DummyClassifier(
            strategy="most_frequent"
        ),
        **get_models()
    }

    results = {}

    for name, model in candidates.items():

        pipeline = build_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING
        )

        results[name] = {
            metric: scores[f"test_{metric}"].mean()
            for metric in SCORING
        }

    return pd.DataFrame(results).T.sort_values(
        "roc_auc",
        ascending=False
    )


def optimize_model(name, X_train, y_train, cv):

    param_grids = {
        "Logistic Regression": {
            "classifier__alpha": [0.01, 0.1, 1, 10, 100]
        },
        "KNN": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"]
        },
        "Random Forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4]
        }
    }

    pipeline = build_pipeline(get_models()[name])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grids[name],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    return search


def main():

    X_train, X_test, y_train, y_test = load_and_split_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = compare_models(X_train, y_train, cv)

    print("\nModel Comparison:")
    print(results.round(4))

    best_name = results.drop(index="Baseline").index[0]

    search = optimize_model(
        best_name,
        X_train,
        y_train,
        cv
    )

    print("\nSelected model:", best_name)
    print("Best parameters:", search.best_params_)
    print("Best CV ROC-AUC:", search.best_score_)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(search.best_estimator_, MODEL_PATH)

    results.to_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()