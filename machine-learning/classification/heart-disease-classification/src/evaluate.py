import json

import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from train import (
    load_and_split_data,
    MODEL_PATH,
    RESULTS_DIR
)


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return metrics


def save_visualizations(model, X_test, y_test):

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        cmap="Blues"
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png")
    plt.close()

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png")
    plt.close()


def main():

    _, X_test, _, y_test = load_and_split_data()

    model = joblib.load(MODEL_PATH)

    metrics = evaluate_model(model, X_test, y_test)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    save_visualizations(model, X_test, y_test)

    print("\nTest Metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nEvaluation results saved:", RESULTS_DIR)


if __name__ == "__main__":
    main()