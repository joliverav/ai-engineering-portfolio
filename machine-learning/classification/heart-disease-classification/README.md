# Heart Disease Classification

An end-to-end binary classification project built with Python
and Scikit-learn, emphasizing reproducibility, modular software
architecture, model evaluation, and automated testing.

## Project Overview

The objective is to classify heart disease status using
structured historical data and supervised machine learning.

This project is educational and is not intended for clinical
diagnosis.

## Dataset

The project uses a formatted version of the Cleveland Heart
Disease dataset from the UCI Machine Learning Repository.

| Property | Value |
|---|---|
| Original observations | 303 |
| Observations after duplicate removal | 302 |
| Input features | 13 |
| Target variable | Binary classification |
| Training samples | 241 |
| Test samples | 61 |

## Machine Learning Workflow

1. Exploratory data analysis
2. Data quality assessment
3. Feature preprocessing
4. Stratified train/test split
5. Baseline benchmarking
6. Cross-validation and model selection
7. Hyperparameter optimization
8. Held-out test-set evaluation
9. Model explainability
10. Model persistence and inference

## Architecture

```mermaid
flowchart TD
    A[Dataset] --> B[Data Cleaning]
    B --> C[Stratified Train/Test Split]
    C --> D[Training Data]
    C --> E[Test Data]
    D --> F[Preprocessing Pipeline]
    F --> G[Model Comparison and Cross-Validation]
    G --> H[Hyperparameter Optimization]
    H --> I[Trained Pipeline]
    I --> J[Final Evaluation]
    E --> J
    I --> K[Model Persistence]
    K --> L[Inference]
```

Preprocessing is fitted within each training fold during
cross-validation to prevent data leakage from transformations.

## Technology Stack

- Python 3.12
- Scikit-learn 1.10
- Pandas
- NumPy
- Matplotlib
- Seaborn
- JupyterLab
- Joblib
- Pytest
- uv

## Project Structure

```text
heart-disease-classification/
├── data/
│   └── heart-disease.csv
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
├── models/
│   └── heart_disease_pipeline.joblib
├── results/
│   ├── model_comparison.csv
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The trained model is generated locally by the training script
and is excluded from version control.

## Preprocessing Strategy

| Feature Type | Transformation |
|---|---|
| Numerical | StandardScaler |
| Binary | Passthrough |
| Categorical | OneHotEncoder |

All transformations are integrated into a Scikit-learn
ColumnTransformer and Pipeline.

## Model Comparison

Models were compared using five-fold stratified cross-validation.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.5435 | 0.5435 | 1.0000 | 0.7043 | 0.5000 |
| Logistic Regression | 0.8590 | 0.8626 | 0.8852 | 0.8721 | 0.9088 |
| KNN | 0.8634 | 0.8492 | 0.9162 | 0.8802 | 0.8908 |
| Random Forest | 0.8299 | 0.8387 | 0.8547 | 0.8452 | 0.8900 |

Logistic Regression was selected based on the highest mean
cross-validation ROC-AUC among the candidate models.

## Hyperparameter Optimization

GridSearchCV was used to optimize the selected model.

| Parameter | Value |
|---|---|
| Selected model | Logistic Regression |
| Optimized alpha | 10 |
| Optimized CV ROC-AUC | 0.9108 |
| Random state | 42 |

## Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 85.25% |
| Precision | 83.33% |
| Recall | 90.91% |
| F1-score | 86.96% |
| ROC-AUC | 0.8939 |

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve

![ROC Curve](results/roc_curve.png)

## Model Explainability

Permutation importance was used to investigate feature
contributions to model performance.

The most influential features in this experiment were:

- ca
- thal
- thalach
- cp
- oldpeak

Feature importance does not imply causation and may be
unstable on small datasets.

## Installation

Requirements:

- Python 3.12
- uv
- Git

Clone the portfolio repository:

```bash
git clone https://github.com/joliverav/ai-engineering-portfolio.git

cd ai-engineering-portfolio/machine-learning/classification/heart-disease-classification
```

Install the dependencies:

```bash
uv sync
```

## Execution

### Train the model

```bash
uv run python src/train.py
```

### Evaluate the model

```bash
uv run python src/evaluate.py
```

### Run inference

```bash
uv run python src/predict.py
```

Example inference output:

```json
{
  "prediction": 0,
  "probabilities": {
    "0": 0.9205,
    "1": 0.0795
  }
}
```

### Run the exploratory notebook

```bash
uv run python -m jupyterlab
```

Open `notebooks/exploration.ipynb`.

## Automated Testing

Execute the test suite:

```bash
uv run python -m pytest -v -o pythonpath=src
```

| Test | Status |
|---|---|
| Preprocessing | Passed |
| Prediction structure | Passed |
| Probability sum | Passed |
| Missing feature validation | Passed |
| Unexpected feature validation | Passed |

Total: 5 passed.

The automated tests use synthetic fixtures and do not depend
on the original dataset or a persisted model.

## Engineering Practices

- Modular and reusable Python components
- Feature-specific preprocessing
- Model selection and baseline benchmarking
- Leakage prevention through ML pipelines
- Reproducible train/test splitting
- Dependency management and locking
- Automated testing
- Input feature validation
- Model serialization
- Structured evaluation artifacts

## Limitations

- The dataset contains a limited number of observations.
- External validation has not been performed.
- Potentially unexpected categorical values require verification.
- Fairness and subgroup performance have not been evaluated.
- Initial exploratory analysis preceded the train/test split.
- Dataset versioning and split tracking are not implemented.
- Predicted probabilities have not been independently
  assessed for calibration.
- The model is not clinically validated.

## Future Improvements

- Additional input validation
- Experiment tracking with MLflow
- Dataset and model versioning
- Probability calibration
- API deployment with FastAPI
- Docker containerization
- CI/CD automation
- Model monitoring

## Dataset Attribution and License

Original dataset:

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R.
(1989). Heart Disease [Dataset].
UCI Machine Learning Repository.

https://doi.org/10.24432/C52P4X

The original UCI dataset is licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

Formatted Kaggle dataset:

https://www.kaggle.com/datasets/sumaiyatasmeem/heart-disease-classification-dataset

Course CSV source:

https://github.com/mrdbourke/zero-to-mastery-ml/blob/master/data/heart-disease.csv

The project uses the course-provided formatted dataset.
An exact checksum comparison against the upstream CSV
has not been performed.

The data is used for educational machine learning research
and is not intended for clinical diagnosis.

## Acknowledgments

This project was inspired by the Zero to Mastery Machine
Learning and Data Science course by Daniel Bourke.

Original learning materials:

https://github.com/mrdbourke/zero-to-mastery-ml

This implementation extends the learning exercise with
modular software architecture, feature-specific preprocessing,
reproducible training, independent evaluation scripts,
model persistence, inference, and automated testing.

## Author

Jorge Olivera

Cybersecurity Software Developer | AI & ML Engineering

GitHub: https://github.com/joliverav