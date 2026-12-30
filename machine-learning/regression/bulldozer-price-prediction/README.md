# Bulldozer Sale Price Prediction

An end-to-end regression project built with Python and Scikit-learn, emphasizing reproducibility, modular software architecture, temporal validation, model evaluation, and automated testing.

## Project Overview

The objective is to predict the future auction sale price of used heavy equipment using historical sales data and equipment characteristics available before an auction.

This project demonstrates supervised machine learning for regression, with a particular focus on chronological data splits and leakage-resistant preprocessing.

## Dataset

The project uses the [Blue Book for Bulldozers dataset](https://www.kaggle.com/c/bluebook-for-bulldozers/data).

| Property | Value |
|---|---|
| Total observations | 425,155 |
| Target variable | SalePrice (USD) |
| Learning task | Regression |
| Training samples | 401,125 |
| Validation samples | 11,573 |
| Test samples | 12,457 |
| Primary evaluation metric | RMSLE |

The official training, validation, and test splits are preserved. Validation labels are joined to the validation features using the unique transaction identifier, `SalesID`.

The test set does not contain target prices, so it is used for final prediction generation rather than local metric calculation.

## Machine Learning Workflow

1. Exploratory data analysis
2. Data quality and temporal validation
3. Feature engineering
4. Feature-specific preprocessing
5. Baseline benchmarking
6. Temporal cross-validation and model selection
7. Hyperparameter optimization
8. Validation-set evaluation and error analysis
9. Model explainability
10. Model persistence and batch inference

## Architecture

```mermaid
flowchart TD
    A[Dataset] --> B[Data Quality and Temporal Validation]
    B --> C[Official Chronological Splits]
    C --> D[Training Data]
    C --> E[Validation Data]
    C --> F[Unlabeled Test Data]
    D --> G[Temporal Cross-Validation]
    G --> H[Feature Engineering and Preprocessing Pipeline]
    H --> I[Model Training and Hyperparameter Optimization]
    I --> J[Refit Candidate on Training Data]
    J --> K[Model Comparison and Evaluation]
    E --> K
    K --> L[Selected Trained Pipeline]
    L --> M[Model Persistence]
    M --> N[Batch Inference]
    F --> N
    N --> O[Submission Predictions]
```

Preprocessing is fitted within each training fold during cross-validation to prevent data leakage from learned transformations. Unique sale dates are used to construct expanding-window folds so that sales from the same day remain together.

## Technology Stack

- Python 3.12
- Scikit-learn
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
bulldozer-price-prediction/
├── data/
│   ├── Train.csv
│   ├── Valid.csv
│   ├── ValidSolution.csv
│   └── Test.csv
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
├── models/
│   └── best_model.joblib
├── results/
│   ├── training_metrics.json
│   ├── validation_predictions.csv
│   ├── errors_by_price_band.csv
│   ├── errors_by_product_group.csv
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   └── test_predictions.csv
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The trained model and evaluation artifacts are generated locally by their respective scripts. Raw competition data, large model files, and row-level predictions should be excluded from version control.

## Preprocessing Strategy

| Feature Type | Transformation |
|---|---|
| Numerical | Median imputation with missingness indicators |
| Categorical | Missing-category normalization and OrdinalEncoder with unknown-value handling |
| Sale date | Year, month, day, day of week, day of year, quarter |
| Manufacturing year | Invalid or missing year detection |
| Equipment age | Sale year minus manufacturing year |
| Transaction identifier | Excluded from predictor inputs |

All transformations are integrated into a Scikit-learn ColumnTransformer and Pipeline. The raw sale date is removed after calendar features are derived.

Manufacturing years before 1900 or after the sale year are treated as invalid under an initial domain assumption. The assumption should be checked against the data dictionary and domain knowledge if the model is deployed.

## Model Comparison

An initial median baseline and Random Forest were compared on the official validation set. Hyperparameters for the tuned Random Forest were selected using forward-only cross-validation within the training set.

| Model | Training RMSLE | Validation RMSLE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| Baseline | 0.6938 | 0.7441 | $19,697 | -0.1832 |
| Random Forest | 0.2603 | 0.2931 | $7,304 | 0.8194 |
| Tuned Random Forest | 0.1740 | **0.2485** | **$6,244** | **0.8661** |

The tuned Random Forest was selected based on the lowest validation RMSLE among the Random Forest candidates.

Its validation RMSLE was 66.6% lower than the baseline and 15.2% lower than the initial Random Forest.

## Hyperparameter Optimization

RandomizedSearchCV was used with three temporal folds, eight candidate configurations, negative RMSLE scoring, and final refitting on the training dataset.

| Parameter | Value |
|---|---|
| Selected model | Random Forest Regressor |
| Number of estimators | 40 |
| Minimum samples per leaf | 4 |
| Maximum sample fraction per tree | 0.5 |
| Maximum feature fraction per split | 0.5 |
| Maximum depth | Unrestricted |
| Optimized mean CV RMSLE | 0.3511 |
| Random state | 42 |

The initial Random Forest fit took 6.28 seconds. The randomized search and refit took 271.62 seconds. These measurements represent different workloads and are hardware-dependent.

## Final Validation Results

| Metric | Score |
|---|---:|
| RMSLE | 0.2485 |
| MAE | $6,243.56 |
| R² | 0.8661 |

The final metrics are measured on the official validation set, which is used for candidate selection. Independent labeled test-set performance has not been measured.

### Error Analysis

The evaluation script produces error summaries by actual price quartile and equipment product group. These include MAE, RMSLE, mean prediction bias, and sample counts.

Generated files:

- `results/errors_by_price_band.csv`
- `results/errors_by_product_group.csv`
- `results/validation_predictions.csv`

## Model Explainability

Permutation importance is used to investigate the contribution of each original input feature to the complete pipeline's validation RMSLE.

The analysis uses a reproducible validation sample of up to 2,000 observations and three permutations per feature. Results are generated at:

- `results/feature_importance.csv`
- `results/feature_importance.png`

Feature importance does not imply causation. Correlated features may share or mask predictive importance, and permutation results may vary with the sample.

## Installation

Requirements:

- Python 3.12
- uv
- Git

Clone the portfolio repository:

```bash
git clone https://github.com/joliverav/ai-engineering-portfolio.git

cd ai-engineering-portfolio/machine-learning/regression/bulldozer-price-prediction
```

Install the locked dependencies:

```bash
uv sync --locked
```

Download the required files from the [Kaggle competition dataset](https://www.kaggle.com/c/bluebook-for-bulldozers/data), subject to its applicable terms, and place the following CSVs in `data/`:

- `Train.csv`
- `Valid.csv`
- `ValidSolution.csv`
- `Test.csv`

The supplied data dictionary (`Data Dictionary.xlsx`) may also be placed there for reference.

## Execution

### Validate the data

```bash
uv run python -c "from src.data import load_data, validate_data; validate_data(*load_data())"
```

### Train the model

```bash
uv run python -m src.train
```

The training script generates `models/best_model.joblib` and `results/training_metrics.json`. Hyperparameter tuning may take several minutes or longer.

### Evaluate the model

```bash
uv run python -m src.evaluate
```

The evaluation script generates segment-level error reports and permutation feature importance.

### Run inference

```bash
uv run python -m src.predict
```

The test predictions are exported to `results/test_predictions.csv`.

Expected output structure:

```text
SalesID,SalePrice
```

The output includes one prediction for each of the 12,457 test observations, with the original transaction order preserved. The saved pipeline applies feature engineering and preprocessing automatically. Only load trusted Joblib artifacts.

### Run the exploratory notebook

```bash
uv run jupyter lab
```

Open `notebooks/exploration.ipynb`.

## Automated Testing

Execute the test suite:

```bash
uv run python -m pytest -v
```

| Test | Status |
|---|---|
| Data validation | Passed |
| Duplicate sale identifiers | Passed |
| Invalid feature schema | Passed |
| Temporal overlap | Passed |
| Shared transaction identifiers | Passed |
| Feature engineering | Passed |
| Temporal cross-validation | Passed |
| Unknown categories | Passed |
| Evaluation metrics | Passed |
| Model persistence | Passed |
| Prediction output | Passed |

**Total: 11 passed.**

The tests use synthetic fixtures and do not require the original Kaggle dataset or a previously persisted model.

## Engineering Practices

- Modular and reusable Python components
- Explicit feature engineering and feature-specific preprocessing
- Schema, transaction, and temporal validation
- Chronological model splitting and baseline benchmarking
- Leakage prevention through fold-fitted ML pipelines
- RMSLE-driven hyperparameter optimization
- Reproducible random seeds and locked dependencies
- Automated testing
- Complete pipeline serialization
- Structured evaluation and inference artifacts

## Limitations

- The validation set is used for model selection; independent labeled test-set performance is not available.
- The tuned model has a larger train–validation error gap than the initial Random Forest.
- The mean temporal cross-validation RMSLE is higher than the final validation RMSLE; fold-level performance and historical distribution changes require further analysis.
- Ordinal encoding introduces an arbitrary ordering for nominal categories.
- Transaction-independent splits do not guarantee that the same machine never appears in multiple periods.
- Feature availability and data semantics must be confirmed for a real pre-auction deployment.
- Historical sale prices may not represent current market conditions.
- Dataset and model versioning, production deployment, and monitoring have not been implemented.

## Future Improvements

- Compare CatBoost, LightGBM, or XGBoost
- Evaluate alternative categorical encoding and identifier-handling strategies
- Investigate feature and target drift across chronological periods
- Obtain a separately labeled later-period evaluation set
- Experiment tracking with MLflow
- Dataset and model versioning
- API deployment with FastAPI
- Docker containerization
- CI/CD automation
- Model monitoring

## Dataset Attribution and Usage

Original dataset: Blue Book for Bulldozers, Kaggle competition.

https://www.kaggle.com/c/bluebook-for-bulldozers/data

The project uses the course-provided version of the competition files. An exact checksum comparison against upstream files has not been performed.

Raw data are not intended to be redistributed with this project. Obtain and use them in accordance with the competition's applicable terms; no separate dataset license is asserted here.

## Acknowledgments

This project was inspired by the Zero to Mastery Machine Learning and Data Science course by Daniel Bourke.

Original learning materials:

https://github.com/mrdbourke/zero-to-mastery-ml

This implementation extends the learning exercise with modular software architecture, chronological data validation, feature engineering, temporal cross-validation, reproducible training, independent evaluation scripts, model persistence, batch inference, and automated testing.

## Author

Jorge Olivera

Cybersecurity Software Developer | AI & ML Engineering

GitHub: https://github.com/joliverav
