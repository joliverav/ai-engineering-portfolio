import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestRegressor

from src.data import validate_data
from src.feature_engineering import engineer_features
from src.preprocessing import build_pipeline
from src.evaluate import evaluate_regression
from src.train import build_temporal_splits
from src.predict import predict_prices


@pytest.fixture
def datasets():

    train = pd.DataFrame({
        "SalesID": [1, 2, 3, 4, 5, 6],
        "saledate": pd.to_datetime([
            "2010-01-01",
            "2010-01-01",
            "2010-01-02",
            "2010-01-02",
            "2010-01-03",
            "2010-01-03"
        ]),
        "YearMade": [1990, 1000, 2000, np.nan, 2005, 1995],
        "MachineHoursCurrentMeter": [
            1000, np.nan, 2000, 500, 1500, 3000
        ],
        "ProductGroup": [
            "Dozer", "Dozer", "Loader",
            "Loader", "Dozer", "Loader"
        ],
        "state": ["CA", "FL", "CA", "TX", "FL", "TX"],
        "SalePrice": [20000, 30000, 25000, 40000, 35000, 22000]
    })

    valid = train.iloc[:2].copy().reset_index(drop=True)
    valid["SalesID"] = [7, 8]
    valid["saledate"] = pd.to_datetime([
        "2011-01-01", "2011-01-02"
    ])
    valid["state"] = ["NY", "NV"]

    test = valid.drop(columns="SalePrice").copy()
    test["SalesID"] = [9, 10]
    test["saledate"] = pd.to_datetime([
        "2012-01-01", "2012-01-02"
    ])

    return train, valid, test


@pytest.fixture
def fitted_pipeline(datasets):

    train, _, _ = datasets

    X_train = train.drop(columns="SalePrice")
    y_train = train["SalePrice"]

    pipeline = build_pipeline(
        RandomForestRegressor(
            n_estimators=5,
            random_state=42,
            n_jobs=1
        )
    )

    pipeline.fit(X_train, y_train)

    return pipeline


def test_data_validation(datasets):

    train, valid, test = datasets

    validate_data(train, valid, test)


def test_duplicate_sales_id(datasets):

    train, valid, test = datasets

    train.loc[1, "SalesID"] = train.loc[0, "SalesID"]

    with pytest.raises(ValueError, match="Duplicate SalesID"):
        validate_data(train, valid, test)


def test_invalid_schema(datasets):

    train, valid, test = datasets

    test = test.drop(columns="ProductGroup")

    with pytest.raises(ValueError, match="Test schema mismatch"):
        validate_data(train, valid, test)


def test_temporal_overlap(datasets):

    train, valid, test = datasets

    valid.loc[0, "saledate"] = train["saledate"].max()

    with pytest.raises(ValueError, match="dates overlap"):
        validate_data(train, valid, test)


def test_shared_transaction(datasets):

    train, valid, test = datasets

    test.loc[0, "SalesID"] = valid.loc[0, "SalesID"]

    with pytest.raises(ValueError, match="SalesID overlap"):
        validate_data(train, valid, test)


def test_feature_engineering(datasets):

    train, _, _ = datasets

    X = train.drop(columns="SalePrice")

    original = X.copy(deep=True)

    transformed = engineer_features(X)

    assert "MachineAge" in transformed.columns
    assert "saleYear" in transformed.columns
    assert "saleQuarter" in transformed.columns

    assert "SalesID" not in transformed.columns
    assert "saledate" not in transformed.columns

    assert transformed.loc[0, "MachineAge"] == 20

    # Invalid manufacturing year
    assert transformed.loc[1, "YearMadeIsInvalid"] == 1
    assert pd.isna(transformed.loc[1, "MachineAge"])

    # Ensure original data was not modified
    pd.testing.assert_frame_equal(X, original)


def test_temporal_cross_validation(datasets):

    train, _, _ = datasets

    X = train.drop(columns="SalePrice")

    splits = build_temporal_splits(X, n_splits=2)

    assert len(splits) == 2

    for train_idx, valid_idx in splits:

        train_dates = X.iloc[train_idx]["saledate"]
        valid_dates = X.iloc[valid_idx]["saledate"]

        assert train_dates.max() < valid_dates.min()


def test_unknown_categories(fitted_pipeline, datasets):

    _, valid, _ = datasets

    X_valid = valid.drop(columns="SalePrice")

    predictions = fitted_pipeline.predict(X_valid)

    assert len(predictions) == len(X_valid)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_evaluation_metrics():

    y_true = [10000, 20000, 30000]
    y_pred = [10000, 20000, 30000]

    metrics = evaluate_regression(y_true, y_pred)

    assert metrics["MAE"] == pytest.approx(0)
    assert metrics["RMSLE"] == pytest.approx(0)
    assert metrics["R2"] == pytest.approx(1)


def test_model_persistence(
    fitted_pipeline,
    datasets,
    tmp_path
):

    _, _, test = datasets

    model_path = tmp_path / "model.joblib"

    joblib.dump(fitted_pipeline, model_path)

    restored_model = joblib.load(model_path)

    np.testing.assert_allclose(
        fitted_pipeline.predict(test),
        restored_model.predict(test)
    )


def test_prediction_output(fitted_pipeline, datasets):

    _, _, test = datasets

    predictions = predict_prices(
        fitted_pipeline, test
    )

    assert list(predictions.columns) == [
        "SalesID", "SalePrice"
    ]

    assert len(predictions) == len(test)

    np.testing.assert_array_equal(
        predictions["SalesID"],
        test["SalesID"]
    )

    assert np.isfinite(predictions["SalePrice"]).all()
    assert (predictions["SalePrice"] >= 0).all()