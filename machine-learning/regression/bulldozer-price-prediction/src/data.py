from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

def validate_data(train, valid, test):
    datasets = {
        "train": train,
        "valid": valid,
        "test": test
    }

    # 1. Validate dataset integrity
    for name, df in datasets.items():

        if df.empty:
            raise ValueError(f"{name} dataset is empty")

        if not {"SalesID", "saledate"}.issubset(df.columns):
            raise ValueError(f"Missing required columns in {name}")

        if df["SalesID"].isna().any():
            raise ValueError(f"Missing SalesID in {name}")

        if df["SalesID"].duplicated().any():
            raise ValueError(f"Duplicate SalesID in {name}")

        if df["saledate"].isna().any():
            raise ValueError(f"Missing sale dates in {name}")

    # 2. Validate target variable
    for name, df in [("train", train), ("valid", valid)]:

        if "SalePrice" not in df.columns:
            raise ValueError(f"Missing target column in {name}")

        if df["SalePrice"].isna().any():
            raise ValueError(f"Missing target values in {name}")

        if (df["SalePrice"] <= 0).any():
            raise ValueError(f"Invalid sale prices in {name}")

    # 3. Validate feature schema
    expected_features = set(train.columns) - {"SalePrice"}

    if set(valid.columns) - {"SalePrice"} != expected_features:
        raise ValueError("Validation schema mismatch")

    if set(test.columns) != expected_features:
        raise ValueError("Test schema mismatch")

    # 4. Validate temporal separation
    if train["saledate"].max() >= valid["saledate"].min():
        raise ValueError("Train and validation dates overlap")

    if valid["saledate"].max() >= test["saledate"].min():
        raise ValueError("Validation and test dates overlap")

    # 5. Validate transaction independence
    train_ids = set(train["SalesID"])
    valid_ids = set(valid["SalesID"])
    test_ids = set(test["SalesID"])

    if (
        train_ids & valid_ids
        or train_ids & test_ids
        or valid_ids & test_ids
    ):
        raise ValueError("SalesID overlap between datasets")

    print("Data validation passed")

def load_data():
    train = pd.read_csv(
        DATA_DIR / "Train.csv",
        parse_dates=["saledate"],
        low_memory=False
    )

    valid = pd.read_csv(
        DATA_DIR / "Valid.csv",
        parse_dates=["saledate"],
        low_memory=False
    )

    solution = pd.read_csv(
        DATA_DIR / "ValidSolution.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "Test.csv",
        parse_dates=["saledate"],
        low_memory=False
    )

    valid = valid.merge(
        solution[["SalesID", "SalePrice"]],
        on="SalesID",
        how="left",
        validate="one_to_one"
    )

    train = train.sort_values("saledate").reset_index(drop=True)
    valid = valid.sort_values("saledate").reset_index(drop=True)

    return train, valid, test