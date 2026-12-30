import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create predictive features from raw equipment data."""

    df = df.copy()

    # 1. Extract temporal features
    sale_date = pd.to_datetime(
        df["saledate"],
        errors="raise"
    )

    df["saleYear"] = sale_date.dt.year
    df["saleMonth"] = sale_date.dt.month
    df["saleDay"] = sale_date.dt.day
    df["saleDayOfWeek"] = sale_date.dt.day_of_week
    df["saleDayOfYear"] = sale_date.dt.day_of_year
    df["saleQuarter"] = sale_date.dt.quarter

    # 2. Identify invalid manufacturing years
    year_made = pd.to_numeric(
        df["YearMade"],
        errors="coerce"
    )

    valid_year = (
        year_made.ge(1900)
        & year_made.le(df["saleYear"])
    )

    df["YearMadeIsInvalid"] = (~valid_year).astype(int)

    df["YearMade"] = year_made.where(valid_year)

    # 3. Calculate equipment age
    df["MachineAge"] = df["saleYear"] - df["YearMade"]

    # 4. Remove raw dates and transaction identifiers
    df = df.drop(columns=["saledate", "SalesID"])

    return df