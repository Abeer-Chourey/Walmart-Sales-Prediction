"""
Feature Engineering -- Create meaningful features for better prediction.
"""
import numpy as np
import pandas as pd

from src.utils import print_header, print_subheader, timer


# Walmart holiday dates (approximate week assignments)
HOLIDAY_WEEKS = {
    "SuperBowl": [6, 7],       # Early February
    "LaborDay": [36, 37],      # Early September
    "Thanksgiving": [47, 48],  # Late November
    "Christmas": [51, 52, 53], # Late December
}


@timer
def engineer_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Create new features from existing data.
    """
    if verbose:
        print_header("4. FEATURE ENGINEERING")

    df = df.copy()
    initial_cols = df.shape[1]

    # -- 1. Holiday-Specific Indicators -------------------------------------
    if verbose:
        print_subheader("Holiday Indicators")

    for holiday, weeks in HOLIDAY_WEEKS.items():
        col_name = f"Is_{holiday}"
        df[col_name] = df["Week"].isin(weeks).astype(int)
        if verbose:
            count = df[col_name].sum()
            print(f"     {col_name}: {count:,} rows flagged (weeks {weeks})")

    # -- 2. Seasonal Features -----------------------------------------------
    if verbose:
        print_subheader("Seasonal Features")

    df["IsWinter"] = df["Month"].isin([12, 1, 2]).astype(int)
    df["IsSpring"] = df["Month"].isin([3, 4, 5]).astype(int)
    df["IsSummer"] = df["Month"].isin([6, 7, 8]).astype(int)
    df["IsFall"] = df["Month"].isin([9, 10, 11]).astype(int)

    if verbose:
        for season in ["IsWinter", "IsSpring", "IsSummer", "IsFall"]:
            print(f"     {season}: {df[season].sum():,} rows")

    # -- 3. Lag Features ----------------------------------------------------
    if verbose:
        print_subheader("Lag Features (per Store-Dept group)")

    df = df.sort_values(["Store", "Dept", "Year", "Week"]).reset_index(drop=True)

    for lag in [1, 2, 4]:
        col_name = f"Sales_Lag_{lag}"
        df[col_name] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(lag)
        if verbose:
            nan_count = df[col_name].isnull().sum()
            print(f"     {col_name}: created ({nan_count:,} NaN from start of groups)")

    # -- 4. Rolling Average Features ----------------------------------------
    if verbose:
        print_subheader("Rolling Averages")

    for window in [4, 8]:
        col_name = f"Sales_Rolling_{window}"
        df[col_name] = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
        if verbose:
            nan_count = df[col_name].isnull().sum()
            print(f"     {col_name}: {window}-week rolling mean ({nan_count:,} NaN)")

    # -- 5. Store-Level Aggregate Features ----------------------------------
    if verbose:
        print_subheader("Store-Level Aggregates")

    store_avg_sales = df.groupby("Store")["Weekly_Sales"].transform("mean")
    df["Store_Avg_Sales"] = store_avg_sales

    dept_avg_sales = df.groupby("Dept")["Weekly_Sales"].transform("mean")
    df["Dept_Avg_Sales"] = dept_avg_sales

    if verbose:
        print(f"     Store_Avg_Sales: per-store average Weekly_Sales")
        print(f"     Dept_Avg_Sales: per-dept average Weekly_Sales")

    # -- 6. Interaction Features --------------------------------------------
    if verbose:
        print_subheader("Interaction Features")

    df["Size_x_Type"] = df["Size"] * df["Type_Encoded"]
    df["Holiday_x_Dept"] = df["IsHoliday"] * df["Dept"]

    if verbose:
        print(f"     Size_x_Type: Store Size x Type encoding")
        print(f"     Holiday_x_Dept: IsHoliday x Department")

    # -- 7. Drop rows with NaN from lag features ----------------------------
    if verbose:
        print_subheader("Cleaning Up")

    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    rows_dropped = rows_before - len(df)

    if verbose:
        print(f"     Dropped {rows_dropped:,} rows with NaN (from lag features)")
        print(f"     Remaining: {len(df):,} rows")

    # -- 8. Feature Selection -- remove highly correlated -------------------
    if verbose:
        print_subheader("Feature Selection")

    feature_cols = [c for c in df.columns if c != "Weekly_Sales"]
    corr_matrix = df[feature_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = []
    for col in upper.columns:
        correlated = upper.index[upper[col] > 0.95].tolist()
        if correlated and col not in to_drop:
            to_drop.extend(correlated)

    to_drop = list(set(to_drop))
    if to_drop:
        df = df.drop(columns=to_drop, errors="ignore")
        if verbose:
            print(f"     Dropped highly correlated (>0.95): {to_drop}")
    else:
        if verbose:
            print(f"     No highly correlated feature pairs found (>0.95)")

    # -- Summary ------------------------------------------------------------
    new_cols = df.shape[1] - initial_cols
    if verbose:
        print(f"\n  [OK] Feature engineering complete.")
        print(f"     New features added: {max(0, new_cols + len(to_drop))}")
        print(f"     Features removed: {len(to_drop)}")
        print(f"     Final shape: {df.shape}")
        print(f"     Final columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    from src.data_loader import load_and_merge_data
    from src.preprocessing import preprocess_data
    df = load_and_merge_data(verbose=False)
    df = preprocess_data(df, verbose=False)
    df = engineer_features(df)
    print(f"\n  Final shape: {df.shape}")
