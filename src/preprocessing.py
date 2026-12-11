"""
Data Preprocessing -- Clean, encode, and prepare data for modeling.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from src.utils import print_header, print_subheader, timer


@timer
def preprocess_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Clean and preprocess the merged DataFrame.

    Steps:
    1. Handle missing values
    2. Convert date features
    3. Encode categorical variables
    4. Convert boolean columns
    """
    if verbose:
        print_header("3. DATA PREPROCESSING")

    df = df.copy()

    # -- 1. Handle Missing Values -------------------------------------------
    if verbose:
        print_subheader("Handling Missing Values")

    # MarkDown columns: fill with 0 (only available from Nov 2011)
    markdown_cols = [c for c in df.columns if "MarkDown" in c]
    for col in markdown_cols:
        missing_count = df[col].isnull().sum()
        df[col] = df[col].fillna(0)
        if verbose:
            print(f"     {col}: filled {missing_count:,} NaN -> 0")

    # CPI, Unemployment: forward/backward fill by store
    for col in ["CPI", "Unemployment"]:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            df[col] = df.groupby("Store")[col].transform(
                lambda x: x.fillna(method="ffill").fillna(method="bfill")
            )
            remaining = df[col].isnull().sum()
            if remaining > 0:
                df[col] = df[col].fillna(df[col].median())
            if verbose:
                print(f"     {col}: filled {missing_count:,} NaN via forward/backward fill")

    # Temperature, Fuel_Price: fill similarly
    for col in ["Temperature", "Fuel_Price"]:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            df[col] = df.groupby("Store")[col].transform(
                lambda x: x.fillna(method="ffill").fillna(method="bfill")
            )
            df[col] = df[col].fillna(df[col].median())
            if verbose:
                print(f"     {col}: filled {missing_count:,} NaN")

    # -- 2. Date Feature Extraction -----------------------------------------
    if verbose:
        print_subheader("Date Feature Extraction")

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfYear"] = df["Date"].dt.dayofyear

    if verbose:
        print(f"     Extracted: Year, Month, Week, DayOfYear")
        print(f"     Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
        print(f"     Years: {sorted(df['Year'].unique())}")

    # -- 3. Encode Categorical Variables ------------------------------------
    if verbose:
        print_subheader("Encoding Categorical Variables")

    type_mapping = {"A": 0, "B": 1, "C": 2}
    df["Type_Encoded"] = df["Type"].map(type_mapping)
    if verbose:
        print(f"     Type -> Type_Encoded: {type_mapping}")

    # -- 4. Boolean Conversion ----------------------------------------------
    if verbose:
        print_subheader("Boolean Conversion")

    if df["IsHoliday"].dtype == bool or df["IsHoliday"].dtype == object:
        df["IsHoliday"] = df["IsHoliday"].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})
        df["IsHoliday"] = df["IsHoliday"].astype(int)
    if verbose:
        print(f"     IsHoliday -> int (0/1)")

    # -- 5. Drop unnecessary columns ----------------------------------------
    drop_cols = ["Date", "Type"]
    df = df.drop(columns=drop_cols, errors="ignore")
    if verbose:
        print(f"     Dropped: {drop_cols}")

    if verbose:
        print(f"\n  [OK] Preprocessing complete. Shape: {df.shape}")
        print(f"     Remaining NaN: {df.isnull().sum().sum()}")

    return df


def split_data(df: pd.DataFrame, target: str = "Weekly_Sales",
               test_size: float = 0.2, random_state: int = 42,
               verbose: bool = True):
    """Split data into train and test sets."""
    if verbose:
        print_subheader("Train-Test Split")

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if verbose:
        print(f"     Training set: {X_train.shape[0]:,} samples")
        print(f"     Test set:     {X_test.shape[0]:,} samples")
        print(f"     Features:     {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   verbose: bool = True):
    """Apply StandardScaler to features (needed for SVR, KNN)."""
    if verbose:
        print_subheader("Feature Scaling (StandardScaler)")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    if verbose:
        print(f"     Scaled {X_train.shape[1]} features")

    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    from src.data_loader import load_and_merge_data
    df = load_and_merge_data(verbose=False)
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"\n  [OK] X_train shape: {X_train.shape}")
