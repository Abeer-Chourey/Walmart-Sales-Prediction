"""
Data Loader -- Load and merge Walmart datasets.
"""
import os
import pandas as pd
from src.utils import DATASET_DIR, print_header, print_subheader, print_df_info, timer


@timer
def load_and_merge_data(verbose: bool = True) -> pd.DataFrame:
    """
    Load train.csv, features.csv, stores.csv and merge them into
    a single DataFrame.

    Returns
    -------
    pd.DataFrame
        Merged dataset with all features and the Weekly_Sales target.
    """
    if verbose:
        print_header("1. DATA LOADING & MERGING")

    # -- Load individual files ----------------------------------------------
    train = pd.read_csv(os.path.join(DATASET_DIR, "train.csv"))
    features = pd.read_csv(os.path.join(DATASET_DIR, "features.csv"))
    stores = pd.read_csv(os.path.join(DATASET_DIR, "stores.csv"))

    if verbose:
        print_subheader("Raw Files")
        print_df_info(train, "train.csv")
        print_df_info(features, "features.csv")
        print_df_info(stores, "stores.csv")

    # -- Merge --------------------------------------------------------------
    # train + features on (Store, Date, IsHoliday)
    df = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
    # + stores on Store
    df = df.merge(stores, on="Store", how="left")

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort by Store, Dept, Date for time-series operations
    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)

    if verbose:
        print_subheader("Merged Dataset")
        print_df_info(df, "merged")

        print_subheader("Column Types")
        for col in df.columns:
            dtype = df[col].dtype
            nunique = df[col].nunique()
            print(f"     {col:<20} {str(dtype):<15} {nunique:>8} unique")

        print_subheader("Target Variable (Weekly_Sales)")
        stats = df["Weekly_Sales"].describe()
        print(f"     Mean:   ${stats['mean']:>12,.2f}")
        print(f"     Median: ${stats['50%']:>12,.2f}")
        print(f"     Std:    ${stats['std']:>12,.2f}")
        print(f"     Min:    ${stats['min']:>12,.2f}")
        print(f"     Max:    ${stats['max']:>12,.2f}")

        neg_sales = (df["Weekly_Sales"] < 0).sum()
        if neg_sales > 0:
            print(f"     [!] Negative sales entries: {neg_sales:,}")

    return df


def load_test_data() -> pd.DataFrame:
    """Load test.csv merged with features and stores for final prediction."""
    test = pd.read_csv(os.path.join(DATASET_DIR, "test.csv"))
    features = pd.read_csv(os.path.join(DATASET_DIR, "features.csv"))
    stores = pd.read_csv(os.path.join(DATASET_DIR, "stores.csv"))

    df = test.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
    df = df.merge(stores, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = load_and_merge_data()
    print(f"\n  [OK] Final shape: {df.shape}")
    print(df.head())
