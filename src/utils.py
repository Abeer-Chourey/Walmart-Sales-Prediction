"""
Utility functions for the Walmart Sales Prediction System.
"""
import os
import time
import joblib
import functools
import numpy as np
import pandas as pd

# -- Paths ------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")


def ensure_dirs():
    """Create output directories if they don't exist."""
    for d in [OUTPUT_DIR, PLOTS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)


# -- Timer decorator --------------------------------------------------------
def timer(func):
    """Decorator that prints execution time of a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        mins, secs = divmod(elapsed, 60)
        if mins > 0:
            print(f"  [TIME] {func.__name__} completed in {int(mins)}m {secs:.1f}s")
        else:
            print(f"  [TIME] {func.__name__} completed in {secs:.1f}s")
        return result
    return wrapper


# -- Model persistence ------------------------------------------------------
def save_model(model, name: str):
    """Save a trained model to disk."""
    ensure_dirs()
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"  [SAVE] Model saved -> {path}")
    return path


def load_model(name: str):
    """Load a trained model from disk."""
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


# -- Display helpers --------------------------------------------------------
def print_header(title: str, width: int = 70):
    """Print a formatted section header."""
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")


def print_subheader(title: str):
    """Print a formatted sub-section header."""
    print(f"\n  -- {title} {'--'*(25-len(title)//2)}")


def print_df_info(df: pd.DataFrame, name: str = "DataFrame"):
    """Print summary information about a DataFrame."""
    print(f"\n  [INFO] {name}:")
    print(f"     Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"     Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"     Missing values:")
        for col in missing[missing > 0].index:
            pct = missing[col] / len(df) * 100
            print(f"       - {col}: {missing[col]:,} ({pct:.1f}%)")
    else:
        print(f"     Missing values: None")


def format_number(n):
    """Format a number for display."""
    if abs(n) >= 1e6:
        return f"{n/1e6:.2f}M"
    elif abs(n) >= 1e3:
        return f"{n/1e3:.1f}K"
    else:
        return f"{n:.2f}"
