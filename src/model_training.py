"""
Model Training -- Train multiple ML models for sales prediction.
"""
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from src.utils import print_header, print_subheader, timer, save_model

warnings.filterwarnings("ignore", category=UserWarning)


def _get_model_configs():
    """Return a list of (name, model_instance, needs_scaling) tuples."""
    return [
        # -- Basic Models --
        ("Linear Regression", LinearRegression(), False),
        ("Ridge Regression", Ridge(alpha=1.0), False),
        ("Lasso Regression", Lasso(alpha=1.0, max_iter=5000), False),

        # -- Tree-Based Models --
        ("Decision Tree", DecisionTreeRegressor(
            max_depth=20, min_samples_split=10, random_state=42
        ), False),
        ("Random Forest", RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_split=10,
            n_jobs=-1, random_state=42
        ), False),
        ("Extra Trees", ExtraTreesRegressor(
            n_estimators=100, max_depth=20, min_samples_split=10,
            n_jobs=-1, random_state=42
        ), False),

        # -- Boosting Models --
        ("Gradient Boosting", GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=8,
            min_samples_split=10, random_state=42
        ), False),

        # -- Advanced Models --
        ("KNN Regressor", KNeighborsRegressor(
            n_neighbors=5, n_jobs=-1
        ), True),  # needs scaling
    ]


def _get_boosting_models():
    """Return boosting model configs (may not be installed)."""
    models = []
    try:
        from xgboost import XGBRegressor
        models.append(("XGBoost", XGBRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=8,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=0
        ), False))
    except ImportError:
        print("     [!] XGBoost not installed, skipping...")

    try:
        from lightgbm import LGBMRegressor
        models.append(("LightGBM", LGBMRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=8,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=-1
        ), False))
    except ImportError:
        print("     [!] LightGBM not installed, skipping...")

    try:
        from catboost import CatBoostRegressor
        models.append(("CatBoost", CatBoostRegressor(
            iterations=200, learning_rate=0.1, depth=8,
            random_state=42, verbose=0
        ), False))
    except ImportError:
        print("     [!] CatBoost not installed, skipping...")

    return models


@timer
def train_all_models(X_train, X_test, y_train, y_test,
                     X_train_scaled=None, X_test_scaled=None,
                     svr_sample_size=10000,
                     verbose=True):
    """
    Train all configured models and return results.
    """
    if verbose:
        print_header("5. MODEL TRAINING")

    # Collect all model configs
    all_configs = _get_model_configs() + _get_boosting_models()

    results = {}
    total = len(all_configs) + 1  # +1 for SVR
    idx = 0

    for name, model, needs_scaling in all_configs:
        idx += 1
        if verbose:
            print_subheader(f"[{idx}/{total}] {name}")

        # Pick correct training data
        if needs_scaling and X_train_scaled is not None:
            X_tr = X_train_scaled
            X_te = X_test_scaled
        else:
            X_tr = X_train
            X_te = X_test

        start = time.time()
        model.fit(X_tr, y_train)
        train_time = time.time() - start

        results[name] = {
            "model": model,
            "train_time": train_time,
            "X_test_used": X_te,
            "needs_scaling": needs_scaling,
        }

        if verbose:
            print(f"     [OK] Trained in {train_time:.1f}s")

    # -- SVR (on subsample) -------------------------------------------------
    idx += 1
    if verbose:
        print_subheader(f"[{idx}/{total}] SVR (subsample={svr_sample_size:,})")

    if X_train_scaled is not None:
        X_svr_full = X_train_scaled
        X_svr_test = X_test_scaled
    else:
        X_svr_full = X_train
        X_svr_test = X_test

    # Subsample for SVR
    if len(X_svr_full) > svr_sample_size:
        np.random.seed(42)
        idx_sample = np.random.choice(len(X_svr_full), svr_sample_size, replace=False)
        X_svr = X_svr_full.iloc[idx_sample]
        y_svr = y_train.iloc[idx_sample]
    else:
        X_svr = X_svr_full
        y_svr = y_train

    svr_model = SVR(kernel="rbf", C=100, epsilon=0.1)
    start = time.time()
    svr_model.fit(X_svr, y_svr)
    train_time = time.time() - start

    results["SVR (subsample)"] = {
        "model": svr_model,
        "train_time": train_time,
        "X_test_used": X_svr_test,
        "needs_scaling": True,
    }

    if verbose:
        print(f"     [OK] Trained on {len(X_svr):,} samples in {train_time:.1f}s")
        print(f"\n  [OK] All {len(results)} models trained successfully!")

    return results


if __name__ == "__main__":
    print("Model training module loaded. Use train_all_models() to train models.")
