"""
Hyperparameter Tuning -- Optimize top models using RandomizedSearchCV.
"""
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV

from src.utils import print_header, print_subheader, timer, save_model

warnings.filterwarnings("ignore")


def _get_param_grids():
    """Return parameter grids for tunable models."""
    grids = {
        "Random Forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 15, 20, 25, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        },
        "Extra Trees": {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 15, 20, 25, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1, 0.15],
            "max_depth": [5, 8, 10, 12],
            "min_samples_split": [5, 10, 20],
            "subsample": [0.8, 0.9, 1.0],
        },
        "Decision Tree": {
            "max_depth": [10, 15, 20, 25, 30, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "max_features": ["sqrt", "log2", None],
        },
    }

    # XGBoost
    try:
        import xgboost
        grids["XGBoost"] = {
            "n_estimators": [100, 200, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1, 0.15],
            "max_depth": [5, 8, 10, 12],
            "min_child_weight": [1, 3, 5, 7],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0, 0.01, 0.1],
            "reg_lambda": [1, 1.5, 2],
        }
    except ImportError:
        pass

    # LightGBM
    try:
        import lightgbm
        grids["LightGBM"] = {
            "n_estimators": [100, 200, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1, 0.15],
            "max_depth": [5, 8, 10, 15, -1],
            "min_child_samples": [10, 20, 30, 50],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0, 0.01, 0.1],
            "reg_lambda": [0, 0.01, 0.1],
        }
    except ImportError:
        pass

    # CatBoost
    try:
        import catboost
        grids["CatBoost"] = {
            "iterations": [200, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1, 0.15],
            "depth": [5, 8, 10, 12],
            "l2_leaf_reg": [1, 3, 5, 7, 9],
            "border_count": [32, 64, 128],
        }
    except ImportError:
        pass

    return grids


@timer
def tune_top_models(results: dict, comparison: pd.DataFrame,
                    X_train, y_train, X_test, y_test,
                    top_n: int = 3, n_iter: int = 20, cv: int = 3,
                    verbose: bool = True):
    """
    Tune the top N models using RandomizedSearchCV.
    """
    if verbose:
        print_header("8. HYPERPARAMETER TUNING")

    param_grids = _get_param_grids()
    top_models = comparison.head(top_n)["Model"].values

    tuning_results = {}

    for name in top_models:
        if name not in param_grids:
            if verbose:
                print(f"\n     [!] {name}: No param grid defined, skipping")
            continue

        if name not in results:
            continue

        if verbose:
            print_subheader(f"Tuning: {name}")

        model = results[name]["model"]
        grid = param_grids[name]

        total_combinations = 1
        for v in grid.values():
            total_combinations *= len(v)
        actual_iter = min(n_iter, total_combinations)

        if verbose:
            print(f"     Parameter space: {total_combinations:,} combinations")
            print(f"     Sampling: {actual_iter} random combinations x {cv}-fold CV")

        search = RandomizedSearchCV(
            model,
            param_distributions=grid,
            n_iter=actual_iter,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            random_state=42,
            verbose=0,
        )

        search.fit(X_train, y_train)

        from sklearn.metrics import r2_score, mean_absolute_error
        y_pred = search.best_estimator_.predict(X_test)
        test_r2 = r2_score(y_test, y_pred)
        test_mae = mean_absolute_error(y_test, y_pred)

        tuning_results[name] = {
            "best_params": search.best_params_,
            "best_cv_score": search.best_score_,
            "test_r2": test_r2,
            "test_mae": test_mae,
            "best_model": search.best_estimator_,
        }

        if verbose:
            print(f"     Best CV R2:   {search.best_score_:.6f}")
            print(f"     Test R2:      {test_r2:.6f}")
            print(f"     Test MAE:     ${test_mae:,.2f}")
            print(f"     Best params:")
            for k, v in search.best_params_.items():
                print(f"       - {k}: {v}")

    # -- Summary ------------------------------------------------------------
    if verbose and tuning_results:
        print_subheader("Tuning Summary")
        summary = []
        for name, res in tuning_results.items():
            orig_r2 = comparison[comparison["Model"] == name]["R2 Score"].values[0]
            summary.append({
                "Model": name,
                "Original R2": f"{orig_r2:.6f}",
                "Tuned R2": f"{res['test_r2']:.6f}",
                "Improvement": f"{(res['test_r2'] - orig_r2)*100:.4f}%",
            })
        print(pd.DataFrame(summary).to_string(index=False))

    return tuning_results


if __name__ == "__main__":
    print("Hyperparameter tuning module loaded.")
