"""
Model Evaluation -- Metrics, comparison, and visualizations.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score

from src.utils import PLOTS_DIR, ensure_dirs, print_header, print_subheader, timer

# Style
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#1a1a2e",
    "text.color": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#b0b0b0",
    "ytick.color": "#b0b0b0",
    "axes.edgecolor": "#333355",
    "grid.color": "#2a2a4a",
    "savefig.facecolor": "#0e1117",
})

PALETTE = ["#00d2ff", "#7b2ff7", "#ff6b6b", "#feca57", "#48dbfb",
           "#ff9ff3", "#54a0ff", "#5f27cd", "#01a3a4", "#f368e0",
           "#10ac84", "#ee5a24"]


def _save_plot(name: str):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"     [PLOT] Saved -> {name}.png")


@timer
def evaluate_all_models(results: dict, y_test: pd.Series,
                        X_train=None, y_train=None,
                        verbose: bool = True) -> pd.DataFrame:
    """
    Evaluate all trained models and produce a comparison table.
    """
    ensure_dirs()
    if verbose:
        print_header("6. MODEL EVALUATION & COMPARISON")

    metrics_list = []

    for name, res in results.items():
        model = res["model"]
        X_te = res["X_test_used"]
        train_time = res["train_time"]

        y_pred = model.predict(X_te)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Train R2 for bias-variance analysis
        train_r2 = None
        if X_train is not None and y_train is not None:
            if not res.get("needs_scaling", False):
                try:
                    y_train_pred = model.predict(X_train)
                    train_r2 = r2_score(y_train, y_train_pred)
                except Exception:
                    train_r2 = None

        metrics_list.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2,
            "Train R2": train_r2,
            "Train Time (s)": train_time,
        })

    # Create comparison DataFrame
    comparison = pd.DataFrame(metrics_list)
    comparison = comparison.sort_values("R2 Score", ascending=False).reset_index(drop=True)

    if verbose:
        print_subheader("Model Comparison Table")
        display_df = comparison.copy()
        display_df["MAE"] = display_df["MAE"].apply(lambda x: f"${x:,.2f}")
        display_df["RMSE"] = display_df["RMSE"].apply(lambda x: f"${x:,.2f}")
        display_df["MSE"] = display_df["MSE"].apply(lambda x: f"{x:,.0f}")
        display_df["R2 Score"] = display_df["R2 Score"].apply(lambda x: f"{x:.6f}")
        display_df["Train R2"] = display_df["Train R2"].apply(
            lambda x: f"{x:.6f}" if x is not None else "N/A"
        )
        display_df["Train Time (s)"] = display_df["Train Time (s)"].apply(lambda x: f"{x:.1f}")
        print(display_df.to_string(index=False))

    # === Generate Comparison Plots =========================================
    if verbose:
        print_subheader("Generating Comparison Plots")

    # -- 1. R2 Score Comparison ---------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    models = comparison["Model"].values
    r2_scores = comparison["R2 Score"].values
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(models))]

    bars = ax.barh(models[::-1], r2_scores[::-1], color=colors[::-1], edgecolor="none", height=0.6)
    ax.set_xlabel("R2 Score", fontsize=12)
    ax.set_title("Model Comparison -- R2 Score (higher is better)", fontweight="bold", fontsize=14)
    ax.set_xlim(min(0, r2_scores.min() - 0.05), 1.02)

    for bar, val in zip(bars, r2_scores[::-1]):
        ax.text(max(bar.get_width() + 0.005, 0.01), bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9, color="#e0e0e0", fontweight="bold")

    plt.tight_layout()
    _save_plot("13_r2_comparison")

    # -- 2. RMSE Comparison -------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    rmse_vals = comparison["RMSE"].values

    bars = ax.barh(models[::-1], rmse_vals[::-1], color=colors[::-1], edgecolor="none", height=0.6)
    ax.set_xlabel("RMSE ($)", fontsize=12)
    ax.set_title("Model Comparison -- RMSE (lower is better)", fontweight="bold", fontsize=14)

    for bar, val in zip(bars, rmse_vals[::-1]):
        ax.text(bar.get_width() + rmse_vals.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"${val:,.0f}", va="center", fontsize=9, color="#e0e0e0", fontweight="bold")

    plt.tight_layout()
    _save_plot("14_rmse_comparison")

    # -- 3. Training Time Comparison ----------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    times = comparison["Train Time (s)"].values

    bars = ax.barh(models[::-1], times[::-1], color=colors[::-1], edgecolor="none", height=0.6)
    ax.set_xlabel("Training Time (seconds)", fontsize=12)
    ax.set_title("Model Comparison -- Training Time", fontweight="bold", fontsize=14)

    for bar, val in zip(bars, times[::-1]):
        ax.text(bar.get_width() + times.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}s", va="center", fontsize=9, color="#e0e0e0")

    plt.tight_layout()
    _save_plot("15_training_time")

    # -- 4. Actual vs Predicted (Top 3 models) ------------------------------
    top3 = comparison.head(3)["Model"].values
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, name, color in zip(axes, top3, PALETTE[:3]):
        model = results[name]["model"]
        X_te = results[name]["X_test_used"]
        y_pred = model.predict(X_te)

        n = min(3000, len(y_test))
        idx = np.random.RandomState(42).choice(len(y_test), n, replace=False)

        ax.scatter(y_test.values[idx], y_pred[idx], alpha=0.15, s=5, color=color)
        lims = [min(y_test.values[idx].min(), y_pred[idx].min()),
                max(y_test.values[idx].max(), y_pred[idx].max())]
        ax.plot(lims, lims, "--", color="#ff6b6b", lw=1.5, alpha=0.8, label="Perfect prediction")
        ax.set_title(name, fontweight="bold", fontsize=11)
        ax.set_xlabel("Actual Sales ($)")
        ax.set_ylabel("Predicted Sales ($)")
        ax.legend(fontsize=8)

    plt.suptitle("Actual vs Predicted -- Top 3 Models", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    _save_plot("16_actual_vs_predicted")

    # -- 5. Residual Plots (Top 3) ------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, name, color in zip(axes, top3, PALETTE[:3]):
        model = results[name]["model"]
        X_te = results[name]["X_test_used"]
        y_pred = model.predict(X_te)
        residuals = y_test.values - y_pred

        n = min(3000, len(residuals))
        idx = np.random.RandomState(42).choice(len(residuals), n, replace=False)

        ax.scatter(y_pred[idx], residuals[idx], alpha=0.15, s=5, color=color)
        ax.axhline(y=0, color="#ff6b6b", ls="--", lw=1.5)
        ax.set_title(name, fontweight="bold", fontsize=11)
        ax.set_xlabel("Predicted Sales ($)")
        ax.set_ylabel("Residual ($)")

    plt.suptitle("Residual Plots -- Top 3 Models", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    _save_plot("17_residual_plots")

    # -- 6. Bias vs Variance (Train R2 vs Test R2) --------------------------
    valid_bv = comparison.dropna(subset=["Train R2"])
    if len(valid_bv) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = range(len(valid_bv))
        width = 0.35
        ax.bar([i - width/2 for i in x], valid_bv["Train R2"].values,
               width, label="Train R2", color="#00d2ff", edgecolor="none")
        ax.bar([i + width/2 for i in x], valid_bv["R2 Score"].values,
               width, label="Test R2", color="#ff6b6b", edgecolor="none")
        ax.set_xticks(list(x))
        ax.set_xticklabels(valid_bv["Model"].values, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("R2 Score")
        ax.set_title("Bias vs Variance -- Train R2 vs Test R2", fontweight="bold", fontsize=14)
        ax.legend()
        ax.set_ylim(min(0, valid_bv["R2 Score"].min() - 0.1), 1.05)
        plt.tight_layout()
        _save_plot("18_bias_variance")

    if verbose:
        print(f"\n  [OK] All evaluation plots saved")

    return comparison


@timer
def cross_validate_top_models(results: dict, X_train, y_train,
                              comparison: pd.DataFrame,
                              top_n: int = 5, cv: int = 5,
                              verbose: bool = True) -> pd.DataFrame:
    """Perform cross-validation on the top N models."""
    if verbose:
        print_subheader("Cross-Validation (Top Models)")

    top_models = comparison.head(top_n)["Model"].values
    cv_results = []

    for name in top_models:
        model = results[name]["model"]
        needs_scaling = results[name].get("needs_scaling", False)

        if needs_scaling:
            if verbose:
                print(f"     {name}: skipped (requires scaled data)")
            continue

        if verbose:
            print(f"     {name}: {cv}-fold CV...", end=" ", flush=True)

        try:
            scores = cross_val_score(model, X_train, y_train, cv=cv,
                                     scoring="r2", n_jobs=-1)
            cv_results.append({
                "Model": name,
                "CV Mean R2": scores.mean(),
                "CV Std R2": scores.std(),
                "CV Min R2": scores.min(),
                "CV Max R2": scores.max(),
            })
            if verbose:
                print(f"R2 = {scores.mean():.4f} +/- {scores.std():.4f}")
        except Exception as e:
            if verbose:
                print(f"Error: {e}")

    cv_df = pd.DataFrame(cv_results)
    if verbose and len(cv_df) > 0:
        print(f"\n     Cross-Validation Summary:")
        print(cv_df.to_string(index=False))

    return cv_df


if __name__ == "__main__":
    print("Evaluation module loaded. Use evaluate_all_models() to evaluate models.")
