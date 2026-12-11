"""
Walmart Sales Prediction System - Main Pipeline Orchestrator
=============================================================
End-to-end ML pipeline: load > EDA > preprocess > features > train >
evaluate > tune > save best model > predict.

Usage:
    python main.py                     # Full pipeline
    python main.py --skip-eda          # Skip EDA plots
    python main.py --skip-tuning       # Skip hyperparameter tuning
    python main.py --skip-eda --skip-tuning  # Fast run
"""
import os
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import (
    print_header, print_subheader, ensure_dirs, save_model,
    PLOTS_DIR, MODELS_DIR, OUTPUT_DIR,
)
from src.data_loader import load_and_merge_data, load_test_data
from src.eda import run_eda
from src.preprocessing import preprocess_data, split_data, scale_features
from src.feature_engineering import engineer_features
from src.model_training import train_all_models
from src.evaluation import evaluate_all_models, cross_validate_top_models
from src.hyperparameter_tuning import tune_top_models

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Walmart Sales Prediction Pipeline")
    parser.add_argument("--skip-eda", action="store_true",
                        help="Skip EDA visualization generation")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Skip hyperparameter tuning")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip cross-validation")
    return parser.parse_args()


def generate_feature_importance(best_model, feature_names, verbose=True):
    """Generate and save feature importance plot for the best model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]  # Top 20

        fig, ax = plt.subplots(figsize=(12, 8))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))

        ax.barh(
            [feature_names[i] for i in indices][::-1],
            importances[indices][::-1],
            color=colors[::-1],
            edgecolor="none",
        )
        ax.set_xlabel("Feature Importance", fontsize=12)
        ax.set_title("Top 20 Feature Importances -- Best Model", fontweight="bold", fontsize=14)
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, "19_feature_importance.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        if verbose:
            print(f"     [PLOT] Saved -> 19_feature_importance.png")

    # Try SHAP (if available and model supports it)
    try:
        import shap
        if verbose:
            print_subheader("SHAP Feature Importance")
        explainer = shap.TreeExplainer(best_model)
        return explainer
    except Exception as e:
        if verbose:
            print(f"     [!] SHAP analysis skipped: {e}")
        return None


def main():
    args = parse_args()
    ensure_dirs()

    pipeline_start = time.time()

    print("")
    print("=" * 62)
    print("    WALMART SALES PREDICTION SYSTEM")
    print("    Complete ML Pipeline")
    print("=" * 62)
    print("")

    # ======================================================================
    # STEP 1: Load Data
    # ======================================================================
    df = load_and_merge_data(verbose=True)

    # ======================================================================
    # STEP 2: EDA
    # ======================================================================
    if not args.skip_eda:
        run_eda(df)
    else:
        print_header("2. EDA (SKIPPED)")

    # ======================================================================
    # STEP 3: Preprocessing
    # ======================================================================
    df_processed = preprocess_data(df, verbose=True)

    # ======================================================================
    # STEP 4: Feature Engineering
    # ======================================================================
    df_featured = engineer_features(df_processed, verbose=True)

    # ======================================================================
    # STEP 5: Train-Test Split
    # ======================================================================
    print_header("TRAIN-TEST SPLIT")
    X_train, X_test, y_train, y_test = split_data(df_featured, verbose=True)

    # Scale features for models that need it
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, verbose=True)

    # ======================================================================
    # STEP 6: Model Training
    # ======================================================================
    results = train_all_models(
        X_train, X_test, y_train, y_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        verbose=True,
    )

    # ======================================================================
    # STEP 7: Evaluation & Comparison
    # ======================================================================
    comparison = evaluate_all_models(
        results, y_test,
        X_train=X_train, y_train=y_train,
        verbose=True,
    )

    # Cross-validation
    if not args.skip_cv:
        cv_df = cross_validate_top_models(
            results, X_train, y_train, comparison,
            top_n=5, cv=5, verbose=True,
        )
    else:
        cv_df = None

    # ======================================================================
    # STEP 8: Hyperparameter Tuning
    # ======================================================================
    if not args.skip_tuning:
        tuning_results = tune_top_models(
            results, comparison,
            X_train, y_train, X_test, y_test,
            top_n=3, n_iter=20, cv=3,
            verbose=True,
        )
    else:
        tuning_results = {}
        print_header("8. HYPERPARAMETER TUNING (SKIPPED)")

    # ======================================================================
    # STEP 9: Best Model Selection & Feature Importance
    # ======================================================================
    print_header("9. BEST MODEL & FEATURE IMPORTANCE")

    # Determine best model
    if tuning_results:
        best_name = max(tuning_results, key=lambda k: tuning_results[k]["test_r2"])
        best_model = tuning_results[best_name]["best_model"]
        best_r2 = tuning_results[best_name]["test_r2"]
        print(f"\n  [BEST] Best Model (after tuning): {best_name}")
        print(f"     R2 Score: {best_r2:.6f}")
        print(f"     MAE: ${tuning_results[best_name]['test_mae']:,.2f}")
    else:
        best_name = comparison.iloc[0]["Model"]
        best_model = results[best_name]["model"]
        best_r2 = comparison.iloc[0]["R2 Score"]
        print(f"\n  [BEST] Best Model: {best_name}")
        print(f"     R2 Score: {best_r2:.6f}")

    # Save best model
    save_model(best_model, "best_model")
    save_model(scaler, "scaler")

    # Feature importance
    generate_feature_importance(best_model, X_train.columns.tolist())

    # ======================================================================
    # STEP 10: Save Results
    # ======================================================================
    print_header("10. SAVING RESULTS")

    # Save comparison table
    comparison_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    comparison.to_csv(comparison_path, index=False)
    print(f"  [SAVE] Model comparison -> {comparison_path}")

    if cv_df is not None and len(cv_df) > 0:
        cv_path = os.path.join(OUTPUT_DIR, "cross_validation_results.csv")
        cv_df.to_csv(cv_path, index=False)
        print(f"  [SAVE] CV results -> {cv_path}")

    # Save tuning results
    if tuning_results:
        tuning_summary = []
        for name, res in tuning_results.items():
            tuning_summary.append({
                "Model": name,
                "Best CV R2": res["best_cv_score"],
                "Test R2": res["test_r2"],
                "Test MAE": res["test_mae"],
                **res["best_params"],
            })
        tuning_df = pd.DataFrame(tuning_summary)
        tuning_path = os.path.join(OUTPUT_DIR, "tuning_results.csv")
        tuning_df.to_csv(tuning_path, index=False)
        print(f"  [SAVE] Tuning results -> {tuning_path}")

    # ======================================================================
    # SUMMARY
    # ======================================================================
    total_time = time.time() - pipeline_start
    mins, secs = divmod(total_time, 60)

    print("")
    print("=" * 62)
    print("          PIPELINE COMPLETE")
    print("-" * 62)
    print(f"  Best Model:    {best_name}")
    print(f"  R2 Score:      {best_r2:.6f}")
    print(f"  Total Time:    {int(mins)}m {secs:.0f}s")
    print(f"  Outputs:       {OUTPUT_DIR}")
    print("=" * 62)
    print("")

    print(f"  Next steps:")
    print(f"    - View model comparison:  outputs/model_comparison.csv")
    print(f"    - View EDA plots:         outputs/plots/")
    print(f"    - Launch dashboard:       streamlit run streamlit_app.py")

    return comparison, results, tuning_results


if __name__ == "__main__":
    comparison, results, tuning_results = main()
