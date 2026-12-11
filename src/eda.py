"""
Exploratory Data Analysis -- Generate comprehensive visualizations.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import PLOTS_DIR, ensure_dirs, print_header, print_subheader, timer

# -- Style Configuration ---------------------------------------------------
sns.set_theme(style="darkgrid", palette="viridis")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "font.size": 10,
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#1a1a2e",
    "text.color": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#b0b0b0",
    "ytick.color": "#b0b0b0",
    "axes.edgecolor": "#333355",
    "grid.color": "#2a2a4a",
    "savefig.facecolor": "#0e1117",
    "savefig.bbox": "tight",
})

PALETTE = ["#00d2ff", "#7b2ff7", "#ff6b6b", "#feca57", "#48dbfb",
           "#ff9ff3", "#54a0ff", "#5f27cd", "#01a3a4", "#f368e0"]


def _save_plot(name: str):
    """Save current figure and close it."""
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"     [PLOT] Saved -> {name}.png")


@timer
def run_eda(df: pd.DataFrame):
    """Generate all EDA visualizations and save to outputs/plots/."""
    ensure_dirs()
    print_header("2. EXPLORATORY DATA ANALYSIS")
    warnings.filterwarnings("ignore", category=UserWarning)

    # -- 1. Sales Distribution ----------------------------------------------
    print_subheader("Sales Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["Weekly_Sales"], bins=80, color="#00d2ff", edgecolor="none", alpha=0.85)
    axes[0].set_title("Distribution of Weekly Sales", fontweight="bold")
    axes[0].set_xlabel("Weekly Sales ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(df["Weekly_Sales"].mean(), color="#ff6b6b", ls="--", lw=2, label=f'Mean: ${df["Weekly_Sales"].mean():,.0f}')
    axes[0].axvline(df["Weekly_Sales"].median(), color="#feca57", ls="--", lw=2, label=f'Median: ${df["Weekly_Sales"].median():,.0f}')
    axes[0].legend(fontsize=9)

    # Log-transformed distribution
    pos_sales = df[df["Weekly_Sales"] > 0]["Weekly_Sales"]
    axes[1].hist(np.log1p(pos_sales), bins=80, color="#7b2ff7", edgecolor="none", alpha=0.85)
    axes[1].set_title("Log-Transformed Sales Distribution", fontweight="bold")
    axes[1].set_xlabel("log(Weekly Sales + 1)")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    _save_plot("01_sales_distribution")

    # -- 2. Sales by Store --------------------------------------------------
    print_subheader("Sales by Store")
    fig, ax = plt.subplots(figsize=(16, 6))
    store_sales = df.groupby("Store")["Weekly_Sales"].mean().sort_values(ascending=False)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(store_sales)))
    ax.bar(store_sales.index.astype(str), store_sales.values, color=colors, edgecolor="none")
    ax.set_title("Average Weekly Sales by Store", fontweight="bold")
    ax.set_xlabel("Store Number")
    ax.set_ylabel("Avg Weekly Sales ($)")
    plt.xticks(rotation=45, fontsize=8)
    plt.tight_layout()
    _save_plot("02_sales_by_store")

    # -- 3. Sales by Department (Top 20) ------------------------------------
    print_subheader("Sales by Department")
    fig, ax = plt.subplots(figsize=(14, 6))
    dept_sales = df.groupby("Dept")["Weekly_Sales"].mean().sort_values(ascending=False).head(20)
    ax.barh(dept_sales.index.astype(str)[::-1], dept_sales.values[::-1], color=PALETTE * 2, edgecolor="none")
    ax.set_title("Top 20 Departments by Average Weekly Sales", fontweight="bold")
    ax.set_xlabel("Avg Weekly Sales ($)")
    ax.set_ylabel("Department")
    plt.tight_layout()
    _save_plot("03_sales_by_department")

    # -- 4. Sales Over Time (Weekly Trend) ----------------------------------
    print_subheader("Sales Trend Over Time")
    fig, ax = plt.subplots(figsize=(16, 5))
    weekly = df.groupby("Date")["Weekly_Sales"].mean()
    ax.plot(weekly.index, weekly.values, color="#00d2ff", lw=1.5, alpha=0.9)
    ax.fill_between(weekly.index, weekly.values, alpha=0.15, color="#00d2ff")
    ax.set_title("Average Weekly Sales Over Time", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Avg Weekly Sales ($)")

    # Highlight holidays
    holidays = df[df["IsHoliday"] == True].groupby("Date")["Weekly_Sales"].mean()
    ax.scatter(holidays.index, holidays.values, color="#ff6b6b", s=25, zorder=5, label="Holiday Weeks", alpha=0.8)
    ax.legend()
    plt.tight_layout()
    _save_plot("04_sales_over_time")

    # -- 5. Monthly Sales Pattern -------------------------------------------
    print_subheader("Monthly Sales Pattern")
    df_temp = df.copy()
    df_temp["Month"] = df_temp["Date"].dt.month
    df_temp["Year"] = df_temp["Date"].dt.year
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly = df_temp.groupby("Month")["Weekly_Sales"].mean()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bars = ax.bar(range(1, 13), monthly.values, color=PALETTE + PALETTE[:2], edgecolor="none")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.set_title("Average Sales by Month", fontweight="bold")
    ax.set_ylabel("Avg Weekly Sales ($)")
    plt.tight_layout()
    _save_plot("05_monthly_sales")

    # -- 6. Holiday vs Non-Holiday ------------------------------------------
    print_subheader("Holiday vs Non-Holiday Sales")
    fig, ax = plt.subplots(figsize=(8, 5))
    holiday_data = df.groupby("IsHoliday")["Weekly_Sales"].agg(["mean", "median", "std"])
    x = [0, 1]
    labels = ["Non-Holiday", "Holiday"]
    bars = ax.bar(x, holiday_data["mean"], color=["#54a0ff", "#ff6b6b"],
                  edgecolor="none", width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_title("Holiday vs Non-Holiday Average Sales", fontweight="bold")
    ax.set_ylabel("Avg Weekly Sales ($)")
    for bar, val in zip(bars, holiday_data["mean"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"${val:,.0f}", ha="center", fontsize=11, fontweight="bold", color="#e0e0e0")
    plt.tight_layout()
    _save_plot("06_holiday_vs_nonholiday")

    # -- 7. Sales by Store Type ---------------------------------------------
    print_subheader("Sales by Store Type")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    type_colors = {"A": "#00d2ff", "B": "#7b2ff7", "C": "#ff6b6b"}

    # Box plot
    for i, t in enumerate(["A", "B", "C"]):
        data = df[df["Type"] == t]["Weekly_Sales"]
        bp = axes[0].boxplot([data.clip(upper=data.quantile(0.95))],
                             positions=[i], widths=0.5,
                             patch_artist=True,
                             boxprops=dict(facecolor=type_colors[t], alpha=0.7),
                             medianprops=dict(color="#feca57", lw=2),
                             whiskerprops=dict(color="#b0b0b0"),
                             capprops=dict(color="#b0b0b0"),
                             flierprops=dict(marker=".", markersize=2, alpha=0.3, color="#b0b0b0"))
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(["Type A", "Type B", "Type C"])
    axes[0].set_title("Sales Distribution by Store Type", fontweight="bold")
    axes[0].set_ylabel("Weekly Sales ($)")

    # Total sales by type
    type_total = df.groupby("Type")["Weekly_Sales"].sum()
    axes[1].pie(type_total, labels=type_total.index, colors=[type_colors[t] for t in type_total.index],
                autopct="%1.1f%%", startangle=90,
                textprops={"color": "#e0e0e0", "fontsize": 12})
    axes[1].set_title("Total Sales Share by Store Type", fontweight="bold")
    plt.tight_layout()
    _save_plot("07_sales_by_store_type")

    # -- 8. Correlation Heatmap ---------------------------------------------
    print_subheader("Correlation Heatmap")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=20)
    plt.tight_layout()
    _save_plot("08_correlation_heatmap")

    # -- 9. Sales vs Economic Indicators ------------------------------------
    print_subheader("Sales vs Economic Indicators")
    indicators = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, col, color in zip(axes.flat, indicators, PALETTE[:4]):
        valid = df[[col, "Weekly_Sales"]].dropna()
        if len(valid) > 5000:
            sample = valid.sample(5000, random_state=42)
        else:
            sample = valid
        ax.scatter(sample[col], sample["Weekly_Sales"], alpha=0.15, s=5, color=color)
        ax.set_title(f"Sales vs {col}", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Weekly Sales ($)")

    plt.tight_layout()
    _save_plot("09_sales_vs_indicators")

    # -- 10. Outlier Detection ----------------------------------------------
    print_subheader("Outlier Detection")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].boxplot(df["Weekly_Sales"].clip(upper=df["Weekly_Sales"].quantile(0.99)),
                    patch_artist=True,
                    boxprops=dict(facecolor="#00d2ff", alpha=0.7),
                    medianprops=dict(color="#feca57", lw=2),
                    whiskerprops=dict(color="#b0b0b0"),
                    capprops=dict(color="#b0b0b0"),
                    flierprops=dict(marker=".", color="#ff6b6b", markersize=3))
    axes[0].set_title("Weekly Sales (clipped 99th pct)", fontweight="bold")

    axes[1].boxplot(df["Size"],
                    patch_artist=True,
                    boxprops=dict(facecolor="#7b2ff7", alpha=0.7),
                    medianprops=dict(color="#feca57", lw=2),
                    whiskerprops=dict(color="#b0b0b0"),
                    capprops=dict(color="#b0b0b0"))
    axes[1].set_title("Store Size", fontweight="bold")

    axes[2].boxplot(df["Temperature"].dropna(),
                    patch_artist=True,
                    boxprops=dict(facecolor="#ff6b6b", alpha=0.7),
                    medianprops=dict(color="#feca57", lw=2),
                    whiskerprops=dict(color="#b0b0b0"),
                    capprops=dict(color="#b0b0b0"))
    axes[2].set_title("Temperature", fontweight="bold")

    plt.tight_layout()
    _save_plot("10_outlier_detection")

    # -- 11. MarkDown Effects -----------------------------------------------
    print_subheader("MarkDown Effects")
    markdown_cols = [c for c in df.columns if "MarkDown" in c]
    if markdown_cols:
        fig, axes = plt.subplots(1, len(markdown_cols), figsize=(4*len(markdown_cols), 5))
        if len(markdown_cols) == 1:
            axes = [axes]
        for ax, col, color in zip(axes, markdown_cols, PALETTE):
            valid = df[[col, "Weekly_Sales"]].dropna()
            valid = valid[valid[col] > 0]
            if len(valid) > 3000:
                sample = valid.sample(3000, random_state=42)
            else:
                sample = valid
            if len(sample) > 0:
                ax.scatter(sample[col], sample["Weekly_Sales"], alpha=0.2, s=5, color=color)
            ax.set_title(f"Sales vs {col}", fontweight="bold", fontsize=10)
            ax.set_xlabel(col, fontsize=9)
            ax.set_ylabel("Weekly Sales ($)", fontsize=9)
        plt.tight_layout()
        _save_plot("11_markdown_effects")

    # -- 12. Yearly Sales Comparison ----------------------------------------
    print_subheader("Yearly Sales Comparison")
    df_temp["WeekOfYear"] = df_temp["Date"].dt.isocalendar().week.astype(int)
    fig, ax = plt.subplots(figsize=(16, 5))
    for year, color in zip(df_temp["Year"].unique(), PALETTE):
        yearly = df_temp[df_temp["Year"] == year].groupby("WeekOfYear")["Weekly_Sales"].mean()
        ax.plot(yearly.index, yearly.values, label=str(year), color=color, lw=2, alpha=0.85)
    ax.set_title("Average Weekly Sales by Week of Year (Year Comparison)", fontweight="bold")
    ax.set_xlabel("Week of Year")
    ax.set_ylabel("Avg Weekly Sales ($)")
    ax.legend(title="Year")
    plt.tight_layout()
    _save_plot("12_yearly_comparison")

    print(f"\n  [OK] All EDA plots saved to {PLOTS_DIR}")


if __name__ == "__main__":
    from src.data_loader import load_and_merge_data
    df = load_and_merge_data(verbose=False)
    run_eda(df)
