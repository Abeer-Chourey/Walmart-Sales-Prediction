"""
Walmart Sales Prediction -- Interactive Streamlit Dashboard
===========================================================
Launch: streamlit run streamlit_app.py
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -- Config -----------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")


# -- Page Config ------------------------------------------------------------
st.set_page_config(
    page_title="Walmart Sales Predictor",
    page_icon="W",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Custom CSS -------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #1a1a2e 50%, #16213e 100%);
    }

    p, span, label, li, .stMarkdown {
        color: #f4f6f9 !important;
    }


    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    .metric-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid rgba(0, 210, 255, 0.15);
        border-radius: 16px;
        padding: 24px;
        margin: 8px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #48dbfb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #00d2ff;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a1a, #1a1a2e);
        border-right: 1px solid rgba(123, 47, 247, 0.2);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        background: rgba(26, 26, 46, 0.8);
        border: 1px solid rgba(0, 210, 255, 0.1);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(0, 210, 255, 0.2), rgba(123, 47, 247, 0.2));
        border: 1px solid rgba(0, 210, 255, 0.4);
        color: #ffffff !important;
    }

    .stButton button {
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 24px;
        transition: all 0.3s ease;
    }

    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 210, 255, 0.3);
    }

    hr {
        border-color: rgba(123, 47, 247, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# -- Helper Functions -------------------------------------------------------
@st.cache_data
def load_dataset():
    train = pd.read_csv(os.path.join(DATASET_DIR, "train.csv"))
    features = pd.read_csv(os.path.join(DATASET_DIR, "features.csv"))
    stores = pd.read_csv(os.path.join(DATASET_DIR, "stores.csv"))

    df = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
    df = df.merge(stores, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    return df, stores
@st.cache_data
def load_engineered_data():
    from src.data_loader import load_and_merge_data
    from src.preprocessing import preprocess_data
    from src.feature_engineering import engineer_features
    
    df = load_and_merge_data(verbose=False)
    df = preprocess_data(df, verbose=False)
    df = engineer_features(df, verbose=False)
    return df


@st.cache_data
def load_comparison():
    path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_cv_results():
    path = os.path.join(OUTPUT_DIR, "cross_validation_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def load_model():
    path = os.path.join(MODELS_DIR, "best_model.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None


def get_plot_files():
    return sorted(glob.glob(os.path.join(PLOTS_DIR, "*.png")))


# -- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.markdown("# Walmart Sales")
    st.markdown("### Prediction System")
    st.markdown("---")
    st.markdown("""
    **Built with:**
    - Python & Scikit-learn
    - 11 ML Algorithms
    - Boosting Models
    - Advanced Feature Engineering
    """)
    st.markdown("---")
    st.markdown("##### Project Info")
    st.caption(f"Dataset: `{DATASET_DIR}`")
    st.caption(f"Models: `{MODELS_DIR}`")
    st.caption(f"Plots: `{PLOTS_DIR}`")


# -- Main Content -----------------------------------------------------------
st.markdown("# Walmart Sales Prediction System")
st.markdown("*Advanced ML pipeline for store-level weekly sales forecasting*")
st.markdown("---")

# -- Tabs -------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Overview",
    "EDA Visualizations",
    "Model Comparison",
    "Best Model",
    "Predict Sales",
])

# === TAB 1: Data Overview ==================================================
with tab1:
    st.markdown("## Dataset Overview")

    df, stores = load_dataset()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Stores</div>
            <div class="metric-value">{df['Store'].nunique()}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Departments</div>
            <div class="metric-value">{df['Dept'].nunique()}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Avg Weekly Sales</div>
            <div class="metric-value">${df['Weekly_Sales'].mean():,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("### Sample Data")
        st.dataframe(df.head(20), use_container_width=True, height=400)

    with col_right:
        st.markdown("### Column Info")
        info_data = []
        for col in df.columns:
            info_data.append({
                "Column": col,
                "Type": str(df[col].dtype),
                "Non-Null": f"{df[col].notna().sum():,}",
                "Unique": df[col].nunique(),
            })
        st.dataframe(pd.DataFrame(info_data), use_container_width=True, height=400)

    st.markdown("---")

    st.markdown("### Target Variable: Weekly Sales")
    col1, col2, col3, col4, col5 = st.columns(5)
    stats = df["Weekly_Sales"].describe()
    for col, (label, key) in zip(
        [col1, col2, col3, col4, col5],
        [("Mean", "mean"), ("Median", "50%"), ("Std Dev", "std"), ("Min", "min"), ("Max", "max")]
    ):
        with col:
            st.metric(label, f"${stats[key]:,.0f}")

    st.markdown("### Store Types")
    st.dataframe(stores, use_container_width=True)


# === TAB 2: EDA Visualizations =============================================
with tab2:
    st.markdown("## Exploratory Data Analysis")

    plot_files = get_plot_files()

    if not plot_files:
        st.warning("No EDA plots found. Run `python main.py` first to generate them.")
    else:
        plot_descriptions = {
            "01_sales_distribution": "**Sales Distribution** -- Histogram and log-transformed view of weekly sales. Most sales are concentrated in lower ranges with a right skew.",
            "02_sales_by_store": "**Average Sales by Store** -- Stores 20, 4, and 14 tend to have the highest average weekly sales.",
            "03_sales_by_department": "**Top 20 Departments** -- Department 92 and 95 lead in average sales.",
            "04_sales_over_time": "**Weekly Sales Trend** -- Clear seasonal patterns with spikes during holidays (Thanksgiving, Christmas).",
            "05_monthly_sales": "**Monthly Sales Pattern** -- November and December show peak sales due to holidays.",
            "06_holiday_vs_nonholiday": "**Holiday Impact** -- Holiday weeks show significantly higher average sales.",
            "07_sales_by_store_type": "**Store Type Analysis** -- Type A stores (largest) generate the most revenue.",
            "08_correlation_heatmap": "**Feature Correlations** -- Shows relationships between all numerical features.",
            "09_sales_vs_indicators": "**Economic Indicators** -- Temperature, fuel price, CPI, and unemployment vs sales.",
            "10_outlier_detection": "**Outlier Analysis** -- Box plots showing distribution and outliers in key variables.",
            "11_markdown_effects": "**MarkDown Effects** -- Impact of promotional markdowns on weekly sales.",
            "12_yearly_comparison": "**Year-over-Year Comparison** -- Weekly sales patterns compared across years.",
        }

        for i in range(0, len(plot_files), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(plot_files):
                    with col:
                        basename = os.path.splitext(os.path.basename(plot_files[idx]))[0]
                        desc = plot_descriptions.get(basename, f"**{basename}**")
                        st.markdown(desc)
                        st.image(plot_files[idx], use_container_width=True)
                        st.markdown("---")


# === TAB 3: Model Comparison ===============================================
with tab3:
    st.markdown("## Model Comparison")

    comparison = load_comparison()
    cv_results = load_cv_results()

    if comparison is None:
        st.warning("No model comparison results found. Run `python main.py` first.")
    else:
        best = comparison.iloc[0]
        r2_col = "R2 Score" if "R2 Score" in comparison.columns else "R2 Score"
        rmse_col = "RMSE"

        st.success(f"**Best Model: {best['Model']}** -- R2 = {best[r2_col]:.6f}, RMSE = ${best[rmse_col]:,.2f}")

        st.markdown("---")

        st.markdown("### All Model Metrics")

        styled = comparison.copy()
        styled["MAE"] = styled["MAE"].apply(lambda x: f"${x:,.2f}")
        styled["RMSE"] = styled["RMSE"].apply(lambda x: f"${x:,.2f}")
        styled["MSE"] = styled["MSE"].apply(lambda x: f"{x:,.0f}")
        styled[r2_col] = styled[r2_col].apply(lambda x: f"{x:.6f}")
        if "Train R2" in styled.columns:
            styled["Train R2"] = styled["Train R2"].apply(
                lambda x: f"{x:.6f}" if pd.notna(x) else "N/A"
            )
        styled["Train Time (s)"] = styled["Train Time (s)"].apply(lambda x: f"{x:.1f}s")

        st.dataframe(styled, use_container_width=True, height=450)

        st.markdown("---")

        st.markdown("### Visual Comparison")
        comp_plots = [
            f for f in get_plot_files()
            if any(name in f for name in ["13_r2", "14_rmse", "15_training", "16_actual", "17_residual", "18_bias"])
        ]

        for i in range(0, len(comp_plots), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(comp_plots):
                    with col:
                        st.image(comp_plots[idx], use_container_width=True)

        if cv_results is not None:
            st.markdown("---")
            st.markdown("### Cross-Validation Results")
            cv_styled = cv_results.copy()
            for col in ["CV Mean R2", "CV Std R2", "CV Min R2", "CV Max R2"]:
                if col in cv_styled.columns:
                    cv_styled[col] = cv_styled[col].apply(lambda x: f"{x:.6f}")
            st.dataframe(cv_styled, use_container_width=True)


# === TAB 4: Best Model ====================================================
with tab4:
    st.markdown("## Best Model Analysis")

    comparison = load_comparison()
    model = load_model()

    if comparison is None or model is None:
        st.warning("Run `python main.py` first to train models.")
    else:
        best = comparison.iloc[0]
        r2_col = "R2 Score" if "R2 Score" in comparison.columns else "R2 Score"

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model</div>
                <div class="metric-value" style="font-size: 1.2rem;">{best['Model']}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">R2 Score</div>
                <div class="metric-value">{best[r2_col]:.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">RMSE</div>
                <div class="metric-value">${best['RMSE']:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">MAE</div>
                <div class="metric-value">${best['MAE']:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        fi_plot = os.path.join(PLOTS_DIR, "19_feature_importance.png")
        if os.path.exists(fi_plot):
            st.markdown("### Feature Importance")
            st.image(fi_plot, use_container_width=True)

        st.markdown("### Model Parameters")
        if hasattr(model, "get_params"):
            params = model.get_params()
            params_df = pd.DataFrame([
                {"Parameter": k, "Value": str(v)}
                for k, v in sorted(params.items())
            ])
            st.dataframe(params_df, use_container_width=True, height=300)

        st.markdown("### Model Analysis")
        if "Train R2" in best.index and pd.notna(best.get("Train R2")):
            train_r2 = best["Train R2"]
            test_r2 = best[r2_col]
            gap = train_r2 - test_r2

            if gap > 0.05:
                st.warning(f"**Slight Overfitting Detected** -- Train R2 ({train_r2:.4f}) is {gap:.4f} higher than Test R2 ({test_r2:.4f}). Consider more regularization.")
            elif gap < -0.01:
                st.info(f"**Underfitting Indication** -- Train R2 ({train_r2:.4f}) is lower than Test R2 ({test_r2:.4f}). Model may benefit from more complexity.")
            else:
                st.success(f"**Good Generalization** -- Train R2 ({train_r2:.4f}) approx Test R2 ({test_r2:.4f}). Gap = {gap:.4f}")
        else:
            st.info("Train R2 not available for bias-variance analysis.")

        st.markdown("""
        **Why tree-based/boosting models typically win:**
        - Sales data has non-linear relationships with features
        - Boosting models handle feature interactions naturally
        - Ensemble methods reduce variance through averaging
        - Gradient boosting focuses on hard-to-predict samples
        """)


# === TAB 5: Predict Sales ==================================================
with tab5:
    st.markdown("## Predict Weekly Sales")

    model = load_model()
    if model is None:
        st.warning("No trained model found. Run `python main.py` first.")
    else:
        df, stores = load_dataset()

        dept_mapping = {
            1: 'Candy & Beverages', 2: 'Health & Beauty', 3: 'Stationery', 4: 'Commercial Bread',
            5: 'Media & Gaming', 6: 'Cameras', 7: 'Toys', 8: 'Pets', 9: 'Sporting Goods',
            10: 'Automotive', 11: 'Hardware', 12: 'Paint', 13: 'Household Chemicals',
            14: 'Home Management', 16: 'Lawn & Garden', 17: 'Home Decor', 18: 'Seasonal',
            19: 'Piece Goods', 20: 'Bath', 21: 'Books', 22: 'Bedding', 23: 'Menswear',
            24: 'Boyswear', 25: 'Shoes', 26: 'Infant Apparel', 27: 'Ladieswear',
            28: 'Hosiery', 29: 'Sleepwear', 30: 'Intimate Apparel', 31: 'Accessories',
            32: 'Jewelry', 33: 'Girls Wear', 34: 'Womens Shoes', 35: 'Plus Sizes',
            36: 'Outerwear', 38: 'Prescription Pharmacy', 40: 'OTC Pharmacy', 46: 'Cosmetics',
            79: 'Infant Consumables', 81: 'Commercial Meat', 82: 'Impulse Merchandise',
            83: 'Seafood', 85: 'Photo', 87: 'Wireless', 90: 'Dairy', 91: 'Frozen Foods',
            92: 'Dry Grocery', 93: 'Fresh Meat', 94: 'Produce', 95: 'DSD Grocery',
            96: 'Liquor', 97: 'Meat', 98: 'Bakery', 99: 'Auto Services'
        }

        st.markdown("### Input Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            store = st.selectbox(
                "Store", 
                sorted(df["Store"].unique()),
                format_func=lambda x: f"Store #{x}"
            )
            dept = st.selectbox(
                "Department", 
                sorted(df["Dept"].unique()),
                format_func=lambda x: f"{dept_mapping.get(x, 'General Merchandise')} (Dept {x})"
            )
            is_holiday = st.checkbox("Holiday Week?")

        with col2:
            temperature = st.slider("Temperature (F)", -10.0, 110.0, 60.0)
            fuel_price = st.slider("Fuel Price ($)", 2.0, 5.0, 3.5)
            unemployment = st.slider("Unemployment Rate", 3.0, 15.0, 7.0)

        with col3:
            cpi = st.slider("CPI", 120.0, 250.0, 180.0)
            size = stores[stores["Store"] == store]["Size"].values[0]
            store_type = stores[stores["Store"] == store]["Type"].values[0]
            st.info(f"**Store {store}**: Type {store_type}, Size {size:,} sq ft")

        st.markdown("---")

        if st.button("Predict Sales", use_container_width=True):
            st.info("🔄 Generating real-time prediction using engineered context... (first run caches data)")
            with st.spinner("Fetching historical baselines & engineering features..."):
                eng_df = load_engineered_data()
                
                # Filter for the specific store and department to grab the latest lag features and averages
                store_dept_hist = eng_df[(eng_df["Store"] == store) & (eng_df["Dept"] == dept)]
                
                if len(store_dept_hist) == 0:
                    st.error("❌ Not enough historical data for this specific Store and Department combination. Please pick another Dept.")
                else:
                    # Grab latest structural row (best estimate for lags and averages)
                    row = store_dept_hist.iloc[-1].copy()
                    
                    # Override with user inputs
                    row["Temperature"] = temperature
                    row["Fuel_Price"] = fuel_price
                    row["CPI"] = cpi
                    row["Unemployment"] = unemployment
                    row["IsHoliday"] = 1 if is_holiday else 0
                    
                    # Re-calculate direct interactions affected by the manual override
                    if "Holiday_x_Dept" in row:
                        row["Holiday_x_Dept"] = row["IsHoliday"] * dept
                    
                    # Ensure prediction columns perfectly match what the model was trained on
                    # (i.e. everything from engineer_features minus Weekly_Sales)
                    model_features = [c for c in eng_df.columns if c != "Weekly_Sales"]
                    X_pred = pd.DataFrame([row])[model_features]
                    
                    # Execute Model Inference
                    try:
                        pred_value = model.predict(X_pred)[0]
                        # Fix negative predictions which are impossible in retail
                        pred_value = max(0, pred_value)
                        
                        st.markdown(f"""
                        <div class="metric-card" style="text-align: center; padding: 40px; background: linear-gradient(145deg, #16213e, #0e1117);">
                            <div class="metric-label">Predicted Weekly Sales</div>
                            <div class="metric-value" style="font-size: 4rem; color: #00d2ff;">
                                ${pred_value:,.2f}
                            </div>
                            <p style="color: #48dbfb; margin-top: 16px;">
                                Output generated via {type(model).__name__}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f"Prediction failed due to feature mismatch: {e}")


# -- Footer -----------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #00d2ff;'>"
    "Walmart Sales Prediction System -- Built with Python, Scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
