# 🏪 Walmart Sales Prediction System - Complete End-to-End ML Pipeline

## 📝 1. Project Overview & Objective
This project implements a comprehensive machine learning pipeline to predict weekly sales across 45 Walmart stores. The goal is to forecast sales using historical data while accounting for external factors like holidays, temperature, fuel prices, and regional economic indicators. The project involves extensive exploratory data analysis (EDA), advanced feature engineering, and the training and comparison of 11 different machine learning algorithms, culminating in an interactive Streamlit dashboard.

---

## 🛠️ 2. What is Used? (Tech Stack & Technologies)
- **Language:** Python 3
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning Models:** Scikit-Learn (Linear Models, Decision Trees, Random Forest, SVR, KNN), XGBoost, LightGBM, CatBoost
- **Data Visualization:** Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit
- **Hyperparameter Tuning:** RandomizedSearchCV

---

## 📊 3. The Dataset
The project utilizes historical Walmart sales data sourced competitively from Kaggle. It consists of three primary datasets merged together:
1. **`train.csv` (421,570 rows):** The primary historical sales data containing Store, Department, Date, Weekly Sales, and an `IsHoliday` flag.
2. **`features.csv` (8,190 rows):** Store-specific regional and economic features up to the given date (Temperature, Fuel_Price, CPI, Unemployment, MarkDowns 1-5).
3. **`stores.csv` (45 rows):** Metadata regarding the 45 physical stores, including Store Type (A, B, or C) and square footage Size.

**Target Variable:** `Weekly_Sales`

---

## 🔧 4. Step-by-Step Implementation

### A. Data Loading & Merging
The three independent datasets are merged using inner joins on `Store` and `Date` alongside `Store` respectively, ensuring all historical weekly sales map accurately to their exact regional economic indicators and structural store sizes.

### B. Exploratory Data Analysis (EDA)
Comprehensive temporal, categorical, and continuous analyses were performed. Plots generated dynamically within the pipeline via `src/eda.py` include:
- **Sales Trends over Time:** Visualizing weekly, monthly, and yearly seasonality.
- **Holiday Impact:** Comparing average sales during specific holidays (e.g., Thanksgiving, Super Bowl, Christmas, Labor Day).
- **Correlation Matrices:** Analyzing how variables like CPI, Fuel Price, and store Size intrinsically correlate with `Weekly_Sales`.

### C. Preprocessing & Data Cleaning
- Categorical variables (`Type`, `IsHoliday`) are natively encoded using One-Hot Encoding and Label Encoding.
- Temporal extraction splits the raw `Date` column into continuous `Year`, `Month`, `Week`, `Day` attributes.
- Missing metrics (especially in Markdowns) are aggressively imputed or handled analytically.
- Large continuous variables are standardized/normalized to heavily aid distance-based models (like KNN and SVR).

### D. Advanced Feature Engineering
Robust predictive features proved absolutely essential in moving standard models to extreme performance logic:
- **Lag Features:** Extracting `Weekly_Sales` from 1, 2, and 4 weeks prior to capture autoregressive time-series behavior.
- **Rolling Averages:** Creating 4-week and 8-week moving averages of sales to smooth out immediate volatility.
- **Holiday Indicators:** Exact and custom flags constructed for specific holiday weeks.
- **Seasonal Flags:** Identifying Winter, Spring, Summer, and Fall purchasing spikes.
- **Aggregates:** Calculating static, historical average sales per store and per department.
- **Interaction Effects:** Compound attributes mapped, such as Store Size factored against Store Type variables.

---

## 🏆 5. Model Evaluation & Results

We initially trained 11 baseline models on the fully engineered dataset. Below are the definitive performance capabilities metrics (before targeted hyperparameter tuning):

| Model | R² Score | MAE ($) | RMSE ($) | Train Time (s) |
|---|---|---|---|---|
| **XGBoost** | **0.978** | **$1,538** | $3,308 | 3.95 s |
| **Gradient Boosting** | 0.978 | $1,532 | $3,360 | 467.32 s |
| **LightGBM** | 0.973 | $1,733 | $3,668 | 2.44 s |
| **CatBoost** | 0.972 | $1,792 | $3,791 | 10.55 s |
| **Extra Trees** | 0.969 | $1,697 | $3,955 | 58.00 s |
| **Random Forest** | 0.963 | $1,709 | $4,314 | 130.36 s |
| **Decision Tree** | 0.940 | $1,996 | $5,529 | 5.26 s |
| **KNN Regressor** | 0.925 | $2,952 | $6,179 | 0.04 s |
| **Linear / Ridge / Lasso** | 0.914 | $2,628 | $6,642 | ~0.10 s |
| **SVR (subsampled)** | 0.478 | $7,400 | $16,398 | 4.39 s |

**Key Observations:** Advanced tree-based ensembles and boosting methodologies vastly outperformed linear equations and support vector machines. **XGBoost, Gradient Boosting, and LightGBM** emerged as the strictly strongest tier of algorithmic solutions for this dataset.

---

## ⚙️ 6. Hyperparameter Tuning
The top 3 models were forcefully subjected to a 5-fold `RandomizedSearchCV` against a defined parameter grid to squeeze out maximum predictive power. 

**XGBoost Final Tuning Results (The Best Model):**
- **Test Set R² Score:** Achieved **0.9856**.
- **Mean Absolute Error (MAE):** Dropped tremendously down to **$1,187.50** (a $350+ improvement per prediction over baseline).
- **Optimal Hyperparameters:** `n_estimators=500`, `max_depth=12`, `learning_rate=0.1`, `subsample=0.9`.

By driving down the average absolute error to ~$1.1k on variable weekly store/department sales, we achieved a highly-accurate, structurally viable enterprise forecasting tool.

---

## 💻 7. Interactive Streamlit Dashboard
Alongside the data pipeline architecture, an interactive Streamlit application (`streamlit_app.py`) serves as the clean, visual presentation layer. It features:
- **Project Structure & EDA:** Live, interactive Seaborn charts representing deep dataset insights.
- **Model Comparisons:** Highly visual bar distributions outlining the R² and error metrics comparing the 11 pipeline algorithms dynamically.
- **Live Prediction Engines:** A front-face UI providing users toggles and entry fields. An end-user can manually input store features, target date logic, explicitly select their mathematical model of choice, and generate an immediate weekly sales prediction on-demand.

---

## 🚀 8. Quick Start / How to Run Locally

### Step 1: Virtual Server & Configuration
Ensure you are running inside a Python virtual environment (e.g. `venv` or `conda`). Enter the project directory (`d:\PA_Project`) and map your libraries:
```bash
pip install -r requirements.txt
```

### Step 2: Running the Training Pipeline Core
To sequentially execute the architecture from start to ultimate finish (Data Loading -> Preprocessing -> Detailed Feature Engineering -> Model Grid Training -> Evaluation -> File Exportation):
```bash
python main.py
```
*(Performance Note: If runtime needs to be bypassed, you can issue flags globally such as `python main.py --skip-eda`, `--skip-tuning`, or `--skip-cv`)*

### Step 3: Launch Interactive Server
Once all models, CSVs, and artifacts are safely produced deep inside the `outputs/` folder, run the web application dashboard:
```bash
streamlit run streamlit_app.py
```
