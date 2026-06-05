# California House Price Prediction — Machine Learning

Regression model that predicts California house prices using the California Housing Dataset. Trains and compares Linear Regression and Random Forest Regressor, with full exploratory data analysis and a live prediction demo.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)
![R2](https://img.shields.io/badge/R%C2%B2%20Score-80.5%25-27AE60)

---

## Results at a Glance

| Metric | Linear Regression | Random Forest |
|--------|------------------|---------------|
| R² Score | 60.6% | **80.5%** ✓ |
| Mean Absolute Error | $53,320 | **$32,743** ✓ |
| RMSE | $74,560 | **$50,510** ✓ |
| 5-Fold CV R² | — | **80.4% ± 0.5%** |

**Best model:** Random Forest Regressor (100 estimators)  
**Top feature:** MedInc (Median Income) — ~52% of predictive importance  
**Live demo prediction (LA area house):** $236,892

---

## Dataset

- **Source:** California Housing Dataset — built into `sklearn.datasets`
- **Records:** 20,640 district-level rows (no download needed)
- **Features:** 8 numeric inputs per district
- **Target:** Median house value (in units of $100,000)
- **Missing values:** None

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| scikit-learn | Dataset, models (LinearRegression, RandomForestRegressor), metrics, StandardScaler |
| pandas | Data loading, manipulation, and display |
| numpy | Numerical operations |
| matplotlib | Plotting and visualisation |
| seaborn | Correlation heatmap |
| Google Colab | Development and execution environment |

---

## Project Workflow

### Step 1 — Import Libraries
All required libraries imported with warnings suppressed for clean output.

### Step 2 — Load Dataset
```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['HousePrice'] = housing.target
# Shape: (20640, 9)
```

### Step 3 — Feature Description

| Feature | Description | Correlation with Price |
|---------|-------------|----------------------|
| MedInc | Median household income (×$10,000) | +0.69 |
| HouseAge | Median house age in block | +0.11 |
| AveRooms | Average rooms per household | +0.15 |
| AveBedrms | Average bedrooms per household | −0.05 |
| Population | Total block population | −0.02 |
| AveOccup | Average occupants per household | −0.02 |
| Latitude | Geographic latitude | −0.14 |
| Longitude | Geographic longitude | −0.05 |

### Step 4 — Exploratory Data Analysis
Four visualisations:
- **Price distribution** — right-skewed, median ~$180k, hard cap at $500k
- **Correlation heatmap** — MedInc dominates at 0.69
- **Income vs Price scatter** — clear upward trend, non-linear
- **Geographic heatmap** — coastal CA (SF, LA) shows high-value clusters

### Step 5 — Data Preparation
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Training: 16,512 samples | Test: 4,128 samples
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

### Step 6 — Model Training
```python
# Linear Regression (baseline)
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Random Forest (100 trees)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
```

### Step 7 — Evaluation Plots
- Actual vs Predicted scatter (RF clusters tighter around the diagonal)
- Residual plots (LR shows funnel pattern; RF is more evenly distributed)
- Feature importances bar chart (MedInc = top feature)
- R² score bar comparison

### Step 8 — Live Prediction Demo
```python
new_house = {
    'MedInc': 5.0, 'HouseAge': 20.0, 'AveRooms': 6.0,
    'AveBedrms': 1.2, 'Population': 1500.0, 'AveOccup': 3.0,
    'Latitude': 34.05, 'Longitude': -118.24  # Los Angeles area
}
# Random Forest Prediction: $236,892
# Linear Regression Prediction: $258,850
```

---

## Run It

Open in Google Colab — no setup needed, just press **Run All**:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mnaumanzahid-1/house-price-prediction/blob/main/house_price_prediction.ipynb)

Or run locally:
```bash
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook house_price_prediction.ipynb
```

---

## Key Findings

1. **Income drives price more than anything else** — MedInc alone has a 0.69 correlation and contributes ~52% of the Random Forest's predictions
2. **Location is the second biggest factor** — Latitude + Longitude together account for ~30% of importance, reflecting California's coastal premium
3. **Random Forest beats Linear Regression by 20 percentage points** — because price-to-feature relationships are non-linear
4. **The model generalises well** — 5-fold CV R² of 80.4% ± 0.5% is nearly identical to the test score of 80.5%
5. **The $500k dataset cap limits accuracy at the high end** — visible in both residual plots as a cluster of capped predictions

---

## Author

**Muhammad Nauman Zahid**  
BS Software Engineering — IMSciences, Peshawar  
[LinkedIn](https://www.linkedin.com/in/muhammad-nauman-zahid/) · [GitHub](https://github.com/mnaumanzahid-1)
