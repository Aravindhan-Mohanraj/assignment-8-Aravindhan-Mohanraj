# 🧮 DA5401 - Assignment 8: Ensemble Learning for Regression

**Course/Track:** DA5401 — Assignment 8  
**Name:** — fill in — · **ID/Team:** — fill in —  
**Date:** 2025-11-10

---

## 🎯 Objective

Build and compare ensemble methods for **hourly bike demand regression** (`hour.csv`), minimizing prediction error (RMSE). Techniques include **Bagging, Boosting, and Stacking**, contrasted against single-regressor baselines.

---

## 📂 Repository Layout (suggested)

```
assignment-8-ensemble-regression/
├── notebooks/
│   └── DA_Assignemnt_8.ipynb
├── src/
│   ├── preprocess.py
│   ├── models.py
│   └── plots.py
├── data/
│   ├── raw/      # hour.csv goes here
│   └── processed/
├── reports/
│   ├── figures/
│   └── tables/
└── README.md
```

---

## 🧩 Problem & Data

- **Task:** Predict total hourly bike rentals `cnt` from weather/temporal features.  
- **Dataset:** `hour.csv` from the Bike Sharing dataset (hourly-level).  
- **Target:** `cnt` (integer count of rentals).  
- **Key features used:** continuous (`temp`, `atemp`, `hum`, `windspeed`, …), binary (`yr`, `holiday`, `workingday`), and one-hot encoded categoricals (`season`, `mnth`, `hr`, `weekday`, `weathersit`).  
- **Dropped columns:** `instant`, `dteday`, `casual`, `registered` (to avoid leakage and IDs).  
- **Split:** 80/20 train/test with `random_state=42`.

---

## ⚙️ Methodology

### Part A — Data Processing & Baselines
- One-hot encode categorical variables with `drop_first=True`.
- Create **two single-regressor baselines**:
  - **Linear Regression**
  - **Decision Tree Regressor** (`max_depth=6`)

### Part B — Ensembles for Bias/Variance
- **Bagging:** `BaggingRegressor(DecisionTreeRegressor(max_depth=6), n_estimators=100, bootstrap=True, random_state=42)`
- **Boosting:** `GradientBoostingRegressor(n_estimators=500, max_depth=6, learning_rate=0.01, loss="squared_error", random_state=42)`

### Part C — Stacking (Meta-Learning)
- **Base learners:** `KNeighborsRegressor(n_neighbors=5)`, Bagging (as above), Boosting (as above)  
- **Meta learner:** `Ridge(alpha=1.0)`  
- **Final model:** `StackingRegressor(estimators=base_learners, final_estimator=Ridge)`

### Part D — Evaluation
- **Metric:** Root Mean Squared Error (RMSE) on held-out test set.  
- **Diagnostics:** Scatter plots of Actual vs Predicted for ensembles and an RMSE comparison bar chart (generated in the notebook).

---

## 📈 Results — Highlights

| Model | RMSE ↓ |
|---|---:|
| Decision Tree (baseline) | 118.45551730357617 |
| Linear Regression (baseline) | 100.44594623557185 |
| Bagging Regressor | 112.25121526059782 |
| Gradient Boosting Regressor | 98.41467989537085 |
| **Stacking Regressor (final)** | **73.17296499848148** |

**Takeaways:**  
- Stacking achieved the **lowest RMSE** and the most stable generalization. ≈ 27.15% lower RMSE vs best single baseline. ≈ 25.65% lower vs Gradient Boosting.

---

## 🔁 Reproducibility

- Python ≥ 3.10  
- Libraries: `pandas`, `numpy`, `matplotlib`, `scikit-learn`  
- Random seeds fixed at **42** where applicable.  
- Data file expected at `data/raw/hour.csv` (or in the notebook’s working directory).

### Setup

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
pip install -U pandas numpy matplotlib scikit-learn jupyter
```

### Run the Notebook

```bash
jupyter notebook notebooks/DA_Assignemnt_8.ipynb
```

---

## 🧾 Comment Cards — Step-by-Step

- **Load data** → reads `hour.csv`; **gives:** dataframe `data` with target `cnt`  
- **Clean & engineer** → drop leakage/ID cols; one-hot encode categoricals; **gives:** `X`, `y`  
- **Split** → 80/20 train/test (`random_state=42`); **gives:** `X_train`, `X_test`, `y_train`, `y_test`  
- **Baselines** → fit Linear Regression & Decision Tree; **gives:** reference RMSEs  
- **Ensembles** → fit Bagging & Gradient Boosting; **gives:** improved RMSEs + plots  
- **Stacking** → fit base learners + Ridge meta-learner; **gives:** final predictions & best RMSE  
- **Compare & conclude** → bar chart + narrative; **gives:** final model choice & rationale

---

## 🧠 Conclusion (Why Stacking Wins)

- **Diversity of learners** (instance-based KNN, tree ensembles, additive boosting) captures complementary patterns.  
- **Meta-learning** via Ridge blends learners to correct residual biases.  
- **Bias–variance balance** outperforms individual models on RMSE.

---

## 📎 Appendix — Key Hyperparameters

- Decision Tree: `max_depth=6`  
- Bagging: `n_estimators=100`, `bootstrap=True`, base tree `max_depth=6`, `random_state=42`  
- Gradient Boosting: `n_estimators=500`, `max_depth=6`, `learning_rate=0.01`, `loss="squared_error"`, `random_state=42`  
- Stacking: base learners = KNN(5), Bagging, Boosting; meta learner = `Ridge(alpha=1.0)`

---

> Replace **Name/ID** at the top, and drop this file as `README.md` in your repo. If you’d like, I can also export the figures from the notebook into `reports/figures/`.
