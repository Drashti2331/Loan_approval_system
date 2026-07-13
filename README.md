# Smart Loan Approval Prediction System

An end-to-end, portfolio-ready machine learning system that predicts whether
a loan application should be **Approved** or **Rejected**, with a premium
Streamlit dashboard styled like an after-hours underwriting desk.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-D4A943.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20%2B%20RF-2BA37C.svg)

---

## What this is

- A complete ML pipeline: clean -> explore -> train -> compare -> predict -> explain
- Two models trained head-to-head: **Logistic Regression** vs **Random Forest**
- A 5-page Streamlit dashboard with a custom navy/gold "underwriting desk" theme
- A live prediction form with a **risk gauge**, **confidence score**, and a
  **plain-language explanation** of every verdict

## File Structure

```
loan-approval-app/
|
├── app.py                      # Main entrypoint — run this with `streamlit run app.py`
├── requirements.txt
├── README.md
│
├── data/
│   ├── generate_dataset.py     # Synthesizes loan_data.csv (swap for the real Kaggle file anytime)
│   └── loan_data.csv           # Raw dataset (614 rows, classic Loan Prediction schema)
│
├── models/                     # Generated after training — gitignored by default
│   ├── rf_model.pkl            # Best-performing model (whichever wins the F1 comparison)
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   └── metadata.pkl
│
├── pages/
│   ├── eda.py                  # EDA page
│   ├── train.py                # Train Model page
│   ├── predict.py               # Predict Loan page
│   └── insights.py              # Insights page
│
└── utils/
    ├── preprocess.py           # Cleaning, imputation, encoding, scaling
    ├── model.py                # Training, evaluation, comparison, persistence
    ├── charts.py                # All Plotly chart builders (themed)
    ├── theme.py                 # CSS design tokens + injected stylesheet
    └── data_loader.py           # Streamlit-cached data & model loaders
```

## Dataset

A 614-row dataset matching the classic Kaggle **Loan Prediction** schema
(`Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`,
`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`,
`Credit_History`, `Property_Area`, `Loan_Status`).

> **Note:** The original Kaggle dataset needs Kaggle authentication to fetch
> programmatically, so `data/generate_dataset.py` synthesizes a dataset with
> the same schema, the same realistic missing-value pattern, and a genuine
> underlying approval signal (credit history and income-to-loan ratio
> causally drive the label, with realistic noise) — so every chart and
> model below produces sensible, explainable results out of the box.
> **Drop the real `loan_data.csv` into `data/` at any time** — every script
> reads from that path and column schema only.

## Quickstart

```bash
# 1. Clone & install
git clone <your-repo-url>
cd loan-approval-app
pip install -r requirements.txt

# 2. (Optional) regenerate the sample dataset
python data/generate_dataset.py

# 3. Launch the dashboard
streamlit run app.py
```

Then open the **Train Model** page first (one click trains and saves
both models), and head to **Predict Loan** to try a live application.

## Data Handling (Step 1)

- Loads the CSV with pandas
- Drops exact duplicate rows
- Imputes missing values: **median** for numeric columns, **most frequent**
  (mode) for categorical columns
- Drops `Loan_ID` (an identifier, not a feature)
- Label-encodes every categorical column
- Engineers two derived features: `TotalIncome` and `IncomeToLoanRatio`
- Scales all numeric/encoded features with `StandardScaler`

## Exploratory Data Analysis (Step 2)

The **EDA** page renders, all in interactive Plotly:
- Missing values heatmap + bar chart
- Loan status distribution (donut)
- Applicant vs Coapplicant income distribution
- Education vs Approval rate
- Property Area vs Approval rate
- Correlation heatmap
- Applicant vs Coapplicant income scatter (colored by outcome)

## Machine Learning Models (Step 3)

Trained and compared on an identical 80/20 stratified split:

| Model | Notes |
|---|---|
| Logistic Regression | `max_iter=1000`, interpretable baseline |
| Random Forest | `n_estimators=200`, `max_depth=8`, captures non-linear interactions |

Reported for each: **Accuracy, Precision, Recall, F1 Score, ROC AUC,
Confusion Matrix, ROC Curve, full Classification Report** — plus a sortable
head-to-head comparison table. The model with the highest F1 score is
automatically saved as the production model.

## Prediction Module (Step 4)

The **Predict Loan** page collects: Applicant Income, Coapplicant Income,
Loan Amount, Loan Term, Credit History, Education, Self Employed, Property
Area, Married, Dependents (+ Gender). On submit, it shows:

- A wax-seal-style **Approved / Rejected** verdict
- An **approval probability %**
- A **risk gauge** (speedometer-style, green/amber/red)
- A **model confidence score**

## Explainability (Step 5 — Bonus AI Feature)

Every prediction comes with a plain-language explanation, e.g.:

> *"This application was rejected mainly because of an unfavorable credit
> history and/or a high loan amount relative to income."*

Built from a combination of **global feature importance** (which features
the model weighs most) and **this specific applicant's values relative to
historical norms** — so the explanation is grounded in both the model and
the individual case, not just a generic feature ranking.

## Dashboard Design

A deliberate **navy + brass** "underwriting desk" theme (not generic
purple glassmorphism): `Fraunces` serif for display headings, `Inter` for
body text, `JetBrains Mono` for data/labels. Signature element: a
wax-seal-style circular badge for the Approved/Rejected verdict. Includes
glass cards, animated KPI tiles, a gradient hero, and a persistent sidebar
showing whether a model is currently trained.

**Pages:** Home · EDA · Train Model · Predict Loan · Insights

## Optimization

- `st.cache_data` for the dataset (loaded once per session)
- `st.cache_resource` for trained model artifacts
- Single source of truth for preprocessing (`utils/preprocess.py`) shared
  by EDA, training, and prediction — no logic duplication or train/serve skew
- Defensive handling of unseen categories at inference time (falls back to
  a known class instead of crashing)
- Every page wrapped in clear empty/error states (e.g. "no trained model
  yet — go train one")

## Future Improvements

- SHAP value waterfalls for true per-prediction explainability
- A gradient boosting model (XGBoost/LightGBM) as a third contender
- Fairness audits across gender and marital status
- Cross-validated hyperparameter tuning
- Swap in the real Kaggle dataset for production use

## Screenshots

_Add screenshots here after running locally:_
- `assets/home.png` — Hero + KPI cards
- `assets/eda.png` — EDA charts
- `assets/train.png` — Model comparison
- `assets/predict.png` — Verdict seal + risk gauge
- `assets/insights.png` — Executive summary

---

Built as a clean, modular, GitHub-ready ML portfolio project.
