# Employee Attrition Prediction & Retention Analytics

An end-to-end workforce analytics and machine learning web application built with **Python, Scikit-learn, Pandas, Matplotlib/Seaborn, and Streamlit** to uncover turnover drivers, evaluate HR risk models transparently, and generate actionable retention strategies.

---

## Key Business Insights ("So What?")

From `data/cleaned_data.csv` (**1,500 employees**, **249 departed**, **16.6% overall attrition**):

| Insight | Metric | Business Implication |
|---|---|---|
| **OverTime doubles churn** | **26.2%** (OverTime) vs. **13.1%** (No OverTime) | Workload redistribution is an immediate retention lever |
| **Raw counts ≠ risk rates** | R&D: 153 exits (**16.1%** rate) vs. HR: 14 exits (**23.0%** rate) | Track **% attrition rates**, not raw headcounts |
| **Early-tenure cliff** | Departed avg **3.97 yrs** vs. **12.35 yrs** for stayers | Prioritize onboarding & 12–24 month stay interviews |
| **Compensation gap** | Leavers avg **$7,782/mo** vs. **$10,926/mo** for stayers (**-28.8%**) | Audit pay parity for lower `IncomeToLevelRatio` staff |
| **Role hot-spot** | Sales Executive leads at **22.5%** vs. Healthcare Rep **12.0%** | Target role-specific retention programs |

---

## Model Benchmark (Dynamic Stratified 80/20 Held-Out Split)

Metrics are computed **live inside the app** (no hardcoded tables) using `random_state=42`:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 82.7% | 47.4% | 36.0% | 0.409 | **0.856** |
| **Logistic Regression (Balanced)** *(Default)* | 79.3% | 43.0% | **74.0%** | **0.544** | **0.849** |
| Random Forest (Balanced) | **84.0%** | **53.8%** | 28.0% | 0.368 | 0.819 |
| Decision Tree (Balanced) | 72.0% | 33.0% | 66.0% | 0.440 | 0.712 |

> **Why default to Logistic Regression (Balanced)?** In HR retention screening, missing a departing key employee (false negative) is far costlier than holding a proactive check-in conversation (false positive). Logistic Regression captures **74% of actual departures** vs. only 28% for Random Forest at the default 0.50 threshold.

---

## Features

- **Home:** Executive KPI cards & concise *"So What?"* summary
- **HR Dashboard:** Interactive sidebar/top filters (Department, Gender, OverTime, Job Level), **rate-based** charts (*Department, OverTime, Job Role, Tenure Band*), and insight callouts
- **Attrition Prediction:** Individual turnover risk scorer with **input consistency checks**, **model switcher**, and **observed risk-driver explanations**
- **Retention Strategies:** Prioritized HR action playbook linked directly to dataset evidence
- **Model Performance:** Live benchmark table, **Top-12 Feature Importances** chart, and **Confusion Matrix**
- **Version-Proof Deployment:** Trains models cleanly in `@st.cache_resource` so `scikit-learn` / Python upgrades on Streamlit Community Cloud cannot break unpickling

---

## Tech Stack

- **Language:** Python 3.11+
- **Data & ML:** Pandas, NumPy, Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `DecisionTreeClassifier`), Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit

---

## Run Locally

```bash
git clone https://github.com/Rajeev-72/employee-attrition-system.git
cd employee-attrition-system
pip install -r requirements.txt
streamlit run app.py
```

---

## Dataset Note

Based on an **HR Analytics Employee Attrition dataset** (1,500 cleaned employee records in `data/cleaned_data.csv`; note that the classic Kaggle IBM HR file contains 1,470 rows). Includes 11 engineered ratios/flags such as `TenureRatio`, `IncomeToLevelRatio`, `PromotionStagnation`, `ManagerStability`, and `SatisfactionScore`.
