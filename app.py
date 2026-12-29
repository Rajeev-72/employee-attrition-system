import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(
    page_title="Employee Attrition Prediction System",
    page_icon="📊",
    layout="wide",
)

# File Paths
MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
ENCODERS_PATH = "models/encoders.pkl"
DATA_PATH = "data/cleaned_data.csv"

CATEGORICAL_COLS = [
    "Gender",
    "MaritalStatus",
    "Department",
    "EducationField",
    "BusinessTravel",
    "JobRole",
    "OverTime",
    "AgeGroup",
]

FEATURE_COLS = [
    "Age", "Gender", "MaritalStatus", "Department", "EducationField",
    "Education", "BusinessTravel", "DistanceFromHome", "JobRole", "JobLevel",
    "JobInvolvement", "JobSatisfaction", "EnvironmentSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance", "PerformanceRating",
    "NumCompaniesWorked", "TotalWorkingYears", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
    "TrainingTimesLastYear", "StockOptionLevel", "OverTime",
    "PercentSalaryHike", "MonthlyIncome", "DailyRate", "HourlyRate",
    "MonthlyRate", "TenureRatio", "JobHoppingIndex", "PromotionStagnation",
    "ManagerStability", "SatisfactionScore", "IncomeToLevelRatio",
    "IsFrequentTraveler", "HasNoStockOptions", "IsEarlyCareer", "LongCommute",
    "AgeGroup",
]


def add_engineered_features(df_in: pd.DataFrame) -> pd.DataFrame:
  out = df_in.copy()
  out["TenureRatio"] = out["YearsAtCompany"] / (out["TotalWorkingYears"] + 1e-5)
  out["JobHoppingIndex"] = out["NumCompaniesWorked"] / (out["TotalWorkingYears"] + 1e-5)
  out["SatisfactionScore"] = (
      out["JobSatisfaction"]
      + out["EnvironmentSatisfaction"]
      + out["RelationshipSatisfaction"]
      + out["WorkLifeBalance"]
  ) / 4.0
  out["IncomeToLevelRatio"] = out["MonthlyIncome"] / out["JobLevel"]
  out["PromotionStagnation"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1e-5)
  out["ManagerStability"] = out["YearsWithCurrManager"] / (out["YearsAtCompany"] + 1e-5)
  out["IsFrequentTraveler"] = (out["BusinessTravel"] == "Travel_Frequently").astype(int)
  out["HasNoStockOptions"] = (out["StockOptionLevel"] == 0).astype(int)
  out["IsEarlyCareer"] = (out["TotalWorkingYears"] <= 2).astype(int)
  out["LongCommute"] = (out["DistanceFromHome"] >= 15).astype(int)
  out["AgeGroup"] = pd.cut(
      out["Age"],
      bins=[0, 25, 35, 45, 55, 120],
      labels=["18-25", "26-35", "36-45", "46-55", "56-65"],
  ).astype(str)
  return out


@st.cache_resource
def load_or_train_artifacts(force_retrain: bool = False):
  if not force_retrain and all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, ENCODERS_PATH]):
    try:
      model = joblib.load(MODEL_PATH)
      scaler = joblib.load(SCALER_PATH)
      encoders = joblib.load(ENCODERS_PATH)
      return model, scaler, encoders, False
    except Exception:
      # Fallback when pickled tree models were saved under a different scikit-learn version
      pass

  raw_df = add_engineered_features(pd.read_csv(DATA_PATH))
  X = raw_df[FEATURE_COLS].copy()
  y = raw_df["Attrition_Flag"].astype(int)

  encoders = {}
  for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

  X_train, _, y_train, _ = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)

  model = RandomForestClassifier(
      n_estimators=100, class_weight="balanced", random_state=42
  )
  model.fit(X_train_scaled, y_train)
  return model, scaler, encoders, True


@st.cache_data
def load_data():
  return pd.read_csv(DATA_PATH)


# Verify required data file exists
if not os.path.exists(DATA_PATH):
  st.error(f"Missing required file: {DATA_PATH}. Check repository files.")
  st.stop()

model, scaler, encoders, used_fallback = load_or_train_artifacts()
df = load_data()

# Navigation Sidebar
st.sidebar.title("📊 HR Analytics Portal")
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📈 HR Dashboard",
        "🔮 Attrition Prediction",
        "💡 Retention Strategies",
        "🤖 Model Performance",
    ],
)

# 1. Home Page
if page == "🏠 Home":
  st.title(
      "📊 Employee Attrition Prediction & Workforce Intelligence System"
  )
  st.write(
      "An end-to-end Machine Learning web application designed to identify"
      " turnover risk and analyze key attrition drivers."
  )
  st.divider()
  c1, c2, c3 = st.columns(3)
  c1.metric("Total Workforce", len(df))
  c2.metric("Base Attrition Rate", f"{(df['Attrition_Flag'].mean() * 100):.2f}%")
  c3.metric("Top Drivers", "OverTime, Income & Tenure")

# 2. HR Dashboard
elif page == "📈 HR Dashboard":
  st.title("📈 Workforce Retention Analytics")
  total_emp = len(df)
  left_emp = int(df["Attrition_Flag"].sum())
  rate = (left_emp / total_emp) * 100

  m1, m2, m3 = st.columns(3)
  m1.metric("Total Headcount", total_emp)
  m2.metric("Employees Departed", left_emp)
  m3.metric("Attrition Rate", f"{rate:.2f}%")
  st.divider()

  col_a, col_b = st.columns(2)
  with col_a:
    st.subheader("Attrition by Department")
    st.bar_chart(pd.crosstab(df["Department"], df["Attrition"]))
  with col_b:
    st.subheader("Attrition by OverTime")
    st.bar_chart(pd.crosstab(df["OverTime"], df["Attrition"]))

# 3. Prediction Page
elif page == "🔮 Attrition Prediction":
  st.title("🔮 Employee Turnover Risk Predictor")
  col1, col2 = st.columns(2)
  with col1:
    age = st.number_input("Age", 18, 65, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    dept = st.selectbox(
        "Department", ["Sales", "Research & Development", "Human Resources"]
    )
    field = st.selectbox(
        "Education Field",
        [
            "Life Sciences",
            "Medical",
            "Marketing",
            "Technical Degree",
            "Human Resources",
            "Other",
        ],
    )
    role = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources",
        ],
    )
    travel = st.selectbox(
        "Business Travel",
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
    )
    overtime = st.selectbox("OverTime", ["No", "Yes"])
    monthly_income = st.number_input(
        "Monthly Income ($)", 1000, 25000, 5000, step=500
    )
    distance = st.number_input("Distance From Home (km)", 1, 30, 5)

  with col2:
    job_level = st.slider("Job Level (1-5)", 1, 5, 2)
    total_working_years = st.number_input("Total Working Years", 0, 40, 6)
    years_at_company = st.number_input("Years at Company", 0, 40, 3)
    years_in_role = st.number_input("Years in Current Role", 0, 20, 2)
    years_promotion = st.number_input("Years Since Last Promotion", 0, 15, 1)
    years_manager = st.number_input("Years with Current Manager", 0, 17, 2)
    num_companies = st.number_input("Num Companies Worked", 0, 9, 1)
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    env_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
    work_life = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
    rel_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
    job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3)
    stock_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])
    education = st.slider("Education Level (1-5)", 1, 5, 3)
    perf_rating = st.selectbox("Performance Rating", [3, 4])
    training_times = st.number_input("Training Times Last Year", 0, 6, 2)
    salary_hike = st.number_input("Percent Salary Hike", 11, 25, 15)
    daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
    hourly_rate = st.number_input("Hourly Rate", 30, 100, 65)
    monthly_rate = st.number_input("Monthly Rate", 2000, 27000, 14000)

  if st.button("🔮 Calculate Risk Score", use_container_width=True):
    raw_dict = {
        "Age": age,
        "Gender": gender,
        "MaritalStatus": marital,
        "Department": dept,
        "EducationField": field,
        "Education": education,
        "BusinessTravel": travel,
        "DistanceFromHome": distance,
        "JobRole": role,
        "JobLevel": job_level,
        "JobInvolvement": job_involvement,
        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": env_satisfaction,
        "RelationshipSatisfaction": rel_satisfaction,
        "WorkLifeBalance": work_life,
        "PerformanceRating": perf_rating,
        "NumCompaniesWorked": num_companies,
        "TotalWorkingYears": total_working_years,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_role,
        "YearsSinceLastPromotion": years_promotion,
        "YearsWithCurrManager": years_manager,
        "TrainingTimesLastYear": training_times,
        "StockOptionLevel": stock_level,
        "OverTime": overtime,
        "PercentSalaryHike": salary_hike,
        "MonthlyIncome": monthly_income,
        "DailyRate": daily_rate,
        "HourlyRate": hourly_rate,
        "MonthlyRate": monthly_rate,
    }

    # Feature Engineering ratios
    raw_dict["TenureRatio"] = years_at_company / (total_working_years + 1e-5)
    raw_dict["JobHoppingIndex"] = num_companies / (total_working_years + 1e-5)
    raw_dict["SatisfactionScore"] = (
        job_satisfaction + env_satisfaction + rel_satisfaction + work_life
    ) / 4.0
    raw_dict["IncomeToLevelRatio"] = monthly_income / job_level
    raw_dict["PromotionStagnation"] = years_promotion / (
        years_at_company + 1e-5
    )
    raw_dict["ManagerStability"] = years_manager / (years_at_company + 1e-5)
    raw_dict["IsFrequentTraveler"] = (
        1 if travel == "Travel_Frequently" else 0
    )
    raw_dict["HasNoStockOptions"] = 1 if stock_level == 0 else 0
    raw_dict["IsEarlyCareer"] = 1 if total_working_years <= 2 else 0
    raw_dict["LongCommute"] = 1 if distance >= 15 else 0

    # Age Grouping
    if age <= 25:
      raw_dict["AgeGroup"] = "18-25"
    elif age <= 35:
      raw_dict["AgeGroup"] = "26-35"
    elif age <= 45:
      raw_dict["AgeGroup"] = "36-45"
    elif age <= 55:
      raw_dict["AgeGroup"] = "46-55"
    else:
      raw_dict["AgeGroup"] = "56-65"

    input_df = pd.DataFrame([raw_dict])

    # Encode categorical columns
    for col, le in encoders.items():
      if col in input_df.columns:
        input_df[col] = le.transform(input_df[col].astype(str))

    # Reorder columns to match scaler's exact feature names
    input_df = input_df[scaler.feature_names_in_]

    # Scale features and predict
    scaled_input = scaler.transform(input_df)
    prob = model.predict_proba(scaled_input)[0][1] * 100

    st.divider()
    st.metric("Estimated Attrition Probability", f"{prob:.2f}%")

    if prob >= 60:
      st.error("🔴 HIGH RISK: Employee is likely to leave.")
    elif prob >= 30:
      st.warning("🟠 MEDIUM RISK: Monitoring and review advised.")
    else:
      st.success("🟢 LOW RISK: Retention metrics stable.")

# 4. Retention Strategies
elif page == "💡 Retention Strategies":
  st.title("💡 Actionable HR Retention Strategies")
  st.markdown("""
    * **Overtime Management:** Limit recurring overtime cycles and redistribute workloads.
    * **Compensation Alignment:** Review market parity for employees with low `IncomeToLevelRatio`.
    * **Career Growth:** Establish clear promotion paths for employees facing `PromotionStagnation`.
    * **Work-Life Balance:** Introduce flexible working hours for employees with long commutes.
    """)

# 5. Model Performance
elif page == "🤖 Model Performance":
  st.title("🤖 Benchmark Model Performance")
  col1, col2, col3, col4 = st.columns(4)
  col1.metric("Accuracy", "84.00%")
  col2.metric("Precision", "52.27%")
  col3.metric("Recall", "46.00%")
  col4.metric("ROC-AUC", "0.824")

  st.divider()
  benchmark_df = pd.DataFrame({
      "Model": [
          "Random Forest (Selected)",
          "Gradient Boosting",
          "Logistic Regression",
          "Decision Tree",
      ],
      "Accuracy": ["84.00%", "83.67%", "81.00%", "75.67%"],
      "Precision": ["52.27%", "51.06%", "45.45%", "32.31%"],
      "Recall": ["46.00%", "48.00%", "70.00%", "42.00%"],
      "F1-Score": ["0.489", "0.495", "0.551", "0.365"],
      "ROC-AUC": ["0.824", "0.835", "0.855", "0.622"],
  })
  st.table(benchmark_df)
