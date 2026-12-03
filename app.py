"""Streamlit demo for the AI-Based Hiring Prediction System.
Run:  streamlit run app.py"""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from src.hiring_utils import SkillsMultiHot  # noqa: F401  (needed to unpickle the model)
from src import eda

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AI Hiring Prediction", page_icon="🧑‍💼", layout="wide")

@st.cache_resource
def get_model():
    return joblib.load(ROOT / "models" / "hiring_model.joblib")

@st.cache_data
def get_data():
    return eda.load()

model, df = get_model(), get_data()
all_skills = sorted(df["Skills"].str.split(",").explode().str.strip().unique())

st.title("🧑‍💼 AI-Based Hiring Prediction System")
st.caption("Predicts a recruiter's Hire / Reject decision from resume features. "
           "Trained on 1,000 synthetic resumes.")
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Data Insights", "✅ Model Performance"])

# ---------------- Predict ----------------
with tab1:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Candidate profile")
        c1, c2 = st.columns(2)
        exp = c1.slider("Experience (years)", 0, 10, 3)
        proj = c2.slider("Projects completed", 0, 10, 4)
        salary = st.slider("Salary expectation ($)", 40000, 120000, 80000, step=1000)
        c3, c4 = st.columns(2)
        edu = c3.selectbox("Education", sorted(df["Education"].unique()))
        role = c4.selectbox("Job role", sorted(df["Job Role"].unique()))
        cert = st.selectbox("Certification", sorted(df["Certifications"].unique()))
        skills = st.multiselect("Skills", all_skills, default=["Python", "SQL"])
    with right:
        st.subheader("Prediction")
        row = pd.DataFrame([{"Experience (Years)": exp, "Salary Expectation ($)": salary,
                             "Projects Count": proj, "Education": edu, "Certifications": cert,
                             "Job Role": role, "Skills": ", ".join(skills)}])
        p = float(model.predict_proba(row)[0, 1])
        if p >= 0.5:
            st.success(f"### ✅ HIRE  ·  {p:.1%} probability")
        else:
            st.error(f"### ❌ REJECT  ·  {1 - p:.1%} confidence")
        st.progress(p, text=f"Hire probability: {p:.1%}")
        st.markdown("**Try this:** set experience to 0–2 years with few projects, then raise "
                    "experience above 5. The decision flips, matching the pattern in the data "
                    "(no candidate with 5+ years was rejected).")
        st.caption("Synthetic data: for demonstration only, not for real hiring decisions.")

# ---------------- Data insights ----------------
with tab2:
    st.subheader("What the data says")
    a, b = st.columns(2)
    a.pyplot(eda.class_balance(df)); b.pyplot(eda.hire_rate_by_experience(df))
    c, d = st.columns(2)
    c.pyplot(eda.projects_vs_decision(df)); d.pyplot(eda.ai_score_leakage(df))
    st.info("**Why AI Score is excluded:** it separates the classes perfectly "
            "(≤ 60 → all Reject, ≥ 65 → all Hire). It encodes the decision itself, so using it "
            "would give a misleading 'perfect' model that couldn't work before a decision exists.")

# ---------------- Model performance ----------------
with tab3:
    st.subheader("Model comparison (held-out test set, 200 resumes)")
    comp = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    st.dataframe(comp, width="stretch", hide_index=True)
    st.caption("Final model: Logistic Regression (best test AUC).")
    a, b = st.columns(2)
    a.image(str(ROOT / "reports" / "figures" / "evaluation.png"), caption="Confusion matrix and ROC curves")
    b.image(str(ROOT / "reports" / "figures" / "feature_importance.png"),
            caption="Permutation importance: Experience and Projects dominate")
    m = json.load(open(ROOT / "reports" / "metrics.json"))
    leak = pd.DataFrame(m["leak"])[["model", "test_auc", "test_f1_hire", "test_f1_reject"]]
    with st.expander("Leakage demo: same models WITH AI Score"):
        st.dataframe(leak, width="stretch", hide_index=True)
        st.caption("Tree models hit a perfect 1.0, which is the sign of leakage, not skill.")
