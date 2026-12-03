import joblib, pandas as pd
from pathlib import Path
from src.hiring_utils import SkillsMultiHot  # needed to unpickle
model = joblib.load(Path(__file__).resolve().parent.parent / "models" / "hiring_model.joblib")
def predict(experience, salary, projects, education, certification, job_role, skills):
    row = pd.DataFrame([{"Experience (Years)": experience, "Salary Expectation ($)": salary,
        "Projects Count": projects, "Education": education, "Certifications": certification,
        "Job Role": job_role, "Skills": skills}])
    p = model.predict_proba(row)[0, 1]
    return {"decision": "Hire" if p >= .5 else "Reject", "hire_probability": round(float(p), 3)}
if __name__ == "__main__":
    print(predict(2, 70000, 3, "B.Sc", "None", "Software Engineer", "Java, React"))
    print(predict(7, 90000, 8, "M.Tech", "AWS Certified", "Data Scientist", "Python, SQL, Machine Learning"))
