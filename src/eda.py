"""Exploratory charts used by the Streamlit app and the README."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "AI-Based_Hiring_Prediction_System_2.csv"
HIRE, REJ = "#2a9d8f", "#e76f51"

def load():
    return pd.read_csv(DATA, keep_default_na=False)

def class_balance(df):
    c = df["Recruiter Decision"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 3.8))
    bars = ax.bar(c.index, c.values, color=[HIRE if i == "Hire" else REJ for i in c.index])
    for b, v in zip(bars, c.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 10, f"{v} ({v / len(df):.0%})", ha="center")
    ax.set_title("Class balance"); ax.set_ylabel("Resumes"); ax.set_ylim(0, c.max() * 1.15)
    fig.tight_layout(); return fig

def hire_rate_by_experience(df):
    g = df.groupby("Experience (Years)")["Recruiter Decision"].apply(lambda s: (s == "Hire").mean())
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(g.index, g.values * 100, color=HIRE)
    ax.set_xlabel("Years of experience"); ax.set_ylabel("Hire rate (%)")
    ax.set_title("Hire rate by experience"); ax.set_xticks(range(0, 11)); ax.set_ylim(0, 105)
    fig.tight_layout(); return fig

def ai_score_leakage(df):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (lab, col) in enumerate([("Reject", REJ), ("Hire", HIRE)]):
        s = df.loc[df["Recruiter Decision"] == lab, "AI Score (0-100)"]
        ax.scatter(s, i + rng.uniform(-.15, .15, len(s)), s=10, alpha=.5, color=col)
    ax.axvspan(60, 65, color="grey", alpha=.2)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Reject", "Hire"]); ax.set_xlabel("AI Score")
    ax.set_title("AI Score vs decision: no overlap = leakage")
    fig.tight_layout(); return fig

def projects_vs_decision(df):
    g = df.groupby("Projects Count")["Recruiter Decision"].apply(lambda s: (s == "Hire").mean())
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(g.index, g.values * 100, marker="o", color=HIRE)
    ax.set_xlabel("Projects completed"); ax.set_ylabel("Hire rate (%)"); ax.set_title("Hire rate by projects")
    fig.tight_layout(); return fig

CHARTS = {"class_balance": class_balance, "hire_rate_by_experience": hire_rate_by_experience,
          "projects_vs_decision": projects_vs_decision, "ai_score_leakage": ai_score_leakage}

if __name__ == "__main__":
    out = ROOT / "reports" / "figures"; out.mkdir(parents=True, exist_ok=True)
    df = load()
    for name, fn in CHARTS.items():
        fn(df).savefig(out / f"{name}.png", dpi=130)
    print("Saved", list(CHARTS), "to", out)
