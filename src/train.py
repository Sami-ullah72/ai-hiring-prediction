"""AI-Based Hiring Prediction System - end-to-end pipeline.
Target: Recruiter Decision (Hire=1 / Reject=0).
Features follow the Dataset Description (AI Score excluded to avoid leakage)."""
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             f1_score, RocCurveDisplay, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "AI-Based_Hiring_Prediction_System_2.csv"
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
FIGS = REPORTS / "figures"
for d in (MODELS, FIGS): d.mkdir(parents=True, exist_ok=True)
SEED = 42
NUM = ["Experience (Years)", "Salary Expectation ($)", "Projects Count"]
CAT = ["Education", "Certifications", "Job Role"]

from src.hiring_utils import SkillsMultiHot

def load():
    df = pd.read_csv(DATA, keep_default_na=False)       # keep "None" certification as a category
    df["Skills"] = df["Skills"].astype(str)
    df["target"] = (df["Recruiter Decision"] == "Hire").astype(int)
    return df

def preprocessor(num):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("skills", SkillsMultiHot(), ["Skills"]),
    ])

def models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
    }

def run(df, num, label):
    X, y = df[num + CAT + ["Skills"]], df["target"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, m in models().items():
        pipe = Pipeline([("prep", preprocessor(num)), ("clf", m)])
        s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["roc_auc", "f1", "f1_macro"])
        pipe.fit(Xtr, ytr); p = pipe.predict(Xte); pr = pipe.predict_proba(Xte)[:, 1]
        rows.append(dict(model=name, cv_auc=s["test_roc_auc"].mean(), cv_f1_hire=s["test_f1"].mean(),
                         cv_f1_macro=s["test_f1_macro"].mean(), test_auc=roc_auc_score(yte, pr),
                         test_f1_hire=f1_score(yte, p), test_f1_reject=f1_score(yte, p, pos_label=0)))
        fitted[name] = pipe
    res = pd.DataFrame(rows).round(4).sort_values("test_auc", ascending=False)
    print(f"\n=== {label} ===\n{res.to_string(index=False)}")
    return res, fitted, (Xtr, Xte, ytr, yte)

if __name__ == "__main__":
    df = load()
    # ---- Main model (assignment spec: no AI Score) ----
    res, fitted, (Xtr, Xte, ytr, yte) = run(df, NUM, "MAIN: without AI Score")
    res.to_csv(REPORTS / "model_comparison.csv", index=False)
    best = res.iloc[0]["model"]; pipe = fitted[best]
    pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
    print(f"\nBest model: {best}")
    print(classification_report(yte, pred, target_names=["Reject", "Hire"], digits=3))
    print("Confusion matrix [Reject, Hire]:\n", confusion_matrix(yte, pred))

    # Plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["Reject", "Hire"], ax=ax[0], colorbar=False)
    ax[0].set_title(f"{best} - Confusion Matrix")
    for n, p in fitted.items(): RocCurveDisplay.from_estimator(p, Xte, yte, ax=ax[1], name=n)
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].set_title("ROC Curves (test set)")
    plt.tight_layout(); plt.savefig(FIGS / "evaluation.png", dpi=130); plt.close()

    # Feature importance (permutation on raw columns = model-agnostic and honest)
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(pipe, Xte, yte, n_repeats=20, scoring="roc_auc", random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values()
    imp.plot.barh(figsize=(7, 4), title="Permutation importance (drop in test AUC)")
    plt.tight_layout(); plt.savefig(FIGS / "feature_importance.png", dpi=130); plt.close()
    print("\nPermutation importance:\n", imp.sort_values(ascending=False).round(4))

    # Save final model refit on all data
    final = Pipeline([("prep", preprocessor(NUM)), ("clf", models()[best])]).fit(df[NUM + CAT + ["Skills"]], df["target"])
    joblib.dump(final, MODELS / "hiring_model.joblib")

    # ---- Leakage demonstration ----
    res2, _, _ = run(df, NUM + ["AI Score (0-100)"], "LEAKAGE DEMO: with AI Score")
    json.dump({"best": best, "main": res.to_dict("records"), "leak": res2.to_dict("records")},
              open(REPORTS / "metrics.json", "w"), indent=1)
