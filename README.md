# AI-Based Hiring Prediction System

Machine-learning pipeline that predicts a recruiter's **Hire / Reject** decision from resume features.

## Live demo (Streamlit)
```bash
streamlit run app.py
```
Three tabs: **Predict** (enter a candidate, get Hire/Reject with probability), **Data Insights** (class balance, hire rate by experience/projects, AI Score leakage) and **Model Performance** (model table, confusion matrix, ROC, feature importance).

![App screenshot](docs/app_predict.png)

## Dataset
1,000 synthetic resumes (`data/AI-Based_Hiring_Prediction_System_2.csv`).

| Column | Description |
|---|---|
| Resume_ID, Name | Identifiers (dropped before modeling) |
| Skills | Comma-separated technical skills (multi-hot encoded) |
| Experience (Years) | Total work experience |
| Education | Highest qualification |
| Certifications | Relevant certification (`None` kept as a category) |
| Job Role | Applied role |
| Salary Expectation ($) | Expected salary |
| Projects Count | Projects completed |
| **Recruiter Decision** | **Target** (Hire 81% / Reject 19%) |
| AI Score (0-100) | Present in the CSV but **excluded**, see below |

## Approach
1. Read `"None"` certifications as a category instead of missing values.
2. Preprocess: standard-scale numerics, one-hot encode categoricals, multi-hot encode skills.
3. Stratified 80/20 split, 5-fold CV on the training set.
4. Compare Logistic Regression, Random Forest and Gradient Boosting (class-imbalance aware metrics).
5. Evaluate with ROC-AUC, per-class F1, confusion matrix and permutation importance.

## Results (held-out test set, 200 resumes)
| Model | CV AUC | Test AUC | F1 (Hire) | F1 (Reject) |
|---|---|---|---|---|
| **Logistic Regression** (final) | 0.998 | 0.9985 | 0.962 | 0.864 |
| Gradient Boosting | 0.996 | 0.9945 | 0.979 | 0.907 |
| Random Forest | 0.989 | 0.9868 | 0.963 | 0.850 |

The final model caught every Reject (recall 1.00) but wrongly rejected 12 of 162 Hires (Reject precision 0.76).

### Data insights
| | |
|---|---|
| ![Hire rate by experience](reports/figures/hire_rate_by_experience.png) | ![AI Score leakage](reports/figures/ai_score_leakage.png) |

### Model evaluation
![Evaluation](reports/figures/evaluation.png)
![Feature importance](reports/figures/feature_importance.png)

**Key drivers:** Experience (importance 0.41) and Projects Count (0.11). Skills, certifications, role, education and salary contribute almost nothing.

## Data-leakage finding: AI Score
`AI Score` is not in the dataset description and perfectly separates the classes (score ≤ 60 → all Reject, ≥ 65 → all Hire). Including it gives a perfect 1.000 AUC/F1 with tree models, because the score effectively encodes the decision itself and would not exist before a real decision is made. It is therefore **excluded from the main model**; the leakage comparison is reproduced at the end of `train.py`.

## Project structure
```
ai-hiring-prediction/
├── app.py               # Streamlit demo
├── data/                # raw dataset
├── src/
│   ├── hiring_utils.py  # custom Skills multi-hot transformer
│   ├── train.py         # training, evaluation, plots, leakage demo
│   ├── eda.py           # exploratory charts
│   └── predict.py       # single-candidate inference
├── models/              # saved model (hiring_model.joblib)
├── reports/             # metrics + figures
├── docs/                # app screenshot
└── requirements.txt
```

## How to run
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train                # trains and saves model + reports
python -m src.predict              # example predictions
streamlit run app.py               # interactive demo
```

### Deploy free
Push to GitHub, then on [share.streamlit.io](https://share.streamlit.io) choose the repo and set the main file to `app.py` to get a public link.
Run commands from the repository root with `python -m` so the `src.` imports resolve.

### Predict programmatically
```python
from src.predict import predict
predict(7, 90000, 8, "M.Tech", "AWS Certified", "Data Scientist", "Python, SQL, Machine Learning")
# {'decision': 'Hire', 'hire_probability': 1.0}
```

## Limitations
The data is synthetic and the decision rule is largely mechanical, so near-perfect scores will not transfer to real hiring data. Real use would also require bias and fairness auditing.
