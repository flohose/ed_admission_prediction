# Sick or who you are? What drives hospital admission from the ED

*CSC 576 · Capstone*

When a patient walks into the emergency department, what decides whether they end up admitted to the hospital: **how sick they are**, or **who they are**?

We built on Melissa's Report 1 and Report 2, which used the CDC's 2022 emergency department survey:

- **Report 1** found that admitted patients stay in the ED about **twice as long** as patients who are sent home.
- **Report 2** showed that a model can predict hospital admission using only what is known **at arrival**.

In this project we open up that model. We use **SHAP values** to see which features drive its predictions, and we test one hypothesis:

> **How sick a patient is at arrival matters more for admission than who the patient is.**

## Data

**Source:** [CDC National Hospital Ambulatory Medical Care Survey (NHAMCS)](https://www.cdc.gov/nchs/nhamcs), Emergency Department data, 2022

The **cleaned data is included** as `data/emergency_room_2022_clean.csv`. The original NHAMCS file is too large for GitHub, so it isn't in this repo. To rebuild the cleaned file from scratch, download the original from the CDC link above and save it as `data/emergency_department_2022.csv`.

| | |
|---|---|
| **One row** | One ED visit |
| **Visits** | 16,025 (all kept) |
| **Admitted** | 13.2% |
| **Arrival features** | 50 |

The 50 arrival features fall into four groups:

| Group | Features |
|---|---|
| How sick the patient is | 13 |
| Who the patient is | 27 |
| Timing of the visit | 3 |
| Hospital | 7 |

## How to run

Install the packages:

```bash
pip install -r requirements.txt
```

The cleaned data is already included, so you can **start at step 2**. Run step 1 only if you downloaded the original CDC file and want to redo the cleaning.

| Step | File | How | What it does |
|---|---|---|---|
| 1 *(optional)* | `src/01_clean_prepare_data.ipynb` | Open in VS Code → **Run All** | Cleans and recodes the original data → `data/emergency_room_2022_clean.csv` |
| 2 | `src/02_model_check.py` | `python src/02_model_check.py` | Compares 4 models and saves the chosen one |
| 3 | `src/03_shap_analysis.ipynb` | Open in VS Code → **Run All** | SHAP ranking, group shares, example patient |
| 4 | `src/04_feature_evidence.py` | `python src/04_feature_evidence.py` | Admission rates by triage, chronic conditions and age |

## What's in here

```
data/       cleaned data (the original CDC file is too large, see Data above)
src/        the four analysis files
results/    model scores and the trained model
figures/    charts used in the presentation
```

| File | What it does |
|---|---|
| `data/emergency_room_2022_clean.csv` | Cleaned and recoded ED visits, ready for modeling |
| `src/01_clean_prepare_data.ipynb` | Selects and renames the NHAMCS columns, recodes them into readable labels, and marks missing codes |
| `src/02_model_check.py` | Drops columns not known at arrival, then compares a baseline, logistic regression, random forest and gradient boosting on an 80/20 split; saves gradient boosting |
| `src/03_shap_analysis.ipynb` | Computes SHAP values on 500 test visits, ranks features, and splits importance into severity, patient profile and hospital/timing |
| `src/04_feature_evidence.py` | Admission rate and count by triage level, chronic conditions and age group |
| `results/model_check_results.csv` | Model comparison scores (slide 5) |
| `results/gradient_boosting_model.pkl` | Trained gradient boosting model used for SHAP |
| `results/model_features.pkl` | The 69 encoded feature names the model expects |
| `figures/` | Charts from the presentation |

## Team

| Member | Role |
|---|---|
| **Melissa** | Dataset owner, data cleaning, hypothesis and verdict |
| **Francine** | Model check, model choice, robustness, limitations |
| **Logan** | SHAP values, feature ranking, example patient |
| **Amani** | Feature analysis: triage, chronic conditions, age |
| **Megha** | Team lead, interaction analysis, summary |
