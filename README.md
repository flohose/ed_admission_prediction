Sick or who you are? What drives hospital admission from the ED
CSC 576 · Capstone · Team #1
We use Melissa's dataset from Report 1 and Report 2, the CDC NHAMCS 2022 emergency department file. In Report 1 we found that admitted patients stay in the ED about twice as long as patients sent home. In Report 2 we showed that a model can predict hospital admission from what is known at arrival. Here we use SHAP values to see which features drive the predictions, and we test the hypothesis that how sick a patient is at arrival matters more for admission than who the patient is.
Data
CDC National Hospital Ambulatory Medical Care Survey (NHAMCS), Emergency Department data, 2022, https://www.cdc.gov/nchs/nhamcs (not stored in this folder; download it and save it as data/emergency_department_2022.csv). One row is one ED visit. We keep all 16,025 visits; 13.2% were admitted. The model uses 50 arrival features: 13 on how sick the patient is, 27 on who the patient is, 3 on timing and 7 on the hospital.
How to run
pip install -r requirements.txt
Then run the four files in this order from this folder:
src/01_clean_prepare_data.ipynb: open in VS Code and click Run All (clean and recode -> data/emergency_room_2022_clean.csv)
python src/02_model_check.py (compare 4 models, save the chosen model)
src/03_shap_analysis.ipynb: open in VS Code and click Run All (SHAP ranking, group shares, example patient)
python src/04_feature_evidence.py (admission rates by triage, chronic conditions, age)
Files
File
What it does
src/01_clean_prepare_data.ipynb
Selects and renames the NHAMCS columns, recodes them into labels, marks missing codes
src/02_model_check.py
Drops columns not known at arrival, compares baseline, logistic regression, random forest and gradient boosting on an 80/20 split, saves gradient boosting
src/03_shap_analysis.ipynb
Computes SHAP values on 500 test visits, ranks features, splits importance into severity, patient profile and hospital/timing
src/04_feature_evidence.py
Admission rate and n by triage level, chronic conditions and age group
results/model_check_results.csv
Model check (slide 5)
results/gradient_boosting_model.pkl
Trained gradient boosting model used for SHAP
results/model_features.pkl
The 69 encoded feature names the model expects
figures/
Charts in the deck

Who did what
Member
Work
Melissa
Dataset owner, data cleaning, hypothesis and verdict
Francine
Model check, model choice, robustness, limitations
Logan
SHAP values, feature ranking, example patient
Amani
Feature analysis: triage, chronic conditions, age
Megha
Team lead, interaction analysis, summary


