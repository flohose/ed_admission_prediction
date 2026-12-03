
# ==========================================
# PART 1: Loading the tools and the data
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("emergency_room_2022_clean.csv")

# The target is Y:
# 1 = Yes/admitted, 0 = No/not admitted
y = (df["Admitted_To_Hospital"] == "Yes").astype(int)

# Hide the columns the model must NOT use
drop_cols = [
    "Admitted_To_Hospital",
    "Wait_Time", "Length_of_Visit", "Primary_Diagnosis",
    "Total_Diagnostic_Services", "Covid_Test",
    "Alcohol_Abuse",
    "Age_Group", "Arrival_Period", "No_Chronic_Conditions",
    "Hospital_ID",
    "Main_Reason_for_Visit", "Second_Reason_for_Visit",
    "Third_Reason_for_Visit", "Fourth_Reason_for_Visit",
    "Fifth_Reason_for_Visit",
]

X = df.drop(columns=drop_cols)

# Turn text columns into numerical columns
X = pd.get_dummies(X, drop_first=True)

# 80% training, 20% testing
# Keep the same admission rate in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Features:", X.shape[1])
print("Train:", X_train.shape[0], "Test:", X_test.shape[0])
print(
    "Admission rate (train/test):",
    round(y_train.mean(), 3),
    round(y_test.mean(), 3)
)


# ==========================================
# PART 2: Model Check
# Train and compare the models
# ==========================================

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# Define the models
models = {

    # Baseline: always predicts the most common outcome
    "Baseline": DummyClassifier(strategy="most_frequent"),

    # Logistic Regression
    "Logistic regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
    ),

    # Random Forest
    "Random forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
    ),

    # Gradient Boosting
    "Gradient boosting": HistGradientBoostingClassifier(
        random_state=42
    ),
}


# ==========================================
# PART 3: Train and evaluate the models
# ==========================================

results = []

for name, model in models.items():

    # Learn from the training patients
    model.fit(X_train, y_train)

    # Probability of admission for each test patient
    prob = model.predict_proba(X_test)[:, 1]

    # Above 50% = predict admitted
    pred = (prob >= 0.5).astype(int)

    # Calculate confusion matrix
    cm = confusion_matrix(y_test, pred)

    # Store evaluation results
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 3),
        "Recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "AUC": round(roc_auc_score(y_test, prob), 3),
    })

    # Display confusion matrix
    print("\n================================")
    print("Confusion Matrix -", name)
    print("================================")
    print(cm)

    # Plot confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Admitted", "Admitted"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

    print("Done:", name)


# ==========================================
# PART 4: Display and save results
# ==========================================

results = pd.DataFrame(results)

print("\nModel Comparison:")
print(results)

# Save results to CSV
results.to_csv("model_check_results.csv", index=False)

print("Saved model_check_results.csv")


# ==========================================
# PART 5: Save the chosen model for the team
# ==========================================

import pickle

# Select Gradient Boosting
best_model = models["Gradient boosting"]

# Save the trained model
with open("gradient_boosting_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

# Save the column names
with open("model_features.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("Saved gradient_boosting_model.pkl and model_features.pkl")
