import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
)

# 1. Load dataset (update path/filename if needed)
df = pd.read_csv("ed_admissions.csv")
target = "Admitted"

X = pd.get_dummies(df.drop(columns=[target]), drop_first=False)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Train HistGradientBoostingClassifier
clf = HistGradientBoostingClassifier(random_state=42)
clf.fit(X_train, y_train)

# 3. Compute SHAP values & Top 10 Features
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)
mean_abs_shap = pd.Series(
    np.abs(shap_values).mean(axis=0), index=X_test.columns
).sort_values(ascending=False)
print("Top 10 SHAP Features:\n", mean_abs_shap.head(10))

# 4. Raw-Data Evidence Summary Tables (Printed Once Each)
overall_rate = df[target].mean() * 100

def summarize_group(data, col):
    summary = (
        data.groupby(col, observed=False)[target]
        .agg(n="count", admitted_n="sum", admit_rate=lambda s: round(s.mean() * 100, 1))
    )
    print(f"\n--- {col} ---")
    print(summary)
    return summary

# Prepare grouped columns for Slides 10-12
df_plot = df.copy()
df_plot["Triage_Level"] = df_plot["Triage_Level"].fillna("Missing")

df_plot["Chronic_Group"] = pd.cut(
    df_plot["Total_Chronic_Conditions"],
    bins=[-1, 0, 1, 3, np.inf],
    labels=["0", "1", "2–3", "4+"],
)

df_plot["Age_Group"] = pd.cut(
    df_plot["Age"],
    bins=[-1, 17, 44, 64, 74, np.inf],
    labels=["<18", "18–44", "45–64", "65–74", "75+"],
)

triage_tbl = summarize_group(df_plot, "Triage_Level")
chronic_tbl = summarize_group(df_plot, "Chronic_Group")
age_tbl = summarize_group(df_plot, "Age_Group")

# 5. Model Evaluation Metrics
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

print("\n--- Model Evaluation Metrics ---")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"PR-AUC (Average Precision): {average_precision_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Admitted", "Admitted"]))

# 6. Helper Function for Slide 10–12 Bar Charts
def save_admit_chart(summary_df, title, xlabel, filename, ylim_max):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    bars = ax.bar(summary_df.index.astype(str), summary_df["admit_rate"], color="#2b5c8f", width=0.6)
    ax.axhline(overall_rate, color="#d9534f", linestyle="--", linewidth=1.3,
               label=f"Overall Avg ({overall_rate:.1f}%)")

    for bar, (_, row) in zip(bars, summary_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{row['admit_rate']:.1f}%\n(n={int(row['n']):,})",
            ha="center", va="bottom", fontsize=9.5
        )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Hospital Admission Rate (%)", fontsize=11)
    ax.set_ylim(0, ylim_max)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()

save_admit_chart(triage_tbl, "Admission Rate by Triage Level", "Triage Level",
                 "slide10_triage_admit_rate.png", 56)
save_admit_chart(chronic_tbl, "Admission Rate by Total Chronic Conditions", "Number of Chronic Conditions",
                 "slide11_chronic_admit_rate.png", 45)
save_admit_chart(age_tbl, "Admission Rate by Patient Age Group", "Age Group (Years)",
                 "slide12_age_admit_rate.png", 41)

# 7. SHAP & Confusion Matrix Figures
fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Not Admitted", "Admitted"], cmap="Blues", ax=ax
)
ax.set_title("Confusion Matrix — Admission Prediction", fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

plt.figure()
shap.summary_plot(shap_values, X_test, max_display=10, show=False)
plt.title("Top 10 SHAP Feature Impacts on Hospital Admission")
plt.tight_layout()
plt.savefig("shap_summary_beeswarm.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=10, show=False)
plt.title("Top 10 Features by Mean |SHAP Value|")
plt.tight_layout()
plt.savefig("shap_feature_importance_bar.png", dpi=300, bbox_inches="tight")
plt.show()
