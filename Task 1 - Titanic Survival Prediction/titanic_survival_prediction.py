
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

OUTPUT = "output"
os.makedirs(OUTPUT, exist_ok=True)

PALETTE = ["#E74C3C", "#2ECC71"]
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "#F8F9FA",
                     "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})

print("=" * 60)
print("  CODSOFT INTERNSHIP — Task 1: Titanic Survival Prediction")
print("=" * 60)

df = pd.read_csv("Titanic-Dataset.csv")
print(f"\n[1] Dataset loaded  →  {df.shape[0]} rows, {df.shape[1]} columns\n")
print(df.head())

print("\n[2] EDA — Basic Info")
print("-" * 40)
print(df.describe())
print("\nMissing values:\n", df.isnull().sum())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Survival Overview", fontsize=16, fontweight="bold", y=1.02)

labels = ["Did Not Survive", "Survived"]
counts = df["Survived"].value_counts().sort_index()
axes[0].bar(labels, counts, color=PALETTE, edgecolor="white", linewidth=2, width=0.5)
axes[0].set_title("Survival Count")
axes[0].set_ylabel("Number of Passengers")
for i, v in enumerate(counts):
    axes[0].text(i, v + 5, str(v), ha="center", fontweight="bold", fontsize=13)

axes[1].pie(counts, labels=labels, colors=PALETTE, autopct="%1.1f%%",
            startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[1].set_title("Survival Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_survival_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Feature Analysis by Survival", fontsize=16, fontweight="bold")

sex_surv = df.groupby(["Sex", "Survived"]).size().unstack()
sex_surv.plot(kind="bar", ax=axes[0][0], color=PALETTE, edgecolor="white", rot=0)
axes[0][0].set_title("Survival by Gender")
axes[0][0].set_xlabel("Gender")
axes[0][0].legend(["Not Survived", "Survived"])

pclass_surv = df.groupby(["Pclass", "Survived"]).size().unstack()
pclass_surv.plot(kind="bar", ax=axes[0][1], color=PALETTE, edgecolor="white", rot=0)
axes[0][1].set_title("Survival by Passenger Class")
axes[0][1].set_xlabel("Pclass")
axes[0][1].legend(["Not Survived", "Survived"])

emb_surv = df.groupby(["Embarked", "Survived"]).size().unstack()
emb_surv.plot(kind="bar", ax=axes[0][2], color=PALETTE, edgecolor="white", rot=0)
axes[0][2].set_title("Survival by Embarked Port")
axes[0][2].set_xlabel("Port")
axes[0][2].legend(["Not Survived", "Survived"])

for surv, color, label in zip([0, 1], PALETTE, ["Not Survived", "Survived"]):
    axes[1][0].hist(df[df["Survived"] == surv]["Age"].dropna(),
                    bins=25, alpha=0.7, color=color, label=label, edgecolor="white")
axes[1][0].set_title("Age Distribution by Survival")
axes[1][0].set_xlabel("Age")
axes[1][0].legend()

for surv, color, label in zip([0, 1], PALETTE, ["Not Survived", "Survived"]):
    axes[1][1].hist(df[df["Survived"] == surv]["Fare"].dropna(),
                    bins=30, alpha=0.7, color=color, label=label, edgecolor="white")
axes[1][1].set_title("Fare Distribution by Survival")
axes[1][1].set_xlabel("Fare")
axes[1][1].legend()

num_df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"]).copy()
num_df["Sex"] = LabelEncoder().fit_transform(num_df["Sex"].fillna("male"))
num_df["Embarked"] = LabelEncoder().fit_transform(num_df["Embarked"].fillna("S"))
corr = num_df.dropna().corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", ax=axes[1][2],
            cbar=True, linewidths=0.5)
axes[1][2].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/02_feature_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✔ EDA charts saved.")

print("\n[3] Preprocessing ...")

data = df.copy()

data["Age"] = data["Age"].fillna(data["Age"].median())
data["Fare"] = data["Fare"].fillna(data["Fare"].median())
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
data["Title"] = data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
data["Title"] = data["Title"].replace(
    ["Lady","Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"], "Rare")
data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
data["AgeBand"] = pd.cut(data["Age"], bins=[0,12,18,35,60,100],
                          labels=["Child","Teen","Adult","MiddleAge","Senior"])
data["AgeBand"] = data["AgeBand"].cat.add_categories("Unknown").fillna("Unknown")

le = LabelEncoder()
for col in ["Sex", "Embarked", "Title", "AgeBand"]:
    data[col] = le.fit_transform(data[col].astype(str))

FEATURES = ["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked",
            "FamilySize","IsAlone","Title","AgeBand"]
X = data[FEATURES]
y = data["Survived"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

print("\n[4] Training Models ...")

models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":          DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=7),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    cv_s = cross_val_score(model, X_scaled, y, cv=cv, scoring="accuracy").mean()

    results[name] = {"model": model, "y_pred": y_pred, "y_prob": y_prob,
                     "accuracy": acc, "auc": auc, "cv_score": cv_s}
    print(f"  {name:<25} Acc={acc:.4f}  AUC={auc:.4f}  CV={cv_s:.4f}")

model_names = list(results.keys())
accuracies  = [results[m]["accuracy"]  for m in model_names]
aucs        = [results[m]["auc"]       for m in model_names]
cvs         = [results[m]["cv_score"]  for m in model_names]

x = np.arange(len(model_names))
fig, ax = plt.subplots(figsize=(13, 6))
bars1 = ax.bar(x - 0.25, accuracies, 0.25, label="Test Accuracy", color="#3498DB", edgecolor="white")
bars2 = ax.bar(x,         aucs,       0.25, label="ROC-AUC",       color="#9B59B6", edgecolor="white")
bars3 = ax.bar(x + 0.25,  cvs,        0.25, label="CV Score",      color="#1ABC9C", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha="right")
ax.set_ylim(0.7, 1.0)
ax.set_ylabel("Score")
ax.set_title("Model Comparison — Accuracy / AUC / CV Score", fontsize=14, fontweight="bold")
ax.legend()
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/03_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

best_name = max(results, key=lambda m: results[m]["auc"])
best      = results[best_name]
print(f"\n[5] Best Model → {best_name}  (AUC={best['auc']:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f"Best Model: {best_name}", fontsize=15, fontweight="bold")

cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Not Survived","Survived"],
            yticklabels=["Not Survived","Survived"], linewidths=1)
axes[0].set_title("Confusion Matrix")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

for name, res in results.items():
    if res["y_prob"] is not None:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[1].plot(fpr, tpr, lw=2, label=f"{name} (AUC={res['auc']:.3f})")
axes[1].plot([0,1],[0,1],"k--", lw=1)
axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1.02])
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curves — All Models")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/04_best_model_analysis.png", dpi=150, bbox_inches="tight")
plt.close()

best_model = best["model"]
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    fi = pd.Series(importances, index=FEATURES).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))
    fi.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title(f"Feature Importance — {best_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    for i, v in enumerate(fi):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT}/05_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

report = classification_report(y_test, best["y_pred"],
                                target_names=["Not Survived","Survived"])
print("\n[6] Classification Report:\n")
print(report)

with open(f"{OUTPUT}/analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("=" * 65 + "\n")
    f.write("  CODSOFT DATA SCIENCE INTERNSHIP\n")
    f.write("  Task 1: Titanic Survival Prediction — Analysis Report\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"Dataset Shape    : {df.shape[0]} rows × {df.shape[1]} columns\n")
    f.write(f"Training Samples : {X_train.shape[0]}\n")
    f.write(f"Testing  Samples : {X_test.shape[0]}\n")
    f.write(f"Features Used    : {', '.join(FEATURES)}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  DATASET STATISTICS\n")
    f.write("-" * 65 + "\n")
    f.write(f"  Survival Rate   : {df['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Female Survival : {df[df['Sex']=='female']['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Male Survival   : {df[df['Sex']=='male']['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Class 1 Survival: {df[df['Pclass']==1]['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Class 2 Survival: {df[df['Pclass']==2]['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Class 3 Survival: {df[df['Pclass']==3]['Survived'].mean()*100:.1f}%\n")
    f.write(f"  Average Age     : {df['Age'].mean():.1f} years\n")
    f.write(f"  Average Fare    : £{df['Fare'].mean():.2f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  MODEL PERFORMANCE SUMMARY\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {'Model':<26} {'Accuracy':>10} {'ROC-AUC':>10} {'CV Score':>10}\n")
    f.write(f"  {'-'*24} {'-'*10} {'-'*10} {'-'*10}\n")
    for name, res in results.items():
        f.write(f"  {name:<26} {res['accuracy']:>10.4f} {res['auc']:>10.4f} {res['cv_score']:>10.4f}\n")
    f.write(f"\n  ★ Best Model: {best_name}\n")
    f.write(f"    Test Accuracy : {best['accuracy']*100:.2f}%\n")
    f.write(f"    ROC-AUC Score : {best['auc']:.4f}\n")
    f.write(f"    CV Score      : {best['cv_score']:.4f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  CLASSIFICATION REPORT\n")
    f.write("-" * 65 + "\n")
    f.write(report + "\n")

    f.write("-" * 65 + "\n")
    f.write("  KEY INSIGHTS\n")
    f.write("-" * 65 + "\n")
    f.write("  1. Gender is the strongest predictor — females survived at much higher rates.\n")
    f.write("  2. Passenger class directly correlates with survival (1st > 2nd > 3rd).\n")
    f.write("  3. Children had a higher survival probability compared to adults.\n")
    f.write("  4. Passengers who paid higher fares (1st class) were more likely to survive.\n")
    f.write("  5. Traveling alone slightly reduced survival chances.\n")
    f.write("  6. Embarked port (Cherbourg) showed a higher survival rate.\n\n")

    f.write("-" * 65 + "\n")
    f.write("  OUTPUT FILES\n")
    f.write("-" * 65 + "\n")
    f.write("  01_survival_distribution.png  — Survival count & pie chart\n")
    f.write("  02_feature_analysis.png       — Feature distributions & correlation\n")
    f.write("  03_model_comparison.png       — All models side-by-side comparison\n")
    f.write("  04_best_model_analysis.png    — Confusion matrix & ROC curves\n")
    f.write("  05_feature_importance.png     — Feature importance ranking\n")
    f.write("  analysis_report.txt           — This report\n")
    f.write("=" * 65 + "\n")

print("\n  ✔ Analysis report saved.")
print("\n" + "=" * 60)
print("  Task 1 Complete! All outputs saved to → output/")
print("=" * 60)
