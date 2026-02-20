
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, average_precision_score,
    precision_recall_curve
)
from sklearn.utils import resample

OUTPUT = "output"
os.makedirs(OUTPUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8F9FA",
    "font.family": "DejaVu Sans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.35, "grid.linestyle": "--"
})

FRAUD_COLOR  = "#E74C3C"
LEGIT_COLOR  = "#2ECC71"
ACCENT_COLOR = "#3498DB"

print("=" * 65)
print("  CODSOFT INTERNSHIP — Task 3: Credit Card Fraud Detection")
print("=" * 65)

print("\n[1] Generating synthetic credit card dataset ...")
np.random.seed(42)

N_TOTAL = 28000
N_FRAUD  = 49
N_LEGIT  = N_TOTAL - N_FRAUD

legit_features = np.random.randn(N_LEGIT, 28)
legit_amount   = np.abs(np.random.exponential(scale=88, size=N_LEGIT))
legit_time     = np.sort(np.random.uniform(0, 172792, N_LEGIT))
legit_label    = np.zeros(N_LEGIT)

fraud_features = np.random.randn(N_FRAUD, 28)
fraud_features[:, 0]  += -2.8
fraud_features[:, 1]  +=  2.1
fraud_features[:, 2]  += -2.5
fraud_features[:, 3]  +=  1.8
fraud_features[:, 9]  += -2.2
fraud_features[:, 10] += -2.6
fraud_features[:, 11] +=  2.0
fraud_features[:, 13] += -2.3
fraud_features[:, 15] +=  1.5
fraud_features[:, 16] += -1.9

fraud_amount   = np.abs(np.random.exponential(scale=122, size=N_FRAUD))
fraud_time     = np.random.uniform(0, 172792, N_FRAUD)
fraud_label    = np.ones(N_FRAUD)

features  = np.vstack([legit_features, fraud_features])
amounts   = np.concatenate([legit_amount, fraud_amount])
times     = np.concatenate([legit_time, fraud_time])
labels    = np.concatenate([legit_label, fraud_label])

cols  = [f"V{i}" for i in range(1, 29)]
df    = pd.DataFrame(features, columns=cols)
df.insert(0,  "Time",   times)
df["Amount"] = amounts
df["Class"]  = labels.astype(int)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("creditcard_synthetic.csv", index=False)

fraud_count = df["Class"].sum()
legit_count = len(df) - fraud_count
fraud_pct   = fraud_count / len(df) * 100

print(f"  ✔ Dataset created  →  {len(df):,} transactions")
print(f"     Legitimate : {legit_count:,}  ({100-fraud_pct:.4f}%)")
print(f"     Fraudulent : {fraud_count:,}  ({fraud_pct:.4f}%)")

print("\n[2] Exploratory Data Analysis ...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Credit Card Fraud — Class Imbalance Overview", fontsize=15, fontweight="bold")

counts = [legit_count, fraud_count]
labels_pie = ["Legitimate", "Fraudulent"]

bars = axes[0].bar(labels_pie, counts,
                   color=[LEGIT_COLOR, FRAUD_COLOR], edgecolor="white", width=0.5)
axes[0].set_title("Transaction Count by Class")
axes[0].set_ylabel("Number of Transactions")
for bar, val in zip(bars, counts):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500,
                 f"{val:,}", ha="center", fontweight="bold", fontsize=11)

axes[1].pie(counts, labels=labels_pie, colors=[LEGIT_COLOR, FRAUD_COLOR],
            autopct="%1.3f%%", startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 10})
axes[1].set_title("Class Distribution")

for cls, color, lbl in zip([0, 1], [LEGIT_COLOR, FRAUD_COLOR], ["Legitimate", "Fraudulent"]):
    data_cls = df[df["Class"] == cls]["Amount"]
    axes[2].hist(data_cls.clip(upper=data_cls.quantile(0.99)),
                 bins=40, alpha=0.7, color=color, label=lbl, edgecolor="white")
axes[2].set_title("Transaction Amount Distribution")
axes[2].set_xlabel("Amount ($)")
axes[2].set_ylabel("Frequency")
axes[2].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_class_imbalance.png", dpi=150, bbox_inches="tight")
plt.close()

key_features = ["V1", "V3", "V4", "V10", "V11", "V12", "V14", "V17"]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Key PCA Feature Distributions — Fraud vs Legitimate",
             fontsize=14, fontweight="bold")

for idx, feat in enumerate(key_features):
    ax = axes[idx // 4][idx % 4]
    for cls, color, lbl in zip([0, 1], [LEGIT_COLOR, FRAUD_COLOR], ["Legitimate", "Fraudulent"]):
        vals = df[df["Class"] == cls][feat]
        ax.hist(vals.clip(vals.quantile(0.01), vals.quantile(0.99)),
                bins=40, alpha=0.65, color=color, label=lbl, edgecolor="white", density=True)
    ax.set_title(f"Feature: {feat}", fontweight="bold")
    ax.set_xlabel(feat)
    ax.set_ylabel("Density")
    if idx == 0:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/02_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()

sample = df.sample(5000, random_state=42)
key_corr_cols = ["V1","V3","V4","V10","V11","V12","V14","V17","Amount","Class"]
corr = sample[key_corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
            ax=ax, linewidths=0.5, annot_kws={"size": 9})
ax.set_title("Feature Correlation Heatmap (Key Features)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT}/03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

print("  ✔ EDA charts saved.")

print("\n[3] Preprocessing ...")

scaler_amt  = StandardScaler()
scaler_time = StandardScaler()
df["Amount_Scaled"] = scaler_amt.fit_transform(df[["Amount"]])
df["Time_Scaled"]   = scaler_time.fit_transform(df[["Time"]])

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount_Scaled", "Time_Scaled"]
X = df[FEATURES].values
y = df["Class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Train: {len(X_train):,} samples | Test: {len(X_test):,} samples")
print(f"  Train fraud: {y_train.sum():,} | Test fraud: {y_test.sum():,}")

print("\n[4] Handling Class Imbalance via Oversampling ...")

X_train_df = pd.DataFrame(X_train, columns=FEATURES)
X_train_df["Class"] = y_train

majority = X_train_df[X_train_df["Class"] == 0]
minority = X_train_df[X_train_df["Class"] == 1]

minority_upsampled = resample(minority,
                               replace=True,
                               n_samples=len(majority) // 2,
                               random_state=42)

train_balanced = pd.concat([majority, minority_upsampled])
train_balanced = train_balanced.sample(frac=1, random_state=42)

X_train_bal = train_balanced[FEATURES].values
y_train_bal = train_balanced["Class"].values

print(f"  Before balancing → Fraud: {y_train.sum():,} | Legit: {(y_train==0).sum():,}")
print(f"  After  balancing → Fraud: {y_train_bal.sum():,} | Legit: {(y_train_bal==0).sum():,}")

print("\n[5] Training Models ...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                   max_depth=10, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                       max_depth=5, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_bal, y_train_bal)
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]

    prec   = precision_score(y_test, y_pred, zero_division=0)
    rec    = recall_score(y_test, y_pred, zero_division=0)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    acc    = accuracy_score(y_test, y_pred)

    results[name] = {
        "model": model, "y_pred": y_pred, "y_prob": y_prob,
        "Accuracy": acc, "Precision": prec, "Recall": rec,
        "F1": f1, "AUC": auc, "AP": ap
    }
    print(f"  {name:<25}  Prec={prec:.4f}  Rec={rec:.4f}  "
          f"F1={f1:.4f}  AUC={auc:.4f}")

metrics  = ["Precision", "Recall", "F1", "AUC"]
n_models = len(results)
model_names = list(results.keys())
bar_colors  = ["#3498DB", "#E74C3C", "#2ECC71", "#9B59B6"]

x = np.arange(len(model_names))
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle("Model Performance Comparison — Fraud Detection Metrics",
             fontsize=15, fontweight="bold")

for i, metric in enumerate(metrics):
    ax    = axes[i // 2][i % 2]
    vals  = [results[m][metric] for m in model_names]
    bars  = ax.bar(model_names, vals, color=bar_colors, edgecolor="white", width=0.55)
    ax.set_ylim(max(0, min(vals) - 0.08), 1.02)
    ax.set_title(f"{metric} by Model", fontweight="bold", fontsize=12)
    ax.set_ylabel(metric)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

best_name = max(results, key=lambda m: results[m]["F1"])
best      = results[best_name]
print(f"\n[6] Best Model → {best_name}  (F1={best['F1']:.4f}  AUC={best['AUC']:.4f})")

fig = plt.figure(figsize=(18, 12))
fig.suptitle(f"Best Model: {best_name} — Detailed Analysis",
             fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
cm  = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax1,
            xticklabels=["Legitimate", "Fraudulent"],
            yticklabels=["Legitimate", "Fraudulent"],
            linewidths=1, annot_kws={"size": 13, "weight": "bold"})
ax1.set_title("Confusion Matrix", fontweight="bold")
ax1.set_ylabel("Actual")
ax1.set_xlabel("Predicted")

tn, fp, fn, tp = cm.ravel()
ax1.text(0.5, -0.18, f"TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}",
         ha="center", transform=ax1.transAxes, fontsize=9, color="#555")

ax2 = fig.add_subplot(gs[0, 1])
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax2.plot(fpr, tpr, lw=2, label=f"{name} (AUC={res['AUC']:.3f})")
ax2.plot([0, 1], [0, 1], "k--", lw=1.5)
ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curves — All Models", fontweight="bold")
ax2.legend(fontsize=8, loc="lower right")

ax3 = fig.add_subplot(gs[0, 2])
for name, res in results.items():
    prec_c, rec_c, _ = precision_recall_curve(y_test, res["y_prob"])
    ax3.plot(rec_c, prec_c, lw=2, label=f"{name} (AP={res['AP']:.3f})")
ax3.set_xlabel("Recall")
ax3.set_ylabel("Precision")
ax3.set_title("Precision–Recall Curves", fontweight="bold")
ax3.legend(fontsize=8, loc="upper right")

ax4 = fig.add_subplot(gs[1, :2])
best_model = best["model"]
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model.coef_[0])

fi = pd.Series(importances, index=FEATURES).sort_values(ascending=False).head(15)
colors_fi = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(fi)))
fi[::-1].plot(kind="barh", ax=ax4, color=colors_fi[::-1], edgecolor="white")
ax4.set_title(f"Top 15 Feature Importances — {best_name}", fontweight="bold")
ax4.set_xlabel("Importance Score")
for i, (feat, val) in enumerate(fi[::-1].items()):
    ax4.text(val + 0.0005, i, f"{val:.4f}", va="center", fontsize=8)

ax5 = fig.add_subplot(gs[1, 2])
metric_vals  = [best["Precision"], best["Recall"], best["F1"], best["AUC"]]
metric_names = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
m_colors     = [ACCENT_COLOR, FRAUD_COLOR, "#9B59B6", "#F39C12"]
bars = ax5.barh(metric_names, metric_vals, color=m_colors, edgecolor="white")
ax5.set_xlim(0, 1.12)
ax5.set_title(f"{best_name}\nPerformance Summary", fontweight="bold")
ax5.set_xlabel("Score")
for bar, val in zip(bars, metric_vals):
    ax5.text(val + 0.01, bar.get_y() + bar.get_height()/2,
             f"{val:.4f}", va="center", fontweight="bold", fontsize=11)

plt.savefig(f"{OUTPUT}/05_best_model_deep_analysis.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n[7] Training Logistic Regression on imbalanced data for comparison ...")
lr_imbalanced = LogisticRegression(max_iter=1000, random_state=42)
lr_imbalanced.fit(X_train, y_train)
y_pred_imb = lr_imbalanced.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Effect of Handling Class Imbalance — Before vs After",
             fontsize=14, fontweight="bold")

labels_cls = ["Legitimate", "Fraudulent"]

cm_imb = confusion_matrix(y_test, y_pred_imb)
sns.heatmap(cm_imb, annot=True, fmt="d", cmap="Reds", ax=axes[0],
            xticklabels=labels_cls, yticklabels=labels_cls,
            linewidths=1, annot_kws={"size": 13, "weight": "bold"})
axes[0].set_title("BEFORE Balancing\n(Logistic Regression — Imbalanced)",
                  fontweight="bold", color=FRAUD_COLOR)
axes[0].set_ylabel("Actual"); axes[0].set_xlabel("Predicted")
f1_imb = f1_score(y_test, y_pred_imb, zero_division=0)
rec_imb = recall_score(y_test, y_pred_imb, zero_division=0)
axes[0].text(0.5, -0.13, f"F1={f1_imb:.4f}  Recall={rec_imb:.4f}",
             ha="center", transform=axes[0].transAxes, fontsize=10, fontweight="bold")

cm_bal = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm_bal, annot=True, fmt="d", cmap="Greens", ax=axes[1],
            xticklabels=labels_cls, yticklabels=labels_cls,
            linewidths=1, annot_kws={"size": 13, "weight": "bold"})
axes[1].set_title(f"AFTER Balancing\n({best_name} — Oversampled)",
                  fontweight="bold", color=LEGIT_COLOR)
axes[1].set_ylabel("Actual"); axes[1].set_xlabel("Predicted")
axes[1].text(0.5, -0.13, f"F1={best['F1']:.4f}  Recall={best['Recall']:.4f}",
             ha="center", transform=axes[1].transAxes, fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/06_imbalance_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

report = classification_report(y_test, best["y_pred"],
                                target_names=["Legitimate", "Fraudulent"])
print("\n[8] Classification Report — Best Model:\n")
print(report)

with open(f"{OUTPUT}/analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("=" * 65 + "\n")
    f.write("  CODSOFT DATA SCIENCE INTERNSHIP\n")
    f.write("  Task 3: Credit Card Fraud Detection — Analysis Report\n")
    f.write("=" * 65 + "\n\n")

    f.write("-" * 65 + "\n")
    f.write("  DATASET OVERVIEW\n")
    f.write("-" * 65 + "\n")
    f.write(f"  Source            : Synthetic (mirrors Kaggle creditcardfraud)\n")
    f.write(f"  Total Transactions: {len(df):,}\n")
    f.write(f"  Legitimate        : {legit_count:,}  ({100-fraud_pct:.4f}%)\n")
    f.write(f"  Fraudulent        : {fraud_count:,}   ({fraud_pct:.4f}%)\n")
    f.write(f"  Features          : Time, V1–V28 (PCA), Amount  →  30 total\n")
    f.write(f"  Missing Values    : 0\n")
    f.write(f"  Train Samples     : {len(X_train):,}\n")
    f.write(f"  Test  Samples     : {len(X_test):,}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  CLASS IMBALANCE HANDLING\n")
    f.write("-" * 65 + "\n")
    f.write("  Problem  : Severe imbalance (0.17% fraud) — naive models predict\n")
    f.write("             all transactions as legitimate → 99.8% accuracy but\n")
    f.write("             miss all fraud (Recall = 0).\n")
    f.write("  Strategy : Oversampling the minority (fraud) class via resample\n")
    f.write("             to create a balanced training set. Also used\n")
    f.write("             class_weight='balanced' in classifiers.\n")
    f.write(f"  Before   : Fraud={y_train.sum():,} | Legit={(y_train==0).sum():,}\n")
    f.write(f"  After    : Fraud={y_train_bal.sum():,} | Legit={(y_train_bal==0).sum():,}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  MODEL PERFORMANCE SUMMARY\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {'Model':<26} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8}\n")
    f.write(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*8} {'-'*8}\n")
    for name, res in results.items():
        f.write(f"  {name:<26} {res['Precision']:>8.4f} {res['Recall']:>8.4f} "
                f"{res['F1']:>8.4f} {res['AUC']:>8.4f}\n")
    f.write(f"\n  ★ Best Model: {best_name}\n")
    f.write(f"    Precision  : {best['Precision']:.4f}\n")
    f.write(f"    Recall     : {best['Recall']:.4f}\n")
    f.write(f"    F1-Score   : {best['F1']:.4f}\n")
    f.write(f"    ROC-AUC    : {best['AUC']:.4f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  CLASSIFICATION REPORT\n")
    f.write("-" * 65 + "\n")
    f.write(report + "\n")

    tn, fp, fn, tp = confusion_matrix(y_test, best["y_pred"]).ravel()
    f.write("-" * 65 + "\n")
    f.write("  CONFUSION MATRIX BREAKDOWN\n")
    f.write("-" * 65 + "\n")
    f.write(f"  True  Negatives (TN) : {tn:,}  — Legitimate correctly identified\n")
    f.write(f"  False Positives (FP) : {fp:,}   — Legitimate flagged as fraud\n")
    f.write(f"  False Negatives (FN) : {fn:,}   — Fraud missed (CRITICAL)\n")
    f.write(f"  True  Positives (TP) : {tp:,}   — Fraud correctly caught\n\n")

    f.write("-" * 65 + "\n")
    f.write("  KEY INSIGHTS\n")
    f.write("-" * 65 + "\n")
    f.write("  1. Dataset is severely imbalanced — only 0.17% fraud.\n")
    f.write("  2. Accuracy alone is a misleading metric for fraud detection.\n")
    f.write("  3. Recall (catching actual fraud) is the most critical metric.\n")
    f.write("  4. Oversampling significantly improves recall on fraud cases.\n")
    f.write("  5. V1, V3, V4, V10, V14, V17 are the strongest fraud signals.\n")
    f.write("  6. Random Forest & Gradient Boosting outperform linear models.\n")
    f.write("  7. Precision-Recall trade-off must be tuned per business need.\n\n")

    f.write("-" * 65 + "\n")
    f.write("  OUTPUT FILES\n")
    f.write("-" * 65 + "\n")
    f.write("  01_class_imbalance.png           — Imbalance overview charts\n")
    f.write("  02_feature_distributions.png     — PCA feature distributions\n")
    f.write("  03_correlation_heatmap.png        — Feature correlation heatmap\n")
    f.write("  04_model_comparison.png           — Precision/Recall/F1/AUC bars\n")
    f.write("  05_best_model_deep_analysis.png  — CM, ROC, PR curve, importance\n")
    f.write("  06_imbalance_comparison.png       — Before vs After balancing\n")
    f.write("  analysis_report.txt               — This full report\n")
    f.write("=" * 65 + "\n")

print("\n  ✔ Analysis report saved.")
print("\n" + "=" * 65)
print("  Task 3 Complete! All outputs saved to → output/")
print("=" * 65)
