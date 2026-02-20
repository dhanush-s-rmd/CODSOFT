
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score)

OUTPUT = "output"
os.makedirs(OUTPUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8F9FA",
    "font.family": "DejaVu Sans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.4, "grid.linestyle": "--"
})

COLORS = {"TV": "#E74C3C", "Radio": "#3498DB", "Newspaper": "#2ECC71",
          "Sales": "#9B59B6"}

print("=" * 65)
print("  CODSOFT INTERNSHIP — Task 2: Sales Prediction Using Python")
print("=" * 65)

df = pd.read_csv("advertising.csv")
print(f"\n[1] Dataset loaded  →  {df.shape[0]} rows, {df.shape[1]} columns\n")
print(df.head(10).to_string())
print("\nDataset Info:")
print(f"  Columns : {list(df.columns)}")
print(f"  Nulls   : {df.isnull().sum().sum()}")

print("\n[2] Exploratory Data Analysis ...")
print(df.describe().round(2).to_string())

fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle("Dataset Overview — Distributions & Boxplots", fontsize=16, fontweight="bold")

for i, col in enumerate(df.columns):
    color = list(COLORS.values())[i]
    axes[0][i].hist(df[col], bins=20, color=color, alpha=0.8, edgecolor="white")
    axes[0][i].set_title(f"{col} — Distribution", fontweight="bold")
    axes[0][i].set_xlabel(col)
    axes[0][i].set_ylabel("Frequency")
    axes[0][i].axvline(df[col].mean(), color="black", linestyle="--", linewidth=1.5,
                       label=f"Mean: {df[col].mean():.1f}")
    axes[0][i].legend(fontsize=8)

    bp = axes[1][i].boxplot(df[col], patch_artist=True,
                             boxprops=dict(facecolor=color, alpha=0.7),
                             medianprops=dict(color="black", linewidth=2))
    axes[1][i].set_title(f"{col} — Boxplot", fontweight="bold")
    axes[1][i].set_ylabel(col)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_data_distributions.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle("Advertising Spend vs Sales — Scatter Analysis", fontsize=15, fontweight="bold")

features = ["TV", "Radio", "Newspaper"]
for i, feat in enumerate(features):
    ax = axes[i]
    ax.scatter(df[feat], df["Sales"], color=COLORS[feat], alpha=0.6, edgecolors="white", s=60)
    z = np.polyfit(df[feat], df["Sales"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[feat].min(), df[feat].max(), 200)
    ax.plot(x_line, p(x_line), color="black", linewidth=2, linestyle="--", label="Trend")
    corr = df[feat].corr(df["Sales"])
    ax.set_title(f"{feat} vs Sales\n(r = {corr:.3f})", fontweight="bold")
    ax.set_xlabel(f"{feat} Ad Spend ($)")
    ax.set_ylabel("Sales (units)")
    ax.legend()

corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm",
            ax=axes[3], linewidths=1, cbar=True,
            annot_kws={"size": 11, "weight": "bold"})
axes[3].set_title("Feature Correlation\nHeatmap", fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/02_scatter_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Advertising Budget Analysis", fontsize=15, fontweight="bold")

total = df[["TV", "Radio", "Newspaper"]].sum()
axes[0].pie(total, labels=total.index, autopct="%1.1f%%",
            colors=[COLORS["TV"], COLORS["Radio"], COLORS["Newspaper"]],
            startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[0].set_title("Budget Distribution by Channel")

avg = df[["TV", "Radio", "Newspaper"]].mean()
bars = axes[1].bar(avg.index, avg.values,
                   color=[COLORS["TV"], COLORS["Radio"], COLORS["Newspaper"]],
                   edgecolor="white", width=0.5)
axes[1].set_title("Average Spend by Channel")
axes[1].set_ylabel("Average Spend ($)")
for bar in bars:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"${bar.get_height():.1f}", ha="center", fontweight="bold")

df["TotalSpend"] = df["TV"] + df["Radio"] + df["Newspaper"]
axes[2].scatter(df["TotalSpend"], df["Sales"], color="#9B59B6", alpha=0.6,
                edgecolors="white", s=70)
z = np.polyfit(df["TotalSpend"], df["Sales"], 1)
p = np.poly1d(z)
x_line = np.linspace(df["TotalSpend"].min(), df["TotalSpend"].max(), 200)
axes[2].plot(x_line, p(x_line), color="black", linewidth=2, linestyle="--")
corr_total = df["TotalSpend"].corr(df["Sales"])
axes[2].set_title(f"Total Spend vs Sales (r={corr_total:.3f})")
axes[2].set_xlabel("Total Ad Spend ($)")
axes[2].set_ylabel("Sales (units)")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/03_budget_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✔ EDA charts saved.")

print("\n[3] Preprocessing ...")

FEATURES = ["TV", "Radio", "Newspaper"]
X = df[FEATURES]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

print("\n[4] Training Models ...")

models = {
    "Linear Regression":      LinearRegression(),
    "Ridge Regression":       Ridge(alpha=1.0),
    "Lasso Regression":       Lasso(alpha=0.1),
    "Decision Tree":          DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest":          RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting":      GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
}

results = {}
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)
    cv_r2 = cross_val_score(model, scaler.transform(X), y, cv=cv, scoring="r2").mean()

    results[name] = {
        "model": model, "y_pred": y_pred,
        "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "CV_R2": cv_r2
    }
    print(f"  {name:<25} R²={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}  CV_R²={cv_r2:.4f}")

model_names = list(results.keys())
r2_scores  = [results[m]["R2"]    for m in model_names]
rmse_scores= [results[m]["RMSE"]  for m in model_names]
cv_scores  = [results[m]["CV_R2"] for m in model_names]

x = np.arange(len(model_names))
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")

bar_colors = ["#3498DB", "#2ECC71", "#E74C3C", "#F39C12", "#9B59B6", "#1ABC9C"]
bars = axes[0].bar(model_names, r2_scores, color=bar_colors, edgecolor="white", width=0.6)
axes[0].set_ylim(0.8, 1.0)
axes[0].set_title("R² Score by Model", fontweight="bold")
axes[0].set_ylabel("R² Score")
axes[0].set_xticklabels(model_names, rotation=20, ha="right")
for bar, score in zip(bars, r2_scores):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{score:.4f}", ha="center", fontsize=9, fontweight="bold")

bars2 = axes[1].bar(model_names, rmse_scores, color=bar_colors, edgecolor="white", width=0.6)
axes[1].set_title("RMSE by Model (lower = better)", fontweight="bold")
axes[1].set_ylabel("RMSE")
axes[1].set_xticklabels(model_names, rotation=20, ha="right")
for bar, score in zip(bars2, rmse_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{score:.3f}", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

best_name = max(results, key=lambda m: results[m]["R2"])
best = results[best_name]
y_pred_best = best["y_pred"]

print(f"\n[5] Best Model → {best_name}  (R²={best['R2']:.4f})")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(f"Best Model: {best_name} — Detailed Analysis", fontsize=15, fontweight="bold")

axes[0].scatter(y_test, y_pred_best, color="#3498DB", alpha=0.7, edgecolors="white", s=70)
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Fit")
axes[0].set_title("Actual vs Predicted Sales")
axes[0].set_xlabel("Actual Sales")
axes[0].set_ylabel("Predicted Sales")
axes[0].legend()
axes[0].text(0.05, 0.92, f"R² = {best['R2']:.4f}", transform=axes[0].transAxes,
             fontsize=12, fontweight="bold", color="#2C3E50")

residuals = y_test.values - y_pred_best
axes[1].scatter(y_pred_best, residuals, color="#E74C3C", alpha=0.7, edgecolors="white", s=70)
axes[1].axhline(y=0, color="black", linestyle="--", linewidth=2)
axes[1].set_title("Residual Plot")
axes[1].set_xlabel("Predicted Sales")
axes[1].set_ylabel("Residuals")

axes[2].hist(residuals, bins=20, color="#9B59B6", alpha=0.8, edgecolor="white")
axes[2].axvline(0, color="black", linestyle="--", linewidth=2)
axes[2].set_title("Residual Distribution")
axes[2].set_xlabel("Residual Value")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/05_best_model_analysis.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Feature Importance & Sales Forecasting", fontsize=15, fontweight="bold")

best_model = best["model"]
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model.coef_)

fi = pd.Series(importances, index=FEATURES).sort_values()
fi_colors = [COLORS.get(f, "#3498DB") for f in fi.index]
fi.plot(kind="barh", ax=axes[0], color=fi_colors, edgecolor="white")
axes[0].set_title("Feature Importance")
axes[0].set_xlabel("Importance Score")
for i, v in enumerate(fi):
    axes[0].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=10, fontweight="bold")

sorted_idx = np.argsort(y_test.values)
axes[1].plot(range(len(sorted_idx)), y_test.values[sorted_idx],
             "o-", color="#2C3E50", linewidth=2, markersize=4, label="Actual Sales")
axes[1].plot(range(len(sorted_idx)), y_pred_best[sorted_idx],
             "s--", color="#E74C3C", linewidth=2, markersize=4, label="Predicted Sales")
axes[1].set_title("Actual vs Predicted — Sorted View")
axes[1].set_xlabel("Sample Index (sorted by actual)")
axes[1].set_ylabel("Sales")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT}/06_feature_importance_forecast.png", dpi=150, bbox_inches="tight")
plt.close()

print("  ✔ All charts saved.")

print("\n[6] Sample Predictions using Best Model:")
scenarios = pd.DataFrame({
    "TV":        [230.1, 44.5, 17.2, 151.5, 100.0, 200.0, 50.0],
    "Radio":     [37.8,  39.3, 45.9,  41.3,  20.0,  40.0, 10.0],
    "Newspaper": [69.2,  45.1, 69.3,  58.5,  30.0,  20.0,  5.0]
})
scenarios_s = scaler.transform(scenarios)
preds = best_model.predict(scenarios_s)
scenarios["Predicted_Sales"] = preds.round(2)
print(scenarios.to_string(index=False))

with open(f"{OUTPUT}/analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("=" * 65 + "\n")
    f.write("  CODSOFT DATA SCIENCE INTERNSHIP\n")
    f.write("  Task 2: Sales Prediction Using Python — Analysis Report\n")
    f.write("=" * 65 + "\n\n")

    f.write("-" * 65 + "\n")
    f.write("  DATASET OVERVIEW\n")
    f.write("-" * 65 + "\n")
    f.write(f"  Rows              : {df.shape[0]}\n")
    f.write(f"  Columns           : {df.shape[1]} — TV, Radio, Newspaper, Sales\n")
    f.write(f"  Missing Values    : {df.isnull().sum().sum()}\n")
    f.write(f"  Training Samples  : {X_train.shape[0]}\n")
    f.write(f"  Testing  Samples  : {X_test.shape[0]}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  DESCRIPTIVE STATISTICS\n")
    f.write("-" * 65 + "\n")
    f.write(df.describe().round(2).to_string() + "\n\n")

    f.write("-" * 65 + "\n")
    f.write("  CORRELATION WITH SALES\n")
    f.write("-" * 65 + "\n")
    for feat in ["TV", "Radio", "Newspaper"]:
        corr = df[feat].corr(df["Sales"])
        f.write(f"  {feat:<12} → r = {corr:.4f}\n")
    f.write("\n")

    f.write("-" * 65 + "\n")
    f.write("  MODEL PERFORMANCE SUMMARY\n")
    f.write("-" * 65 + "\n")
    f.write(f"  {'Model':<26} {'R²':>8} {'RMSE':>8} {'MAE':>8} {'CV_R²':>8}\n")
    f.write(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*8} {'-'*8}\n")
    for name, res in results.items():
        f.write(f"  {name:<26} {res['R2']:>8.4f} {res['RMSE']:>8.4f} {res['MAE']:>8.4f} {res['CV_R2']:>8.4f}\n")
    f.write(f"\n  ★ Best Model: {best_name}\n")
    f.write(f"    R² Score   : {best['R2']:.4f}  ({best['R2']*100:.2f}% variance explained)\n")
    f.write(f"    RMSE       : {best['RMSE']:.4f}\n")
    f.write(f"    MAE        : {best['MAE']:.4f}\n")
    f.write(f"    CV R²      : {best['CV_R2']:.4f}\n\n")

    f.write("-" * 65 + "\n")
    f.write("  SAMPLE PREDICTIONS\n")
    f.write("-" * 65 + "\n")
    f.write(scenarios.to_string(index=False) + "\n\n")

    f.write("-" * 65 + "\n")
    f.write("  KEY INSIGHTS\n")
    f.write("-" * 65 + "\n")
    f.write("  1. TV advertising has the strongest correlation with sales.\n")
    f.write("  2. Radio has a moderate positive impact on sales.\n")
    f.write("  3. Newspaper shows the weakest correlation with sales.\n")
    f.write("  4. Businesses should prioritize TV & Radio for max ROI.\n")
    f.write(f"  5. {best_name} achieved the highest R² — best predictive power.\n")
    f.write("  6. Every $1 increase in TV ad spend yields measurable sales lift.\n")
    f.write("  7. Combined advertising across channels produces synergistic effects.\n\n")

    f.write("-" * 65 + "\n")
    f.write("  OUTPUT FILES\n")
    f.write("-" * 65 + "\n")
    f.write("  01_data_distributions.png         — Histograms & boxplots\n")
    f.write("  02_scatter_correlation.png         — Scatter plots & heatmap\n")
    f.write("  03_budget_analysis.png             — Budget breakdown charts\n")
    f.write("  04_model_comparison.png            — R² & RMSE comparison\n")
    f.write("  05_best_model_analysis.png         — Residuals & actual vs predicted\n")
    f.write("  06_feature_importance_forecast.png — Feature importance & forecast\n")
    f.write("  analysis_report.txt                — This report\n")
    f.write("=" * 65 + "\n")

print("\n  ✔ Analysis report saved.")
print("\n" + "=" * 65)
print("  Task 2 Complete! All outputs saved to → output/")
print("=" * 65)
