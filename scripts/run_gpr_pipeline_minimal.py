"""
run_gpr_pipeline.py
--------------------
Pipeline for Gaussian Process Regression (GPR) model evaluation used in:

"Optimized Gaussian Process Regression for Multimodal Spatio-Temporal
Prediction of Alzheimer’s Disease Progression."

This script:
✓ Loads the simulated dataset (1000 samples)
✓ Selects 3 core biomarkers (age, APOE4, hippocampus volume)
✓ Trains 4 GPR kernel variants
✓ Produces evaluation metrics, scatter plots, residual plots
✓ Generates SHAP interpretability plots

Output directory:
    results/
"""

import os
import numpy as np
import pandas as pd

# ===== Matplotlib backend (safe for Windows / IDLE) =====
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

# SHAP fix for numpy >= 2.0
if not hasattr(np, "float"): np.float = float
if not hasattr(np, "int"):   np.int   = int
import shap

# =========================================================
# Configuration
# =========================================================
np.random.seed(42)
DATA_PATH = "../dataset/simulated_alzheimers_dataset_n1000.csv"
OUT_DIR = "../results"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# Load dataset
# =========================================================
df = pd.read_csv(DATA_PATH)

# Select only biomarkers used in the paper
feature_names = ["age", "apoe4", "hippocampus_vol"]
X = df[feature_names].values
y = df["target_mmse"].values

# =========================================================
# Preprocess & split
# =========================================================
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

# Gaussian noise injection for robustness
sigma = 0.01
X_tr_aug = X_tr + np.random.normal(0, sigma, X_tr.shape)

# =========================================================
# Define GPR kernel variants
# =========================================================
noise_kernel = WhiteKernel(noise_level=1.0)

models = {
    "GPR Baseline": GaussianProcessRegressor(
        kernel=RBF(1.0) + noise_kernel,
        optimizer=None,
        normalize_y=True,
        random_state=42
    ),
    "GPR (RBF Kernel)": GaussianProcessRegressor(
        kernel=RBF(1.0) + noise_kernel,
        normalize_y=True,
        random_state=42
    ),
    "GPR (Matern Kernel)": GaussianProcessRegressor(
        kernel=Matern(length_scale=1.0, nu=1.5) + noise_kernel,
        normalize_y=True,
        random_state=42
    ),
    "GPR (Rational Quadratic)": GaussianProcessRegressor(
        kernel=RationalQuadratic(length_scale=1.0, alpha=1.0) + noise_kernel,
        normalize_y=True,
        random_state=42
    )
}

# Subsample training set for efficiency
sub_n = min(400, X_tr_aug.shape[0])
idx = np.random.choice(X_tr_aug.shape[0], size=sub_n, replace=False)
X_sub, y_sub = X_tr_aug[idx], y_tr[idx]

# =========================================================
# Train and predict
# =========================================================
preds = {}
for name, model in models.items():
    model.fit(X_sub, y_sub)
    preds[name] = model.predict(X_te)

# =========================================================
# Evaluation metrics
# =========================================================
def metrics(y_true, y_pred):
    return (
        float(np.sqrt(mean_squared_error(y_true, y_pred))),
        float(mean_absolute_error(y_true, y_pred)),
        float(r2_score(y_true, y_pred)),
    )

rows = []
for name in models.keys():
    rmse, mae, r2 = metrics(y_te, preds[name])
    rows.append([name, rmse, mae, r2])

table = pd.DataFrame(rows, columns=["Model", "RMSE", "MAE", "R²"])
table.to_csv(os.path.join(OUT_DIR, "gpr_metrics.csv"), index=False)
print("\n=== Evaluation Metrics ===\n", table.to_string(index=False))

# =========================================================
# Scatter plots
# =========================================================
def save_scatter(y_true, y_pred, title, filename):
    plt.figure(figsize=(6, 6))
    lo, hi = float(y_true.min()), float(y_true.max())
    plt.scatter(y_true, y_pred, alpha=0.7)
    plt.plot([lo, hi], [lo, hi], 'k-', lw=1)
    plt.xlabel("Actual MMSE"); plt.ylabel("Predicted MMSE")
    plt.title(title); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=300)
    plt.close()

for name in models.keys():
    fname = f"scatter_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"
    save_scatter(y_te, preds[name], f"Actual vs Predicted - {name}", fname)

# =========================================================
# Residual plots
# =========================================================
plt.figure(figsize=(8, 6))
for name in models.keys():
    resid = y_te - preds[name]
    plt.hist(resid, bins=25, alpha=0.5, label=name)
plt.title("Residual Distributions - GPR Variants")
plt.xlabel("Residual"); plt.ylabel("Frequency")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "residual_hist.png"), dpi=300)
plt.close()

# =========================================================
# SHAP Interpretability
# =========================================================
best_idx = table["RMSE"].idxmin()
best_name = table.loc[best_idx, "Model"]
best_model = models[best_name]

print(f"\nBest Model: {best_name}")

perm = permutation_importance(best_model, X_te, y_te, n_repeats=10, random_state=42)
pd.DataFrame({
    "feature": feature_names,
    "importance": perm.importances_mean
}).to_csv(os.path.join(OUT_DIR, "permutation_importance.csv"), index=False)

# SHAP KernelExplainer
try:
    bg_idx = np.random.choice(X_sub.shape[0], size=min(30, X_sub.shape[0]), replace=False)
    te_idx = np.random.choice(X_te.shape[0], size=min(40, X_te.shape[0]), replace=False)

    X_bg = X_sub[bg_idx]
    X_small = X_te[te_idx]

    explainer = shap.KernelExplainer(best_model.predict, X_bg)
    shap_values = explainer.shap_values(X_small, nsamples=80)

    # Summary dot
    plt.figure()
    shap.summary_plot(shap_values, X_small, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=300)
    plt.close()

    # Summary bar
    plt.figure()
    shap.summary_plot(shap_values, X_small, feature_names=feature_names, plot_type="bar", show=False)
    plt.savefig(os.path.join(OUT_DIR, "shap_summary_bar.png"), dpi=300)
    plt.close()

except Exception as e:
    print("SHAP skipped:", e)
