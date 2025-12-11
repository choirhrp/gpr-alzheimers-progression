"""
createDataset.py
-----------------
Simulated Dataset Construction for Alzheimer's Disease Progression
------------------------------------------------------------------

This script generates a synthetic multimodal dataset of 1000 samples to
replicate Alzheimer's disease progression patterns described in the ETASR paper:

"Optimized Gaussian Process Regression for Multimodal Spatio-Temporal Prediction
of Alzheimer’s Disease Progression."

Features are derived from statistical distributions observed in ADNI and
OASIS cohorts. Gaussian noise injection and spatio-temporal shrinkage rules
are applied to enhance biological realism.

Output:
    dataset/simulated_alzheimers_dataset_n1000.csv
"""

import os
import numpy as np
import pandas as pd

# ============================================================
# 1. Set seed for reproducibility
# ============================================================
np.random.seed(42)
N = 1000  # jumlah sampel akhir sesuai paper

# ============================================================
# 2. Generate Baseline Clinical & Imaging Features
# ============================================================

# Age distribution (older adults)
age = np.random.normal(loc=73.5, scale=6.8, size=N)

# APOE ε4 carrier status (0/1)
apoe4 = np.random.binomial(n=1, p=0.34, size=N)

# Baseline hippocampal volume (mm^3)
hippo_base = np.random.normal(loc=6200, scale=750, size=N)

# Total brain volume (TBV)
tbv = np.random.normal(loc=1_120_000, scale=90_000, size=N)

# White matter hyperintensity (WMH)
wmh = np.random.lognormal(mean=7.1, sigma=0.35, size=N)

# ============================================================
# 3. Spatio-Temporal Rules: Hippocampal Atrophy
# ============================================================
# Hippocampal atrophy increases with age & APOE4 status

hippo_shrink = (
    hippo_base
    - (age - 65) * 22              # age-related shrinkage
    - apoe4 * 180                  # APOE4 accelerates atrophy
    + np.random.normal(0, 120, N)  # biological noise
)

hippo_shrink = np.clip(hippo_shrink, 2500, 9000)

# ============================================================
# 4. Construct Cognitive Score (MMSE)
# ============================================================

mmse = (
    29.5
    - 0.085 * age
    - 2.8 * apoe4
    + 0.00055 * hippo_shrink
    + 0.000002 * tbv
    - 0.0018 * wmh
    + np.random.normal(0, 1.9, N)  # Gaussian cognitive noise
)

mmse = np.clip(mmse, 0, 30)

# ============================================================
# 5. Gaussian Noise Injection (OPTIONAL but included in paper)
# ============================================================
noise_level = 0.01

age_noisy  = age  + np.random.normal(0, noise_level * age.std(),  N)
hippo_noisy = hippo_shrink + np.random.normal(0, noise_level * hippo_shrink.std(), N)
tbv_noisy   = tbv   + np.random.normal(0, noise_level * tbv.std(), N)
wmh_noisy   = wmh   + np.random.normal(0, noise_level * wmh.std(), N)

# ============================================================
# 6. Build final DataFrame
# ============================================================

df = pd.DataFrame({
    "age": age_noisy.round(1),
    "apoe4": apoe4,
    "hippocampus_vol": hippo_noisy.round(0).astype(int),
    "tbv": tbv_noisy.round(0).astype(int),
    "wmh": wmh_noisy.round(2),
    "target_mmse": mmse.round(1)
})

# ============================================================
# 7. Save to dataset/ folder
# ============================================================

os.makedirs("dataset", exist_ok=True)
OUTPUT_PATH = "../dataset/simulated_alzheimers_dataset_n1000.csv"
df.to_csv(OUTPUT_PATH, index=False)

print(f"\nDataset successfully created!")
print(f"Location: {OUTPUT_PATH}")
print("\nPreview:")
print(df.head())
