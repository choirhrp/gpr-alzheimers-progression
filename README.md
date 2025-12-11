# Gaussian Process Regression for Alzheimer's Disease Progression
This repository contains the open-source implementation of the experiments presented in the research paper:

**"Optimized Gaussian Process Regression for Multimodal Spatio-Temporal Prediction of Alzheimer’s Disease Progression."**

It includes:
- Simulated dataset (1,000 samples)
- Full GPR training pipeline
- Kernel comparison (RBF, Matern, Rational Quadratic)
- Residual and scatter plots
- SHAP interpretability analysis
- Reproducible metrics table

## Repository Structure
```
├── dataset/
│   └── simulated_alzheimers_dataset_n1000.csv
│
├── scripts/
│   ├── create_dataset.py
│   └── run_gpr_pipeline_minimal.py
│
├── results/
│   ├── gpr_metrics.csv
│   ├── permutation_importance.csv
│   ├── residual_hist.png
│   ├── scatter_gpr_baseline.png
│   ├── scatter_gpr_rbf_kernel.png
│   ├── scatter_gpr_matern_kernel.png
│   ├── scatter_gpr_rational_quadratic.png
│   ├── shap_summary.png
│   └── shap_summary_bar.png
│
└── README.md
```

## Description of Files

### `create_dataset.py`
Generates a simulated Alzheimer's dataset (`n = 1000`) following probabilistic distributions inspired by ADNI and OASIS cohorts.  
Output: `dataset/simulated_alzheimers_dataset_n1000.csv`

### `run_gpr_pipeline_minimal.py`
Runs the complete GPR workflow:
- MinMax scaling
- Training four GPR variants
- Evaluation (RMSE, MAE, R²)
- Scatter and residual plots
- Permutation importance
- SHAP summary and bar plots

Outputs are saved to the `results/` directory.

## How to Run

### 1. Install Dependencies
```
pip install numpy pandas matplotlib scikit-learn shap
```

### 2. Generate Dataset (optional)
```
python scripts/create_dataset.py
```

### 3. Run GPR Pipeline
```
python scripts/run_gpr_pipeline_minimal.py
```

## Outputs Generated

### Tables
- `gpr_metrics.csv`
- `permutation_importance.csv`

### Plots
- Scatter plots for all GPR variants
- Residual distribution histogram
- SHAP summary plot
- SHAP feature-importance bar plot

## Dependencies
- Python >= 3.8
- numpy
- pandas
- matplotlib
- scikit-learn
- shap

## Citation
If you use this repository, please cite:

*Optimized Gaussian Process Regression for Multimodal Spatio-Temporal Prediction of Alzheimer’s Disease Progression.*

## Contact
(Muhammad Khoiruddin Harahap | choir.harahap@yahoo.com )
