# Comparative ML Algorithm Benchmarking Study: Vegetable Image Classification Under Common Corruptions

**Course:** Statistical Machine Learning — University of Melbourne  
**Team:** Sixiao Zhu, Haochen Wang, Manav Gupta

## Overview

This project benchmarks three image classifiers of increasing complexity against four types of real-world image corruptions — occlusion, brightness shifts, blur, and Gaussian noise — across a 15-class vegetable dataset (21,000 images). The goal is to identify which model architecture offers the best trade-off between clean accuracy, robustness, and computational cost.

**Models compared:**
- HOG + PCA + Logistic Regression (lightweight baseline)
- HOG + PCA + SVM with RBF kernel (mid-complexity baseline)
- Fine-tuned EfficientNet-B0 end-to-end (deep learning, post-2015 SOTA)

## Key Results

### Clean Performance

| Model | Accuracy | Macro-F1 |
|---|---|---|
| HOG + PCA + LR | 0.9320 ± 0.0138 | 0.8042 ± 0.0657 |
| HOG + PCA + SVM | 0.9630 ± 0.0167 | 0.8471 ± 0.0784 |
| EfficientNet-B0 | **0.9846 ± 0.0082** | **0.9560 ± 0.0278** |

### Robustness Under Corruption (Accuracy)

| Corruption | HOG + LR | HOG + SVM | EfficientNet-B0 |
|---|---|---|---|
| Occlusion 40% | 0.1233 | 0.1232 | **0.8715** |
| Blur radius=4 | 0.1928 | 0.2894 | **0.4498** |
| Noise σ=25 | 0.1247 | 0.1263 | **0.8042** |
| Brightness ×0.7 | 0.8025 | 0.8329 | **0.9412** |

**Key finding:** EfficientNet-B0 retained 87–96% accuracy under heavy occlusion and noise where HOG-based pipelines collapsed to 12–57%. Blur was the most damaging corruption across all three models. Brightness had the least impact, suggesting normalization largely handles lighting variation.

## Evaluation Protocol

All evaluation is implemented from scratch — no sklearn CV wrappers used:

- **Nested cross-validation:** outer k=10, inner k=3 (macro-F1 scoring for hyperparameter selection)
- **Four metrics from scratch:** Accuracy, Macro-Precision, Macro-Recall, Macro-F1
- **Robustness protocol:** corruptions applied only to held-out outer test folds — no leakage into training or tuning

## Repository Structure

```
├── SML_Project_main.ipynb   # Top-level notebook: runs all models and reports results
├── smlx.py                  # Core library: HOG pipeline, nested CV, metrics, EfficientNet runner, perturbations
├── SML_Project_report.pdf   # Full written report with analysis and discussion
└── README.md
```

## Dataset

Uses the public [Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) from Kaggle.

After downloading, unzip into:
```
<DATA_ROOT>/
  train/<class>/
  validation/<class>/
  test/<class>/
```

Then set `DATA_ROOT` at the top of `SML_Project_main.ipynb`.

## Setup

```bash
pip install numpy scikit-image scikit-learn torch torchvision Pillow
```

GPU optional but recommended for EfficientNet (AMP mixed precision enabled automatically on CUDA).

## Quick Start

```python
# HOG + Logistic Regression
from smlx import run_outer_cv_hog, build_logreg_clf, HOG_LR_GRID
summary_lr = run_outer_cv_hog(data_root=DATA_ROOT, k_outer=10, k_inner=3, seed=42,
                               est_builder=build_logreg_clf, param_grid=HOG_LR_GRID, verbose=True)

# HOG + SVM (RBF)
from smlx import run_outer_cv_hog, build_svm_clf, HOG_SVM_RBF_GRID
summary_svm = run_outer_cv_hog(data_root=DATA_ROOT, k_outer=10, k_inner=3, seed=42,
                                est_builder=build_svm_clf, param_grid=HOG_SVM_RBF_GRID, verbose=True)

# EfficientNet-B0
from smlx import run_outer_cv_effnet_e2e, E2E_COMPLIANT_MINI
summary_e2e = run_outer_cv_effnet_e2e(data_root=DATA_ROOT, k_outer=10, k_inner=3, seed=42,
                                       model_name="efficientnet_b0", pretrained=True,
                                       evaluate_robustness=True, verbose=True)
```
