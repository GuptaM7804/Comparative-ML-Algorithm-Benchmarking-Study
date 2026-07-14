# smlx.py
# -*- coding: utf-8 -*-
"""
SMLX utilities: reusable blocks + 3 algorithms
---------------------------------------------------
Algorithms covered
 A) HOG + PCA + Logistic Regression
 B) HOG + PCA + SVM (kernel selectable: 'linear' or 'rbf')
 C) End-to-end EfficientNet (fine-tuning; light-weight, compliant template)

Shared protocol
 - Stratified nested cross-validation implemented from scratch
 - Metrics implemented from scratch: Accuracy, Macro-Precision/Recall/F1
 - Robustness evaluation via simple perturbations (optional for e2e path)
 - Seed control for reproducibility

Design goals
 - Keep the evaluation protocol identical across algorithms (fair comparison)
 - Minimize compute for the e2e path by tuning only one hyperparameter by default
 - Provide "FAST debug" preset for quick sanity checks (non-compliant by itself)

Author: You
"""

from __future__ import annotations

import os, glob, math, random, itertools
from typing import List, Tuple, Dict, Callable, Any, Iterable, Optional
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter

# ----------------------------
# 0) Reproducibility
# ----------------------------
def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy (and torch if available)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For speed we keep cudnn.benchmark True (not strictly deterministic).
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
    except Exception:
        pass

# ----------------------------
# 1) Data indexing (case-insensitive extensions)
# ----------------------------
def list_image_paths(data_root: str) -> Tuple[List[str], List[str]]:
    """
    Collect (path, label) from data_root/{train,validation,test}/*.

    Returns
    -------
    paths: list[str]
    labels: list[str]
    """
    splits = ["train", "validation", "test"]
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths, labels = [], []
    for sp in splits:
        split_dir = os.path.join(data_root, sp)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                fpath = os.path.join(cls_dir, fname)
                ext = os.path.splitext(fname)[1].lower()
                if os.path.isfile(fpath) and ext in valid_exts:
                    paths.append(fpath); labels.append(cls)
    if not paths:
        raise RuntimeError(
            f"No images found under {data_root}. "
            "Expected: train/validation/test/<class>/*.(jpg|jpeg|png|bmp|webp)"
        )
    return paths, labels

def build_label_map(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    classes = sorted(set(labels))
    l2i = {c: i for i, c in enumerate(classes)}
    i2l = {i: c for c, i in l2i.items()}
    return l2i, i2l

# ----------------------------
# 2) HOG features (grayscale)
# ----------------------------
def load_gray_img(path: str, resize_to: int = 224) -> np.ndarray:
    im = Image.open(path).convert("L")
    if resize_to is not None:
        im = im.resize((resize_to, resize_to), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 255.0)

def hog_one(img: np.ndarray, orientations: int = 9, pixels_per_cell: int = 8, cells_per_block: int = 2) -> np.ndarray:
    """Compute HOG from a grayscale image (values in [0,1])."""
    try:
        from skimage.feature import hog
    except Exception as e:
        raise ImportError("scikit-image is required for HOG; pip install scikit-image") from e
    feat = hog(
        img,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(cells_per_block, cells_per_block),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    )
    return feat.astype(np.float32)

def extract_hog_batch(paths: List[str], resize_to: int = 224,
                      orientations: int = 9, ppc: int = 8, cb: int = 2) -> np.ndarray:
    X = []
    for p in paths:
        im = load_gray_img(p, resize_to=resize_to)
        X.append(hog_one(im, orientations=orientations, pixels_per_cell=ppc, cells_per_block=cb))
    return np.vstack(X)

# ----------------------------
# 3) Standardizer
# ----------------------------
class Standardizer:
    def fit(self, X: np.ndarray) -> None:
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

# ----------------------------
# 4) Stratified K-fold (custom, from scratch)
# ----------------------------
def stratified_kfold(y: np.ndarray, k: int, seed: int = 42):
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    per_class_indices = {c: np.where(y == c)[0].tolist() for c in classes}
    for c in classes:
        rng.shuffle(per_class_indices[c])

    folds = [[] for _ in range(k)]
    for c in classes:
        idxs = per_class_indices[c]
        for i, idx in enumerate(idxs):
            folds[i % k].append(idx)

    splits = []
    all_idx = set(range(len(y)))
    for i in range(k):
        test_idx = np.array(sorted(folds[i]), dtype=int)
        train_idx = np.array(sorted(list(all_idx - set(test_idx))), dtype=int)
        splits.append((train_idx, test_idx))
    return splits

# ----------------------------
# 5) Metrics (from scratch)
# ----------------------------
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> np.ndarray:
    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def macro_precision(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> float:
    cm = confusion_matrix(y_true, y_pred, K)
    precs = []
    for c in range(K):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp
        precs.append(0.0 if (tp + fp) == 0 else tp / (tp + fp))
    return float(np.mean(precs))

def macro_recall(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> float:
    cm = confusion_matrix(y_true, y_pred, K)
    recs = []
    for c in range(K):
        tp = cm[c, c]; fn = cm[c, :].sum() - tp
        recs.append(0.0 if (tp + fn) == 0 else tp / (tp + fn))
    return float(np.mean(recs))

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return (y_true == y_pred).mean().item()

def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> float:
    cm = confusion_matrix(y_true, y_pred, K)
    f1s = []
    for c in range(K):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
        rec  = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
        f1   = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        f1s.append(f1)
    return float(np.mean(f1s))

# ----------------------------
# 6) Perturbations (robustness)
# ----------------------------
def occlude(img: Image.Image, ratio: float, seed: int = 0) -> Image.Image:
    rng = random.Random(seed)
    W, H = img.size
    area = W * H
    patch_area = int(area * ratio)
    side = int(max(1, math.sqrt(patch_area)))
    side = min(side, min(W, H))
    x0 = rng.randint(0, max(0, W - side))
    y0 = rng.randint(0, max(0, H - side))
    img2 = img.copy()
    for x in range(x0, x0 + side):
        for y in range(y0, y0 + side):
            img2.putpixel((x, y), 0)
    return img2

def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) * factor
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def add_gaussian_noise(img: Image.Image, std: float, seed: int = 0) -> Image.Image:
    rng = np.random.RandomState(seed)
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, std, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def occlude_any(img: Image.Image, ratio: float, seed: int = 0) -> Image.Image:
    rng = random.Random(seed)
    W, H = img.size
    area = W * H
    patch_area = int(area * ratio)
    side = int(max(1, math.sqrt(patch_area)))
    side = min(side, min(W, H))
    x0 = rng.randint(0, max(0, W - side))
    y0 = rng.randint(0, max(0, H - side))
    img2 = img.copy()
    fill = 0 if img2.mode == "L" else (0, 0, 0)
    for x in range(x0, x0 + side):
        for y in range(y0, y0 + side):
            img2.putpixel((x, y), fill)
    return img2

def perturb_and_hog(paths: List[str], resize_to: int, perturb: Dict[str, Any],
                    orientations: int = 9, ppc: int = 8, cb: int = 2) -> np.ndarray:
    feats = []
    for i, p in enumerate(paths):
        im = Image.open(p).convert("L").resize((resize_to, resize_to), Image.BILINEAR)
        if perturb["type"] == "occlude":
            im = occlude(im, ratio=perturb["ratio"], seed=perturb.get("seed", 0) + i)
        elif perturb["type"] == "brightness":
            im = adjust_brightness(im, factor=perturb["factor"])
        elif perturb["type"] == "noise":
            im = add_gaussian_noise(im, std=perturb["std"], seed=perturb.get("seed", 0) + i)
        elif perturb["type"] == "blur":
            im = gaussian_blur(im, radius=perturb["radius"])
        arr = np.asarray(im, dtype=np.float32) / 255.0
        feats.append(hog_one(arr, orientations=orientations, pixels_per_cell=ppc, cells_per_block=cb))
    return np.vstack(feats)

# ----------------------------
# 7) Grid utilities
# ----------------------------
def param_grid_iter(param_grid: Dict[str, Iterable[Any]]) -> Iterable[Dict[str, Any]]:
    keys = list(param_grid.keys())
    vals = [list(v) for v in param_grid.values()]
    for combo in itertools.product(*vals):
        yield {k: v for k, v in zip(keys, combo)}

# ----------------------------
# 8) Preprocessor (PCA + Standardizer)
# ----------------------------
def build_pca_std(prep_params: Dict[str, Any], seed: int = 42):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=prep_params["pca_dim"], svd_solver="auto", whiten=False, random_state=seed)
    scaler = Standardizer()
    return pca, scaler

# ----------------------------
# 9) Estimator factories (LR + SVM)
# ----------------------------
def build_logreg_clf(hparams: Dict[str, Any]):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(
        penalty="l2", C=hparams["C"],
        solver="lbfgs", max_iter=1000
    )

def build_svm_clf(hparams: Dict[str, Any]):
    kernel = hparams.get("kernel", "rbf")
    if kernel == "linear":
        from sklearn.svm import LinearSVC
        # Use dual=False when n_samples > n_features after PCA (often true here)
        return LinearSVC(C=hparams["C"], loss="squared_hinge", max_iter=20000, tol=1e-3, dual=False)
    elif kernel == "rbf":
        from sklearn.svm import SVC
        gamma = hparams.get("gamma", "scale")
        return SVC(C=hparams["C"], kernel="rbf", gamma=gamma)
    else:
        raise ValueError("kernel must be 'linear' or 'rbf'")

# convenient aliases if you want to pass them directly
def build_linear_svc(hp): 
    return build_svm_clf({**hp, "kernel": "linear"})
def build_rbf_svc(hp):
    return build_svm_clf({**hp, "kernel": "rbf"})

# ----------------------------
# 10) Inner-loop tuning (generic; scorer = macro-F1)
# ----------------------------
def inner_tune(
    X_tr: np.ndarray, y_tr: np.ndarray,
    k_inner: int, seed: int,
    preproc_builder: Callable[[Dict[str, Any], int], Tuple[Any, Any]],
    est_builder: Callable[[Dict[str, Any]], Any],
    param_grid: Dict[str, Iterable[Any]],
    K: int
) -> Tuple[Dict[str, Any], float]:
    splits = stratified_kfold(y_tr, k_inner, seed + 123)
    best_score, best_cfg = -1.0, None

    for cfg in param_grid_iter(param_grid):
        scores = []
        for (tr_idx, va_idx) in splits:
            X_tr_in, y_tr_in = X_tr[tr_idx], y_tr[tr_idx]
            X_va_in, y_va_in = X_tr[va_idx], y_tr[va_idx]

            pca, scaler = preproc_builder(cfg, seed)
            Z_tr = pca.fit_transform(X_tr_in)
            scaler.fit(Z_tr)
            Z_tr = scaler.transform(Z_tr)

            clf = est_builder(cfg)
            clf.fit(Z_tr, y_tr_in)

            Z_va = scaler.transform(pca.transform(X_va_in))
            y_pred = clf.predict(Z_va)
            scores.append(macro_f1(y_va_in, y_pred, K=K))

        avg = float(np.mean(scores))
        if avg > best_score:
            best_score, best_cfg = avg, dict(cfg)

    return best_cfg, best_score

# ----------------------------
# 11) Outer CV (HOG) + robustness (4 metrics)
# ----------------------------
def run_outer_cv_hog(
    data_root: str,
    k_outer: int = 10, k_inner: int = 3,
    seed: int = 42,
    resize_to: int = 224,
    orientations: int = 9, ppc: int = 8, cb: int = 2,
    preproc_builder: Callable[[Dict[str, Any], int], Tuple[Any, Any]] = build_pca_std,
    est_builder: Callable[[Dict[str, Any]], Any] = build_logreg_clf,
    param_grid: Dict[str, Iterable[Any]] | None = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """General HOG+PCA outer-CV runner (works for LR or SVM depending on est_builder)."""
    set_seed(seed)
    if param_grid is None:
        param_grid = {"pca_dim": [128, 256, 512], "C": [0.1, 1.0, 10.0]}

    paths, labels_str = list_image_paths(data_root)
    l2i, _ = build_label_map(labels_str)
    y_all = np.array([l2i[s] for s in labels_str], dtype=int)
    K = len(l2i)

    if verbose:
        print(f"Total images: {len(paths)}; classes: {K}")
        print("Extracting HOG (clean)...")

    X_all = []
    for p in paths:
        im = load_gray_img(p, resize_to=resize_to)
        X_all.append(hog_one(im, orientations=orientations, pixels_per_cell=ppc, cells_per_block=cb))
    X_all = np.vstack(X_all)

    outer_splits = stratified_kfold(y_all, k_outer, seed)
    outer_metrics = []
    robustness_records = defaultdict(list)

    perturb_grid = [
        {"type": "occlude",    "label": "occ_0.10", "ratio": 0.10, "seed": seed},
        {"type": "occlude",    "label": "occ_0.25", "ratio": 0.25, "seed": seed},
        {"type": "occlude",    "label": "occ_0.40", "ratio": 0.40, "seed": seed},
        {"type": "brightness", "label": "bright_0.7", "factor": 0.7},
        {"type": "brightness", "label": "bright_1.3", "factor": 1.3},
        {"type": "blur",       "label": "blur_r2", "radius": 2.0},
        {"type": "blur",       "label": "blur_r4", "radius": 4.0},
        {"type": "noise",      "label": "noise_10", "std": 10.0, "seed": seed},
        {"type": "noise",      "label": "noise_25", "std": 25.0, "seed": seed},
    ]

    for fold_id, (tr_idx, te_idx) in enumerate(outer_splits):
        if verbose:
            print(f"\n[Outer fold {fold_id + 1}/{k_outer}]")

        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_te, y_te = X_all[te_idx], y_all[te_idx]
        te_paths = [paths[i] for i in te_idx]

        best_cfg, best_score = inner_tune(
            X_tr=X_tr, y_tr=y_tr, k_inner=k_inner, seed=seed,
            preproc_builder=preproc_builder, est_builder=est_builder,
            param_grid=param_grid, K=K
        )
        if verbose:
            print("  Best inner config:", best_cfg, f"(macro-F1={best_score:.4f})")

        pca, scaler = preproc_builder(best_cfg, seed)
        Z_tr = pca.fit_transform(X_tr)
        scaler.fit(Z_tr)
        Z_tr = scaler.transform(Z_tr)

        clf = est_builder(best_cfg)
        clf.fit(Z_tr, y_tr)

        Z_te = scaler.transform(pca.transform(X_te))
        y_pred_clean = clf.predict(Z_te)
        acc_clean = accuracy(y_te, y_pred_clean)
        pre_clean = macro_precision(y_te, y_pred_clean, K)
        rec_clean = macro_recall(y_te, y_pred_clean, K)
        f1_clean  = macro_f1(y_te, y_pred_clean, K)
        outer_metrics.append({
            "acc": acc_clean,
            "macro_prec": pre_clean,
            "macro_recall": rec_clean,
            "macro_f1": f1_clean
        })
        if verbose:
            print(f"  Clean  : acc={acc_clean:.4f}, P={pre_clean:.4f}, R={rec_clean:.4f}, F1={f1_clean:.4f}")

        for cfg in perturb_grid:
            X_te_pert = perturb_and_hog(te_paths, resize_to=resize_to, perturb=cfg,
                                        orientations=orientations, ppc=ppc, cb=cb)
            Z_te_p = scaler.transform(pca.transform(X_te_pert))
            y_pred = clf.predict(Z_te_p)
            acc = accuracy(y_te, y_pred)
            pre = macro_precision(y_te, y_pred, K)
            rec = macro_recall(y_te, y_pred, K)
            f1  = macro_f1(y_te, y_pred, K)
            robustness_records[cfg["label"]].append({
                "acc": acc, "macro_prec": pre, "macro_recall": rec, "macro_f1": f1
            })
            if verbose:
                print(f"  {cfg['label']:>10}: acc={acc:.4f}, P={pre:.4f}, R={rec:.4f}, F1={f1:.4f}")

    def mean_std(vals):
        arr = np.array(vals, dtype=float)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return mu, sd

    accs = [m["acc"] for m in outer_metrics]
    pres = [m["macro_prec"] for m in outer_metrics]
    recs = [m["macro_recall"] for m in outer_metrics]
    f1s  = [m["macro_f1"] for m in outer_metrics]

    acc_mu, acc_sd = mean_std(accs)
    pre_mu, pre_sd = mean_std(pres)
    rec_mu, rec_sd = mean_std(recs)
    f1_mu,  f1_sd  = mean_std(f1s)

    if verbose:
        print("\n=== Overall (clean) ===")
        print(f"Accuracy  : {acc_mu:.4f} ± {acc_sd:.4f}")
        print(f"Macro-Prec: {pre_mu:.4f} ± {pre_sd:.4f}")
        print(f"Macro-Rec : {rec_mu:.4f} ± {rec_sd:.4f}")
        print(f"Macro-F1  : {f1_mu:.4f} ± {f1_sd:.4f}")
        print("\n=== Robustness (mean ± sd across outer folds) ===")
        for label, recs_list in robustness_records.items():
            amu, asd = mean_std([r['acc'] for r in recs_list])
            pmu, psd = mean_std([r['macro_prec'] for r in recs_list])
            rmu, rsd = mean_std([r['macro_recall'] for r in recs_list])
            fmu, fsd = mean_std([r['macro_f1'] for r in recs_list])
            print(f"{label:>10}: acc={amu:.4f}±{asd:.4f} | P={pmu:.4f}±{psd:.4f} | R={rmu:.4f}±{rsd:.4f} | F1={fmu:.4f}±{fsd:.4f}")

    return {
        "clean": {"acc_mu": acc_mu, "acc_sd": acc_sd,
                  "prec_mu": pre_mu, "prec_sd": pre_sd,
                  "rec_mu": rec_mu, "rec_sd": rec_sd,
                  "f1_mu": f1_mu, "f1_sd": f1_sd},
        "outer_metrics": outer_metrics,
        "robustness": robustness_records
    }

# Backward-compatible alias for earlier notebooks
def run_outer_cv(*args, **kwargs):
    """Alias of run_outer_cv_hog for backward compatibility with older notebooks."""
    return run_outer_cv_hog(*args, **kwargs)

# ============================================================================
# 12) End-to-end EfficientNet (e2e) with nested CV (minimal-compute)
# ============================================================================

def _pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _amp_handles(device):
    """
    Return (autocast_ctx_manager, GradScaler) that work across torch versions.
    """
    import torch
    use = (device.type == "cuda")
    if not use:
        from contextlib import nullcontext
        class _DummyScaler:
            def __init__(self): self.enabled = False
            def scale(self, x): return x
            def step(self, opt): opt.step()
            def update(self): pass
        return nullcontext(), _DummyScaler()
    # CUDA path
    try:
        # torch>=2.0
        autocast = torch.amp.autocast("cuda")
        scaler = torch.amp.GradScaler("cuda")
        return autocast, scaler
    except Exception:
        # fallback to torch.cuda.amp
        from torch.cuda.amp import autocast as autocast_cuda, GradScaler as GradScalerCuda
        return autocast_cuda(), GradScalerCuda()

def _effnet_train_transform(resize_to: int = 224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomResizedCrop(resize_to, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def _effnet_eval_transform(resize_to: int = 224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((resize_to, resize_to)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

class _ImageDatasetWithPerturb:
    def __init__(self, paths, labels_idx, indices, transform, perturb_fn: Optional[Callable[[Image.Image], Image.Image]] = None):
        self.paths = [paths[i] for i in indices]
        self.labels = np.array([labels_idx[i] for i in indices], dtype=np.int64)
        self.transform = transform
        self.perturb_fn = perturb_fn
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.perturb_fn is not None:
            img = self.perturb_fn(img)
        x = self.transform(img)
        y = int(self.labels[i])
        return x, y

def _build_effnet_classifier(num_classes: int, model_name: str = "efficientnet_b0",
                             pretrained: bool = True, dropout: float = 0.2,
                             unfreeze: str = "head", device=None):
    import torch
    from torch import nn
    from torchvision import models

    device = device or _pick_device()
    name = model_name.lower()
    if name == "efficientnet_b0":
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b0(weights=weights)
        except Exception:
            model = models.efficientnet_b0(pretrained=pretrained)
        feat_dim = 1280
    elif name == "efficientnet_b3":
        try:
            weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_b3(weights=weights)
        except Exception:
            model = models.efficientnet_b3(pretrained=pretrained)
        feat_dim = 1536
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    model.classifier = nn.Sequential(
        nn.Dropout(p=float(dropout), inplace=True),
        nn.Linear(feat_dim, num_classes)
    )

    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze policy
    if unfreeze == "head":
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif unfreeze == "last_stage":
        for p in model.features[-1].parameters():
            p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif unfreeze == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError("unfreeze must be in {'head','last_stage','full'}")

    model.to(device)
    return model, device

def _class_weights_from_labels(y: np.ndarray, K: int):
    counts = np.bincount(y, minlength=K).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    return weights

def _perturb_fn_builder(cfg: Dict[str, Any]) -> Callable[[Image.Image], Image.Image]:
    def adjust_brightness_rgb(img: Image.Image, factor: float) -> Image.Image:
        arr = np.asarray(img, dtype=np.float32) * factor
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    def add_gaussian_noise_rgb(img: Image.Image, std: float, seed: int = 0) -> Image.Image:
        rng = np.random.RandomState(seed)
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    def gaussian_blur_any(img: Image.Image, radius: float) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    t = cfg["type"]
    if t == "occlude":
        return lambda img: occlude_any(img, ratio=cfg["ratio"], seed=cfg.get("seed", 0))
    if t == "brightness":
        return lambda img: adjust_brightness_rgb(img, factor=cfg["factor"])
    if t == "noise":
        return lambda img: add_gaussian_noise_rgb(img, std=cfg["std"], seed=cfg.get("seed", 0))
    if t == "blur":
        return lambda img: gaussian_blur_any(img, radius=cfg["radius"])
    raise ValueError(f"Unknown perturb type: {t}")

def _train_one_split_effnet(paths, labels_idx, tr_idx, va_idx, K: int,
                            resize_to: int, model_name: str, pretrained: bool,
                            dropout: float, unfreeze: str,
                            lr: float, weight_decay: float,
                            batch_size: int, max_epochs: int, patience: int,
                            num_workers: int = 2, use_amp: bool = True):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    device = _pick_device()
    model, device = _build_effnet_classifier(K, model_name=model_name, pretrained=pretrained,
                                             dropout=dropout, unfreeze=unfreeze, device=device)

    train_ds = _ImageDatasetWithPerturb(paths, labels_idx, tr_idx, _effnet_train_transform(resize_to))
    val_ds   = _ImageDatasetWithPerturb(paths, labels_idx, va_idx, _effnet_eval_transform(resize_to))
    pin = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=max(batch_size,64), shuffle=False, num_workers=num_workers, pin_memory=pin)

    class_w = _class_weights_from_labels(np.array([labels_idx[i] for i in tr_idx], dtype=np.int64), K)
    class_w_t = torch.tensor(class_w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_w_t)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    autocast_ctx, scaler = _amp_handles(device)

    best_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=pin); yb = yb.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                logits = model(xb)
                loss = criterion(logits, yb)
            # scale/step works for both real/fake scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        # ---- validation ----
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=pin)
                logits = model(xb)
                pred = np.argmax(logits.detach().cpu().numpy(), axis=1).tolist()
                y_pred.extend(pred); y_true.extend(yb.numpy().tolist())

        y_true = np.array(y_true, dtype=int); y_pred = np.array(y_pred, dtype=int)
        f1 = macro_f1(y_true, y_pred, K)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return model, best_f1, best_state

def _predict_effnet(model, paths, labels_idx, te_idx, resize_to: int, batch_size: int, num_workers: int = 2):
    import torch
    from torch.utils.data import DataLoader
    device = next(iter(model.parameters())).device
    pin = (device.type == "cuda")
    ds = _ImageDatasetWithPerturb(paths, labels_idx, te_idx, _effnet_eval_transform(resize_to))
    dl = DataLoader(ds, batch_size=max(batch_size,64), shuffle=False, num_workers=num_workers, pin_memory=pin)
    preds = []
    with torch.no_grad():
        model.eval()
        for xb, _ in dl:
            xb = xb.to(device, non_blocking=pin)
            logits = model(xb)
            preds.extend(np.argmax(logits.detach().cpu().numpy(), axis=1).tolist())
    return np.array(preds, dtype=int)

def inner_tune_effnet(
    paths: List[str], labels_str: List[str], y_all: np.ndarray,
    tr_idx: np.ndarray, k_inner: int, seed: int,
    resize_to: int,
    param_grid: Dict[str, Iterable[Any]],
    model_name: str = "efficientnet_b0",
    pretrained: bool = True,
    max_epochs: int = 8, patience: int = 2,
    num_workers: int = 2, use_amp: bool = True
) -> Tuple[Dict[str, Any], float]:
    set_seed(seed)
    l2i, _ = build_label_map(labels_str)
    K = len(l2i)

    y_tr_all = y_all[tr_idx]
    inner_splits = stratified_kfold(y_tr_all, k_inner, seed + 123)

    best_score, best_cfg = -1.0, None
    for cfg in param_grid_iter(param_grid):
        scores = []
        for (inner_tr_rel, inner_va_rel) in inner_splits:
            inner_tr = tr_idx[inner_tr_rel]
            inner_va = tr_idx[inner_va_rel]
            model, f1, _ = _train_one_split_effnet(
                paths, [l2i[s] for s in labels_str], inner_tr, inner_va, K,
                resize_to=resize_to, model_name=model_name, pretrained=pretrained,
                dropout=float(cfg.get("dropout", 0.2)),
                unfreeze=str(cfg.get("unfreeze", "head")),
                lr=float(cfg.get("lr", 3e-4)),
                weight_decay=float(cfg.get("weight_decay", 1e-4)),
                batch_size=int(cfg.get("batch_size", 64)),
                max_epochs=max_epochs, patience=patience,
                num_workers=num_workers, use_amp=use_amp
            )
            scores.append(f1)
            try:
                import torch
                del model
                torch.cuda.empty_cache()
            except Exception:
                pass
        avg = float(np.mean(scores))
        if avg > best_score:
            best_score, best_cfg = avg, dict(cfg)
    return best_cfg, best_score

def run_outer_cv_effnet_e2e(
    data_root: str,
    k_outer: int = 10, k_inner: int = 3,
    seed: int = 42,
    resize_to: int = 224,
    model_name: str = "efficientnet_b0",
    pretrained: bool = True,
    max_epochs: int = 8, patience: int = 2,
    num_workers: int = 2, use_amp: bool = True,
    param_grid: Optional[Dict[str, Iterable[Any]]] = None,
    evaluate_robustness: bool = False,    # off by default to save time
    verbose: bool = True
) -> Dict[str, Any]:
    """
    End-to-end EfficientNet classifier with nested CV (minimal-compute design).
    Default param_grid tunes ONLY 'lr' with 3 values; other knobs are fixed.
    """
    set_seed(seed)

    if param_grid is None:
        param_grid = {
            "lr": [1e-4, 3e-4, 1e-3],
            "unfreeze": ["head"],
            "dropout": [0.2],
            "batch_size": [48],
            "weight_decay": [1e-4],
        }

    paths, labels_str = list_image_paths(data_root)
    l2i, _ = build_label_map(labels_str)
    y_all = np.array([l2i[s] for s in labels_str], dtype=int)
    K = len(l2i)

    if verbose:
        print(f"Total images: {len(paths)}; classes: {K}")
        print(f"Outer folds: {k_outer}, Inner folds: {k_inner}")
        print("Param grid sizes:", {k: len(v) for k, v in param_grid.items()})

    outer_splits = stratified_kfold(y_all, k_outer, seed)
    outer_metrics = []
    robustness_records = defaultdict(list)

    # perturbation configs for optional robustness
    perturb_grid = [
        {"type": "occlude",    "label": "occ_0.10", "ratio": 0.10, "seed": seed},
        {"type": "occlude",    "label": "occ_0.25", "ratio": 0.25, "seed": seed},
        {"type": "occlude",    "label": "occ_0.40", "ratio": 0.40, "seed": seed},
        {"type": "brightness", "label": "bright_0.7", "factor": 0.7},
        {"type": "brightness", "label": "bright_1.3", "factor": 1.3},
        {"type": "blur",       "label": "blur_r2", "radius": 2.0},
        {"type": "blur",       "label": "blur_r4", "radius": 4.0},
        {"type": "noise",      "label": "noise_10", "std": 10.0, "seed": seed},
        {"type": "noise",      "label": "noise_25", "std": 25.0, "seed": seed},
    ]

    for fold_id, (tr_idx, te_idx) in enumerate(outer_splits):
        if verbose:
            print(f"\n[Outer fold {fold_id + 1}/{k_outer}]")

        # inner tuning on outer-train
        best_cfg, best_score = inner_tune_effnet(
            paths, labels_str, y_all, tr_idx, k_inner, seed,
            resize_to, param_grid, model_name, pretrained,
            max_epochs, patience, num_workers, use_amp
        )
        if verbose:
            print("  Best inner config:", best_cfg, f"(val macro-F1={best_score:.4f})")

        # refit on outer-train with a small holdout for early stopping
        rng = np.random.RandomState(seed + 202)
        perm = rng.permutation(tr_idx)
        split = int(0.9 * len(perm))
        tr2_idx, va2_idx = perm[:split], perm[split:] if split < len(perm) else (perm, perm[:0])

        model, _, _ = _train_one_split_effnet(
            paths, [l2i[s] for s in labels_str], tr2_idx, va2_idx, K,
            resize_to=resize_to, model_name=model_name, pretrained=pretrained,
            dropout=float(best_cfg.get("dropout", 0.2)),
            unfreeze=str(best_cfg.get("unfreeze", "head")),
            lr=float(best_cfg.get("lr", 3e-4)),
            weight_decay=float(best_cfg.get("weight_decay", 1e-4)),
            batch_size=int(best_cfg.get("batch_size", 64)),
            max_epochs=max_epochs, patience=patience,
            num_workers=num_workers, use_amp=use_amp
        )

        # evaluate on clean outer-test
        y_te = y_all[te_idx]
        y_pred_clean = _predict_effnet(model, paths, [l2i[s] for s in labels_str], te_idx,
                                       resize_to=resize_to, batch_size=int(best_cfg.get("batch_size", 64)))
        acc_clean = accuracy(y_te, y_pred_clean)
        pre_clean = macro_precision(y_te, y_pred_clean, K)
        rec_clean = macro_recall(y_te, y_pred_clean, K)
        f1_clean  = macro_f1(y_te, y_pred_clean, K)
        outer_metrics.append({
            "acc": acc_clean, "macro_prec": pre_clean, "macro_recall": rec_clean, "macro_f1": f1_clean
        })
        if verbose:
            print(f"  Clean  : acc={acc_clean:.4f}, P={pre_clean:.4f}, R={rec_clean:.4f}, F1={f1_clean:.4f}")

        if evaluate_robustness:
            # test-time robustness (evaluate only; no tuning)
            import torch
            device = next(iter(model.parameters())).device
            pin = (device.type == "cuda")
            from torch.utils.data import DataLoader
            for cfg in perturb_grid:
                perturb_fn = _perturb_fn_builder(cfg)
                ds = _ImageDatasetWithPerturb(paths, [l2i[s] for s in labels_str], te_idx,
                                              _effnet_eval_transform(resize_to), perturb_fn)
                dl = DataLoader(ds, batch_size=max(int(best_cfg.get("batch_size", 64)),64),
                                shuffle=False, num_workers=num_workers, pin_memory=pin)
                preds = []
                with torch.no_grad():
                    model.eval()
                    for xb, _ in dl:
                        xb = xb.to(device, non_blocking=pin)
                        logits = model(xb)
                        preds.extend(np.argmax(logits.detach().cpu().numpy(), axis=1).tolist())
                y_pred = np.array(preds, dtype=int)
                acc = accuracy(y_te, y_pred)
                pre = macro_precision(y_te, y_pred, K)
                rec = macro_recall(y_te, y_pred, K)
                f1  = macro_f1(y_te, y_pred, K)
                robustness_records[cfg["label"]].append({
                    "acc": acc, "macro_prec": pre, "macro_recall": rec, "macro_f1": f1
                })
                if verbose:
                    print(f"  {cfg['label']:>10}: acc={acc:.4f}, P={pre:.4f}, R={rec:.4f}, F1={f1:.4f}")

        try:
            import torch
            del model
            torch.cuda.empty_cache()
        except Exception:
            pass

    # aggregate across outer folds
    def mean_std(vals):
        arr = np.array(vals, dtype=float)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return mu, sd

    accs = [m["acc"] for m in outer_metrics]
    pres = [m["macro_prec"] for m in outer_metrics]
    recs = [m["macro_recall"] for m in outer_metrics]
    f1s  = [m["macro_f1"] for m in outer_metrics]
    acc_mu, acc_sd = mean_std(accs)
    pre_mu, pre_sd = mean_std(pres)
    rec_mu, rec_sd = mean_std(recs)
    f1_mu,  f1_sd  = mean_std(f1s)

    if verbose:
        print("\n=== Overall (clean) ===")
        print(f"Accuracy  : {acc_mu:.4f} ± {acc_sd:.4f}")
        print(f"Macro-Prec: {pre_mu:.4f} ± {pre_sd:.4f}")
        print(f"Macro-Rec : {rec_mu:.4f} ± {rec_sd:.4f}")
        print(f"Macro-F1  : {f1_mu:.4f} ± {f1_sd:.4f}")
        if evaluate_robustness:
            print("\n=== Robustness (mean ± sd across outer folds) ===")
            for label, recs_list in robustness_records.items():
                amu, asd = mean_std([r['acc'] for r in recs_list])
                pmu, psd = mean_std([r['macro_prec'] for r in recs_list])
                rmu, rsd = mean_std([r['macro_recall'] for r in recs_list])
                fmu, fsd = mean_std([r['macro_f1'] for r in recs_list])
                print(f"{label:>10}: acc={amu:.4f}±{asd:.4f} | P={pmu:.4f}±{psd:.4f} | R={rmu:.4f}±{rsd:.4f} | F1={fmu:.4f}±{fsd:.4f}")

    return {
        "clean": {"acc_mu": acc_mu, "acc_sd": acc_sd,
                  "prec_mu": pre_mu, "prec_sd": pre_sd,
                  "rec_mu": rec_mu, "rec_sd": rec_sd,
                  "f1_mu": f1_mu, "f1_sd": f1_sd},
        "outer_metrics": outer_metrics,
        "robustness": robustness_records
    }

# ----------------------------
# 13) Ready-to-use presets (exported)
# ----------------------------
# HOG baselines
HOG_LR_GRID   = {"pca_dim": [128, 256, 512], "C": [0.1, 1.0, 10.0]}
HOG_SVM_LINEAR_GRID = {"pca_dim": [128, 256, 512], "C": [0.01, 0.1, 1.0, 10.0], "kernel": ["linear"]}
HOG_SVM_RBF_GRID    = {"pca_dim": [128, 256, 512], "C": [0.1, 1.0, 10.0], "gamma": ["scale", 1e-3, 1e-4], "kernel": ["rbf"]}

# EfficientNet e2e (compliant minimal grid: tune only 'lr')
E2E_COMPLIANT_MINI = {
    "lr": [1e-4, 3e-4, 1e-3],  # the only tuned hyperparameter (3 values)
    "unfreeze": ["head"],
    "dropout": [0.2],
    "batch_size": [48],
    "weight_decay": [1e-4],
}

# EfficientNet e2e (FAST debug: non-compliant; for quick sanity checks only)
E2E_FAST_DEBUG = {
    "lr": [3e-4],
    "unfreeze": ["head"],
    "dropout": [0.2],
    "batch_size": [64],
    "weight_decay": [1e-4],
}

__all__ = [
    # reproducibility & IO
    "set_seed", "list_image_paths", "build_label_map",
    # features & preprocess
    "load_gray_img", "hog_one", "extract_hog_batch", "Standardizer", "build_pca_std",
    # CV & metrics & robustness
    "stratified_kfold", "confusion_matrix", "macro_precision", "macro_recall",
    "accuracy", "macro_f1", "occlude", "adjust_brightness", "add_gaussian_noise",
    "gaussian_blur", "occlude_any", "perturb_and_hog",
    # grid utils
    "param_grid_iter",
    # estimators
    "build_logreg_clf", "build_svm_clf", "build_linear_svc", "build_rbf_svc",
    # runners
    "run_outer_cv_hog", "run_outer_cv",
    "run_outer_cv_effnet_e2e",
    # presets
    "HOG_LR_GRID", "HOG_SVM_LINEAR_GRID", "HOG_SVM_RBF_GRID",
    "E2E_COMPLIANT_MINI", "E2E_FAST_DEBUG",
]
