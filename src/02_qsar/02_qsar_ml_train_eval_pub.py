#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_qsar_ml_train_eval_pub.py  (Production-grade, reproducible, tuned, + ANN + Gradient Boosting)

"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    matthews_corrcoef,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # Gradient Boosting classifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import joblib

# RDKit (required)
from rdkit import Chem
from rdkit.Chem import AllChem

# Optional boosters
_HAS_XGB = False
try:
    import xgboost as xgb  # type: ignore
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

# Optional other imports (CuML, etc.)
_HAS_CUML_RF = False
try:
    import cuml.ensemble as cu_ensemble  # type: ignore
    _HAS_CUML_RF = True
except Exception:
    _HAS_CUML_RF = False

# -----------------------------
# Styling (Times New Roman + Bold)
# -----------------------------
def apply_pub_style(font_family: str = "Times New Roman") -> None:
    mpl.rcParams["font.family"] = font_family
    mpl.rcParams["font.weight"] = "bold"
    mpl.rcParams["axes.titleweight"] = "bold"
    mpl.rcParams["axes.labelweight"] = "bold"
    mpl.rcParams["axes.titlesize"] = 18
    mpl.rcParams["axes.labelsize"] = 16
    mpl.rcParams["xtick.labelsize"] = 14
    mpl.rcParams["ytick.labelsize"] = 14
    mpl.rcParams["legend.fontsize"] = 13
    mpl.rcParams["axes.linewidth"] = 2.0
    mpl.rcParams["lines.linewidth"] = 2.2
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


def _bold_ticks(ax: plt.Axes, font_family: str) -> None:
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontfamily(font_family)
        lab.set_fontweight("bold")


def _save_svg(fig: plt.Figure, out_svg: Path) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Reproducibility helpers
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_cmd(cmd: List[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception:
        return ""


def environment_report() -> Dict[str, Any]:
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": _safe_cmd(["python", "-c", "import sklearn; print(sklearn.__version__)"]),
        "rdkit": _safe_cmd(["python", "-c", "import rdkit; print(rdkit.__version__)"]),
    }


# -----------------------------
# Fingerprints (Morgan)
# -----------------------------
def morgan_fp_array(smiles: str, radius: int, n_bits: int, use_chirality: bool) -> Optional[np.ndarray]:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits, useChirality=use_chirality)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def build_fingerprints(
    smiles_list: List[str],
    radius: int,
    n_bits: int,
    use_chirality: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    X = []
    valid = np.ones(len(smiles_list), dtype=bool)
    for i, smi in enumerate(smiles_list):
        arr = morgan_fp_array(smi, radius, n_bits, use_chirality)
        if arr is None:
            valid[i] = False
            arr = np.zeros((n_bits,), dtype=np.uint8)
        X.append(arr)
    return np.vstack(X).astype(np.float32), valid


# -----------------------------
# Models + Search Spaces
# -----------------------------
def make_models_and_spaces(seed: int) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    models: Dict[str, Any] = {}
    spaces: Dict[str, Dict[str, Any]] = {}

    # RF (CPU-based Random Forest)
    models["RF"] = RandomForestClassifier(
        random_state=seed,
        n_jobs=-1,  # Use all CPU cores
        class_weight="balanced",  # Optionally handle imbalanced classes
    )
    spaces["RF"] = {
        "n_estimators": [400, 600, 800, 1200, 1600],
        "max_depth": [None, 6, 10, 14, 18, 24],
        "min_samples_split": [2, 4, 8, 12],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8],
    }

    # LR (Logistic Regression with scaling)
    models["LR"] = Pipeline(
        steps=[("scaler", StandardScaler(with_mean=False)),
               ("clf", LogisticRegression(max_iter=5000, solver="liblinear", class_weight="balanced", random_state=seed))]
    )
    spaces["LR"] = {
        "clf__C": np.logspace(-4, 2, 40),
        "clf__penalty": ["l1", "l2"],
    }

    # ANN (MLPClassifier with scaling)
    models["ANN"] = Pipeline(
        steps=[("scaler", StandardScaler(with_mean=False)),
               ("clf", MLPClassifier(max_iter=500, early_stopping=True, random_state=seed))]
    )
    spaces["ANN"] = {
        "clf__hidden_layer_sizes": [(256,), (512,), (256, 128)],
        "clf__alpha": np.logspace(-6, -2, 30),
        "clf__learning_rate_init": np.logspace(-4, -2, 20),
        "clf__activation": ["relu", "tanh"],
        "clf__batch_size": [64, 128, 256],
    }

    # Gradient Boosting Classifier (CPU-based Gradient Boosting)
    models["GB"] = GradientBoostingClassifier(random_state=seed)
    spaces["GB"] = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    # XGB (Optional if you want Gradient Boosting)
    if _HAS_XGB:
        models["XGB"] = xgb.XGBClassifier(
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
        )
        spaces["XGB"] = {
            "n_estimators": [400, 800, 1200, 1600, 2000],
            "learning_rate": [0.01, 0.02, 0.03, 0.05],
            "max_depth": [3, 4, 5, 6, 8],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 2, 5, 10],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
        }

    return models, spaces


def predict_proba_safe(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        if p.ndim == 2 and p.shape[1] >= 2:
            return p[:, 1]
        return p.reshape(-1)
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        s = (s - s.min()) / (s.max() - s.min() + 1e-12)
        return s
    return model.predict(X).astype(float)


# -----------------------------
# Tuning + OOF
# -----------------------------
def tune_model(
    base_model: Any,
    param_space: Dict[str, Any],
    X_trval: np.ndarray,
    y_trval: np.ndarray,
    seed: int,
    cv_folds: int,
    tune_iter: int,
    n_jobs: int,
) -> Tuple[Any, pd.DataFrame]:
    """
    RandomizedSearchCV tuning on TRAIN+VAL only. Returns best estimator and full CV results table.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_space,
        n_iter=int(tune_iter),
        scoring="roc_auc",
        cv=cv,
        refit=True,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=0,
        return_train_score=True,
    )
    search.fit(X_trval, y_trval)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    return search.best_estimator_, results


def oof_predict_with_model(
    tuned_model: Any,
    X_trval: np.ndarray,
    y_trval: np.ndarray,
    seed: int,
    cv_folds: int,
) -> np.ndarray:
    """
    OOF predictions using tuned hyperparameters.
    We clone tuned_model per fold for clean fitting.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_trval), dtype=float)
    for tr_idx, va_idx in cv.split(X_trval, y_trval):
        mdl = clone(tuned_model)
        mdl.fit(X_trval[tr_idx], y_trval[tr_idx])
        oof[va_idx] = predict_proba_safe(mdl, X_trval[va_idx])
    return oof


# -----------------------------
# Plotting (Train OOF + Test, values in legend)
# -----------------------------
def plot_roc_pr_overlays(
    y_train: np.ndarray,
    oof: np.ndarray,
    y_test: np.ndarray,
    yhat_test: np.ndarray,
    model_name: str,
    fig_dir: Path,
    font_family: str,
) -> Dict[str, float]:
    auc_tr = float(roc_auc_score(y_train, oof))
    auc_te = float(roc_auc_score(y_test, yhat_test))
    ap_tr = float(average_precision_score(y_train, oof))
    ap_te = float(average_precision_score(y_test, yhat_test))

    # ROC
    fpr_tr, tpr_tr, _ = roc_curve(y_train, oof)
    fpr_te, tpr_te, _ = roc_curve(y_test, yhat_test)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot(fpr_tr, tpr_tr, label=f"Train (OOF) AUC={auc_tr:.3f}")
    ax.plot(fpr_te, tpr_te, linestyle="--", label=f"Test AUC={auc_te:.3f}")
    ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.6)
    ax.set_xlabel("False Positive Rate", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontfamily=font_family, fontweight="bold")
    ax.set_title(f"ROC – {model_name}", fontfamily=font_family, fontweight="bold")
    ax.legend(frameon=False, prop={"family": font_family, "weight": "bold"})
    _bold_ticks(ax, font_family)
    _save_svg(fig, fig_dir / f"roc_{model_name}.svg")

    # PR
    prec_tr, rec_tr, _ = precision_recall_curve(y_train, oof)
    prec_te, rec_te, _ = precision_recall_curve(y_test, yhat_test)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot(rec_tr, prec_tr, label=f"Train (OOF) AP={ap_tr:.3f}")
    ax.plot(rec_te, prec_te, linestyle="--", label=f"Test AP={ap_te:.3f}")
    ax.set_xlabel("Recall", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("Precision", fontfamily=font_family, fontweight="bold")
    ax.set_title(f"PR – {model_name}", fontfamily=font_family, fontweight="bold")
    ax.legend(frameon=False, prop={"family": font_family, "weight": "bold"})
    _bold_ticks(ax, font_family)
    _save_svg(fig, fig_dir / f"pr_{model_name}.svg")

    return {
        "AUC_train_oof": auc_tr,
        "AUC_test": auc_te,
        "AP_train_oof": ap_tr,
        "AP_test": ap_te,
    }

# -----------------------------
# Config
# -----------------------------
@dataclass
class RunConfig:
    out_root: str
    dedup_csv: str
    smiles_col: str
    label_col: str
    seeds: List[int]
    split_pattern: str
    radius: int
    n_bits: int
    use_chirality: bool
    cv_folds: int
    tune_iter: int
    tune_jobs: int
    font_family: str
    threshold_for_cm: float


# -----------------------------
# Core
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--dedup_csv", default=None)

    ap.add_argument("--smiles_col", default="canonical_smiles")
    ap.add_argument("--label_col", default="Active")

    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])

    ap.add_argument("--split_pattern", default="splits/scaffold_seed{seed}.csv")

    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_bits", type=int, default=2048)
    ap.add_argument("--use_chirality", action="store_true")

    ap.add_argument("--cv_folds", type=int, default=5)

    ap.add_argument("--tune_iter", type=int, default=25, help="RandomizedSearch iterations per model")
    ap.add_argument("--tune_jobs", type=int, default=-1, help="Parallel jobs for tuning (-1=all cores)")

    ap.add_argument("--font_family", default="Times New Roman")
    ap.add_argument("--threshold_for_cm", type=float, default=0.5)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    dedup_csv = Path(args.dedup_csv).resolve() if args.dedup_csv else (out_root / "data" / "03_dedup.csv")
    if not dedup_csv.exists():
        raise SystemExit(f"Missing clean file: {dedup_csv}")

    cfg = RunConfig(
        out_root=str(out_root),
        dedup_csv=str(dedup_csv),
        smiles_col=args.smiles_col,
        label_col=args.label_col,
        seeds=args.seeds,
        split_pattern=args.split_pattern,
        radius=args.radius,
        n_bits=args.n_bits,
        use_chirality=bool(args.use_chirality),
        cv_folds=args.cv_folds,
        tune_iter=args.tune_iter,
        tune_jobs=args.tune_jobs,
        font_family=args.font_family,
        threshold_for_cm=args.threshold_for_cm,
    )

    apply_pub_style(cfg.font_family)

    features_dir = out_root / "features"
    reports_dir = out_root / "reports"
    eval_pub_dir = out_root / "eval_pub"
    features_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_pub_dir.mkdir(parents=True, exist_ok=True)

    # Save environment + config + dataset hash
    with open(reports_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(environment_report(), f, indent=2)

    ds_hash = {"path": str(dedup_csv), "sha256": sha256_file(dedup_csv)}
    with open(reports_dir / "dataset_hash.json", "w", encoding="utf-8") as f:
        json.dump(ds_hash, f, indent=2)

    with open(reports_dir / "02_run_config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Load dataset
    df = pd.read_csv(dedup_csv)
    if cfg.smiles_col not in df.columns:
        raise SystemExit(f"SMILES column not found: {cfg.smiles_col}")
    if cfg.label_col not in df.columns:
        raise SystemExit(f"Label column not found: {cfg.label_col}")

    y_full = df[cfg.label_col].astype(int).values
    smiles = df[cfg.smiles_col].astype(str).tolist()

    # Build fingerprints once and cache
    X_full, valid = build_fingerprints(smiles, cfg.radius, cfg.n_bits, cfg.use_chirality)
    if not valid.all():
        # Must keep split alignment. Best practice: ensure 03_dedup.csv is RDKit-valid.
        raise SystemExit(
            "Found invalid SMILES during fingerprinting. "
            "Please ensure 03_dedup.csv contains only RDKit-valid SMILES before generating splits."
        )

    fp_cache = features_dir / f"morgan_r{cfg.radius}_b{cfg.n_bits}_chir{int(cfg.use_chirality)}.npz"
    np.savez_compressed(fp_cache, X=X_full, y=y_full)

    feature_config = {
        "type": "morgan",
        "radius": cfg.radius,
        "n_bits": cfg.n_bits,
        "use_chirality": cfg.use_chirality,
        "smiles_col": cfg.smiles_col,
        "label_col": cfg.label_col,
        "fp_cache": str(fp_cache),
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
    }
    with open(features_dir / "feature_config.json", "w", encoding="utf-8") as f:
        json.dump(feature_config, f, indent=2)

    seed_index = []

    for seed in cfg.seeds:
        seed_name = f"seed{seed}"
        split_csv = out_root / cfg.split_pattern.format(seed=seed)
        if not split_csv.exists():
            raise SystemExit(f"Missing split file for {seed_name}: {split_csv}")

        split_df = pd.read_csv(split_csv)
        if "split" not in split_df.columns:
            raise SystemExit(f"'split' column missing in: {split_csv}")
        if len(split_df) != len(df):
            raise SystemExit(
                f"Row mismatch: split file rows ({len(split_df)}) != 03_dedup.csv rows ({len(df)}). "
                "Do not modify dataset after generating splits."
            )

        split_labels = split_df["split"].astype(str).values
        idx_train = np.where(split_labels == "train")[0]
        idx_val = np.where(split_labels == "val")[0]
        idx_test = np.where(split_labels == "test")[0]
        if len(idx_train) == 0 or len(idx_test) == 0:
            raise SystemExit(f"Bad split in {split_csv}: empty train or test.")

        idx_trval = np.concatenate([idx_train, idx_val])

        X_trval, y_trval = X_full[idx_trval], y_full[idx_trval]
        X_test, y_test = X_full[idx_test], y_full[idx_test]

        # Output dirs
        seed_dir = eval_pub_dir / seed_name
        fig_dir = seed_dir / "figures"
        model_dir = seed_dir / "models"
        tune_dir = seed_dir / "tuning"
        seed_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        tune_dir.mkdir(parents=True, exist_ok=True)

        # Create models + spaces
        models, spaces = make_models_and_spaces(seed)

        metrics_rows = []
        best_params_all = {}

        for mname, base_model in models.items():
            # Hyperparameter tuning (train+val only)
            tuned_model, tune_table = tune_model(
                base_model=base_model,
                param_space=spaces[mname],
                X_trval=X_trval,
                y_trval=y_trval,
                seed=seed,
                cv_folds=cfg.cv_folds,
                tune_iter=cfg.tune_iter,
                n_jobs=cfg.tune_jobs,
            )

            tune_table.to_csv(tune_dir / f"{mname}_random_search_cv_results.csv", index=False)
            best_params_all[mname] = {
                "best_params": {key: str(val) for key, val in getattr(tuned_model, "get_params", lambda: {})().items()},
                "best_cv_rank_metric": "roc_auc",
                "best_cv_score": float(tune_table.iloc[0]["mean_test_score"]) if "mean_test_score" in tune_table.columns else None,
            }

            # OOF with tuned model
            oof = oof_predict_with_model(
                tuned_model=tuned_model,
                X_trval=X_trval,
                y_trval=y_trval,
                seed=seed,
                cv_folds=cfg.cv_folds,
            )

            # Final fit on all train+val; evaluate test
            final_model = clone(tuned_model)
            final_model.fit(X_trval, y_trval)
            yhat_test = predict_proba_safe(final_model, X_test)

            # Save model
            joblib.dump(final_model, model_dir / f"{mname}.joblib")

            # Save predictions
            pd.DataFrame({"y_true": y_trval, "y_oof": oof}).to_csv(
                seed_dir / f"predictions_{mname}_train_oof.csv", index=False
            )
            pd.DataFrame({"y_true": y_test, "y_pred": yhat_test}).to_csv(
                seed_dir / f"predictions_{mname}_test.csv", index=False
            )

            # Figures (SVG; Train+Test; values in legend)
            core = plot_roc_pr_overlays(
                y_train=y_trval,
                oof=oof,
                y_test=y_test,
                yhat_test=yhat_test,
                model_name=mname,
                fig_dir=fig_dir,
                font_family=cfg.font_family,
            )

            # Threshold metrics (completeness)
            thr = cfg.threshold_for_cm
            ylab = (yhat_test >= thr).astype(int)

            row = {
                "seed_name": seed_name,
                "seed": seed,
                "model": mname,
                "threshold_for_cm": thr,
                **core,
                "MCC_test": float(matthews_corrcoef(y_test, ylab)),
                "BalAcc_test": float(balanced_accuracy_score(y_test, ylab)),
                "ConfusionMatrix_test": confusion_matrix(y_test, ylab).tolist(),
                "n_trainval": int(len(y_trval)),
                "n_test": int(len(y_test)),
                "pos_trainval": int(np.sum(y_trval)),
                "pos_test": int(np.sum(y_test)),
                "split_csv": str(split_csv),
            }
            metrics_rows.append(row)

        # Save metrics + best params summary
        pd.DataFrame(metrics_rows).to_csv(seed_dir / "metrics_models.csv", index=False)
        with open(seed_dir / "best_params.json", "w", encoding="utf-8") as f:
            json.dump(best_params_all, f, indent=2)

        # Seed manifest (full reproducibility)
        seed_manifest = {
            "seed_name": seed_name,
            "seed": seed,
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "dedup_csv": str(dedup_csv),
            "dedup_sha256": ds_hash["sha256"],
            "split_csv": str(split_csv),
            "split_sha256": sha256_file(split_csv),
            "fingerprints_cache": str(fp_cache),
            "fingerprints_sha256": sha256_file(fp_cache),
            "feature_config": str(features_dir / "feature_config.json"),
            "models_trained": list(models.keys()),
            "tuning": {
                "method": "RandomizedSearchCV",
                "scoring": "roc_auc",
                "cv_folds": cfg.cv_folds,
                "n_iter": cfg.tune_iter,
                "n_jobs": cfg.tune_jobs,
                "search_spaces": {k: {kk: (str(vv)[:200] if not isinstance(vv, (list, tuple, np.ndarray)) else "list/array")
                                      for kk, vv in spaces[k].items()} for k in spaces},
            },
            "threshold_for_cm": cfg.threshold_for_cm,
            "figures_dir": str(fig_dir),
            "models_dir": str(model_dir),
            "tuning_dir": str(tune_dir),
        }
        with open(seed_dir / "run_manifest.json", "w", encoding="utf-8") as f:
            json.dump(seed_manifest, f, indent=2)

        seed_index.append({
            "seed_name": seed_name,
            "seed": seed,
            "seed_dir": str(seed_dir),
            "split_csv": str(split_csv),
            "n_models": len(models),
        })

    pd.DataFrame(seed_index).to_csv(reports_dir / "02_seed_index.csv", index=False)

    print("\nDONE: Script-02 tuned training completed (RF/LR/ANN + optional XGB/GB)")
    print(f"Root: {out_root}")
    print("Seeds:", cfg.seeds)
    print("Outputs: eval_pub/seed1, eval_pub/seed2, eval_pub/seed3\n")


if __name__ == "__main__":
    main()
