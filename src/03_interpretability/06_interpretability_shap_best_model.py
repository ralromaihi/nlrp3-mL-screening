#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_interpretability_shap_best_model.py - SHAP analysis

"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import joblib
import shap


def apply_pub_style(font_family: str = "Times New Roman") -> None:
    """Apply publication-ready styling with bold fonts"""
    mpl.rcParams.update({
        "font.family": font_family,
        "font.weight": "bold",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "axes.linewidth": 2.0,
        "lines.linewidth": 2.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white"
    })


def _bold_ticks(ax: plt.Axes, font_family: str) -> None:
    """Make tick labels bold"""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(font_family)
        label.set_fontweight("bold")


def _save_svg(fig: plt.Figure, out_svg: Path) -> None:
    """Save figure as SVG with tight bounding box"""
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved plot: {out_svg}")


def sha256_file(path: Path) -> str:
    """Calculate SHA256 hash of a file"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_cmd(cmd: List[str]) -> str:
    """Execute command safely and return output"""
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception:
        return ""


def environment_report() -> Dict[str, Any]:
    """Report environment for reproducibility"""
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": _safe_cmd(["python", "-c", "import numpy as np; print(np.__version__)"]),
        "pandas": _safe_cmd(["python", "-c", "import pandas as pd; print(pd.__version__)"]),
        "shap": _safe_cmd(["python", "-c", "import shap; print(shap.__version__)"]),
        "joblib": _safe_cmd(["python", "-c", "import joblib; print(joblib.__version__)"]),
        "matplotlib": _safe_cmd(["python", "-c", "import matplotlib; print(matplotlib.__version__)"]),
        "sklearn": _safe_cmd(["python", "-c", "import sklearn; print(sklearn.__version__)"]),
    }


def find_model_file(seed_dir: Path, model: str) -> Path:
    """Find model file using common naming patterns"""
    candidates = [
        seed_dir / f"model_{model}.joblib",
        seed_dir / f"model_{model}.pkl",
        seed_dir / "models" / f"{model}.joblib",
        seed_dir / "models" / f"{model}.pkl",
        seed_dir / f"{model}.joblib",
        seed_dir / f"{model}.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p

    # Fallback: search by suffix
    hits = list(seed_dir.rglob("*.joblib")) + list(seed_dir.rglob("*.pkl"))
    for p in hits:
        if model.lower() in p.name.lower():
            return p

    raise FileNotFoundError(f"Could not locate trained model file for {model} in {seed_dir}")


def load_model(path: Path):
    """Load model from file"""
    return joblib.load(path)


def choose_best_model(out_root: Path) -> str:
    """Select best model from Step-5 ranking"""
    rank_path = out_root / "reports" / "03_best_model_by_mean_auc.csv"
    if not rank_path.exists():
        raise SystemExit(f"Missing Step-5 ranking file: {rank_path}")
    
    df = pd.read_csv(rank_path)
    if "model" not in df.columns or df.empty:
        raise SystemExit(f"Bad ranking file (no 'model' column or empty): {rank_path}")
    
    best_model = str(df.iloc[0]["model"])
    print(f"[INFO] Automatically selected best model: {best_model}")
    return best_model


def pick_explainer(model, X_background: np.ndarray, model_kind: str) -> shap.Explainer:
    """Select appropriate SHAP explainer based on model type"""
    mk = model_kind.upper()
    
    # Tree models (fastest)
    if mk in {"RF", "XGB", "LGBM", "GBDT", "ET", "CATBOOST"}:
        # FIX: Removed unsupported check_additivity parameter
        return shap.TreeExplainer(model)
    
    # Linear models
    if mk in {"LR", "RIDGE", "LASSO", "ELASTICNET", "LINEAR", "SGD"}:
        return shap.LinearExplainer(model, X_background)
    
    # Neural networks
    if mk in {"ANN", "MLP", "NN", "DEEP"}:
        try:
            return shap.DeepExplainer(model, X_background)
        except:
            print(f"[WARN] DeepExplainer failed, falling back to KernelExplainer")
    
    # Default: KernelExplainer (slow but works for everything)
    def predict_fn(X):
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X)
            return p[:, 1] if p.ndim == 2 and p.shape[1] >= 2 else p.ravel()
        if hasattr(model, "decision_function"):
            return model.decision_function(X)
        return model.predict(X)
    
    return shap.KernelExplainer(predict_fn, X_background)


def shap_values_for_binary(explainer: shap.Explainer, X: np.ndarray) -> np.ndarray:
    """
    Extract SHAP values for binary classification (class 1).
    Handles multi-dimensional arrays from tree models.
    """
    sv = explainer.shap_values(X)
    
    # Handle numpy arrays with multiple dimensions (e.g., from tree models)
    if isinstance(sv, np.ndarray):
        if sv.ndim == 3 and sv.shape[-1] == 2:  # (n_samples, n_features, n_classes)
            return sv[:, :, 1]  # Take class 1
        elif sv.ndim == 2:  # (n_samples, n_features)
            return sv
        else:
            raise ValueError(f"Unexpected SHAP array shape: {sv.shape}")
    
    # Handle lists (older SHAP versions)
    if isinstance(sv, list):
        if len(sv) == 2:  # Binary classification
            return np.asarray(sv[1])  # Class 1
        return np.asarray(sv[0])
    
    # Handle SHAP Explanation objects
    if hasattr(sv, "values"):
        v = sv.values
        if v.ndim == 3 and v.shape[1] == 2:  # (n_samples, n_classes, n_features)
            return v[:, 1, :]  # Class 1
        elif v.ndim == 2:  # (n_samples, n_features)
            return v
        else:
            raise ValueError(f"Unexpected Explanation shape: {v.shape}")
    
    raise ValueError(f"Could not extract SHAP values from type: {type(sv)}")


def compute_importance(shap_vals: np.ndarray, feature_names: Optional[List[str]] = None, 
                      top_n: int = 20) -> pd.DataFrame:
    """Compute feature importance from SHAP values"""
    # Ensure 2D array (n_samples, n_features)
    if shap_vals.ndim != 2:
        raise ValueError(f"Expected 2D SHAP array, got {shap_vals.shape}. "
                        f"Use shap_values_for_binary() first to extract class-specific values.")
    
    imp = np.mean(np.abs(shap_vals), axis=0)
    
    if feature_names is None:
        feature_names = [f"F{i}" for i in range(len(imp))]
    
    # Ensure feature_names matches the number of features
    if len(feature_names) != len(imp):
        print(f"[WARN] Feature name mismatch: {len(feature_names)} names for {len(imp)} features")
        feature_names = [f"F{i}" for i in range(len(imp))]
    
    return pd.DataFrame({
        "feature": feature_names,
        "feature_index": np.arange(len(imp)),
        "mean_abs_shap": imp.astype(float),
    }).sort_values("mean_abs_shap", ascending=False).head(top_n)


def plot_shap_summary(shap_vals: np.ndarray, X: np.ndarray, out_svg: Path, 
                     font_family: str, max_display: int = 30,
                     feature_names: Optional[List[str]] = None) -> None:
    """Generate SHAP summary plot with feature names"""
    print(f"[INFO] Creating summary plot (top {max_display} features)...")
    plt.figure(figsize=(12, 8))
    
    if feature_names is None:
        feature_names = [f"F{i}" for i in range(X.shape[1])]
    
    # Ensure we have the right shape for SHAP
    if shap_vals.ndim != 2:
        raise ValueError(f"SHAP values must be 2D for plotting, got {shap_vals.shape}")
    
    shap.summary_plot(
        shap_vals, X,
        feature_names=feature_names,
        show=False,
        max_display=max_display,
        plot_type="dot",
        color_bar=True
    )
    
    fig = plt.gcf()
    
    # Bold all text elements
    for text in fig.findobj(plt.Text):
        text.set_fontfamily(font_family)
        text.set_fontweight("bold")
    
    # Bold ticks
    ax = plt.gca()
    _bold_ticks(ax, font_family)
    
    # Adjust colorbar if present
    if len(fig.axes) > 1:
        cbar = fig.axes[-1]
        cbar.set_ylabel("Feature Value", fontfamily=font_family, fontweight="bold", fontsize=14)
        for label in cbar.get_yticklabels():
            label.set_fontfamily(font_family)
            label.set_fontweight("bold")
    
    _save_svg(fig, out_svg)


def plot_shap_bar(imp_df: pd.DataFrame, out_svg: Path, font_family: str, 
                 topn: int = 20) -> None:
    """Generate SHAP bar plot with proper feature labels"""
    print(f"[INFO] Creating bar plot (top {topn} features)...")
    top = imp_df.head(topn).iloc[::-1]  # Reverse for horizontal display
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create horizontal bar plot
    bars = ax.barh(range(len(top)), top["mean_abs_shap"].values, 
                   color="#1f77b4", alpha=0.8)
    
    # Set labels
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values, fontfamily=font_family, fontweight="bold")
    ax.set_xlabel("Mean |SHAP| Value", fontfamily=font_family, fontweight="bold", fontsize=14)
    ax.set_ylabel("Features", fontfamily=font_family, fontweight="bold", fontsize=14)
    ax.set_title("SHAP Feature Importance", fontfamily=font_family, fontweight="bold", fontsize=16)
    
    # Bold ticks
    _bold_ticks(ax, font_family)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, top["mean_abs_shap"].values)):
        ax.text(val, i, f"{val:.3f}", va='center', ha='left', 
                fontfamily=font_family, fontweight="bold", fontsize=10,
                color='black')
    
    # Grid for readability
    ax.xaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    _save_svg(fig, out_svg)


@dataclass
class ShapConfig:
    out_root: str
    seeds: List[int]
    model: str
    sample: int
    background: int
    random_seed: int
    max_display: int
    font_family: str


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="Root output directory")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="Random seeds")
    ap.add_argument("--model", default=None, help="Model name (auto-detect if not specified)")
    ap.add_argument("--sample", type=int, default=2000, help="Number of samples to explain")
    ap.add_argument("--background", type=int, default=200, help="Background dataset size")
    ap.add_argument("--random_seed", type=int, default=1, help="Random seed for sampling")
    ap.add_argument("--max_display", type=int, default=20, help="Top N features to display")
    ap.add_argument("--font_family", default="Times New Roman", help="Font family for plots")
    args = ap.parse_args()

    # Setup
    out_root = Path(args.out_root).resolve()
    model = args.model if args.model is not None else choose_best_model(out_root)
    
    cfg = ShapConfig(
        out_root=str(out_root),
        seeds=sorted(set(args.seeds)),
        model=str(model),
        sample=int(args.sample),
        background=int(args.background),
        random_seed=int(args.random_seed),
        max_display=int(args.max_display),
        font_family=args.font_family,
    )
    
    apply_pub_style(cfg.font_family)
    print(f"[INFO] Starting SHAP analysis for model: {cfg.model}")
    print(f"[INFO] Processing seeds: {cfg.seeds}")

    # Load feature configuration
    feat_cfg_path = out_root / "features" / "feature_config.json"
    if not feat_cfg_path.exists():
        raise SystemExit(f"[ERROR] Missing feature config: {feat_cfg_path}")
    
    feat_cfg = json.loads(feat_cfg_path.read_text(encoding="utf-8"))
    fp_cache = Path(feat_cfg["fp_cache"])
    if not fp_cache.is_absolute():
        fp_cache = (out_root / fp_cache).resolve()
    if not fp_cache.exists():
        raise SystemExit(f"[ERROR] Missing fingerprint cache: {fp_cache}")

    # Load data
    print(f"[INFO] Loading fingerprints from: {fp_cache}")
    npz = np.load(fp_cache)
    X_full = npz["X"].astype(np.float32)
    y_full = npz["y"].astype(int) if "y" in npz.files else None

    # Extract feature names
    feature_names = None
    if "feature_names" in npz.files:
        feature_names = npz["feature_names"].tolist()
        print(f"[INFO] Loaded {len(feature_names)} feature names from cache")
    elif "feature_names" in feat_cfg:
        feature_names = feat_cfg["feature_names"]
        print(f"[INFO] Loaded {len(feature_names)} feature names from config")
    else:
        print(f"[WARN] No feature names found, using generic labels")
        feature_names = [f"F{i}" for i in range(X_full.shape[1])]

    # Setup directories
    out_dir = out_root / "interpretability" / "shap" / cfg.model
    out_dir.mkdir(parents=True, exist_ok=True)
    
    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.random_seed)
    per_seed_importances = []
    per_seed_manifests = []

    # Process each seed
    for seed in cfg.seeds:
        seed_name = f"seed{seed}"
        seed_dir = out_root / "eval_pub" / seed_name
        print(f"\n{'='*60}")
        print(f"[{seed_name}] Processing")

        # Load split data
        split_csv = out_root / "splits" / f"scaffold_seed{seed}.csv"
        if not split_csv.exists():
            raise SystemExit(f"[ERROR] Missing split file: {split_csv}")
        
        s = pd.read_csv(split_csv)
        if "split" not in s.columns:
            raise SystemExit(f"[ERROR] Invalid split file (no 'split' column): {split_csv}")
        
        split_labels = s["split"].astype(str).values
        idx_train = np.where(split_labels == "train")[0]
        idx_val = np.where(split_labels == "val")[0]
        idx_trval = np.concatenate([idx_train, idx_val])
        
        print(f"[{seed_name}] Train+Val samples: {len(idx_trval)}")

        # Sample data
        n_avail = idx_trval.size
        n_sample = min(cfg.sample, n_avail)
        sel = rng.choice(idx_trval, size=n_sample, replace=False)
        
        n_bg = min(cfg.background, n_avail)
        bg_sel = rng.choice(idx_trval, size=n_bg, replace=False)
        
        X_explain = X_full[sel]
        X_bg = X_full[bg_sel]
        
        print(f"[{seed_name}] Explaining {n_sample} samples with {n_bg} background samples")

        # Load model
        model_file = find_model_file(seed_dir, cfg.model)
        print(f"[{seed_name}] Loading model: {model_file.name}")
        mdl = load_model(model_file)

        # Compute SHAP values
        explainer = pick_explainer(mdl, X_bg, model_kind=cfg.model)
        print(f"[{seed_name}] Computing SHAP values...")
        shap_vals = shap_values_for_binary(explainer, X_explain)
        print(f"[{seed_name}] SHAP shape: {shap_vals.shape}")

        # Save artifacts
        seed_out = out_dir / seed_name
        seed_out.mkdir(parents=True, exist_ok=True)

        # Save SHAP values
        npz_out = seed_out / "shap_values.npz"
        np.savez_compressed(
            npz_out,
            shap_values=shap_vals.astype(np.float32),
            X_explain=X_explain.astype(np.float32),
            sample_idx=sel.astype(int),
            background_idx=bg_sel.astype(int),
        )
        print(f"[{seed_name}] Saved SHAP values: {npz_out}")

        # Compute and save importance
        imp_df = compute_importance(shap_vals, feature_names, top_n=cfg.max_display)
        imp_csv = seed_out / "shap_importance.csv"
        imp_df.to_csv(imp_csv, index=False)
        print(f"[{seed_name}] Saved importance: {imp_csv}")
        print(f"[{seed_name}] Top 5 features:")
        print(imp_df.head().to_string(index=False))

        # Generate plots
        print(f"[{seed_name}] Generating plots...")
        plot_shap_summary(
            shap_vals=shap_vals,
            X=X_explain,
            out_svg=seed_out / "shap_summary.svg",
            font_family=cfg.font_family,
            max_display=cfg.max_display,
            feature_names=feature_names
        )
        
        plot_shap_bar(
            imp_df=imp_df,
            out_svg=seed_out / "shap_bar.svg",
            font_family=cfg.font_family,
            topn=cfg.max_display
        )

        # Save manifest
        seed_manifest = {
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "seed_name": seed_name,
            "model": cfg.model,
            "model_file": str(model_file),
            "model_sha256": sha256_file(model_file),
            "split_csv": str(split_csv),
            "split_sha256": sha256_file(split_csv),
            "fp_cache": str(fp_cache),
            "fp_sha256": sha256_file(fp_cache),
            "n_explained": int(n_sample),
            "n_background": int(n_bg),
            "outputs": {
                "shap_values_npz": str(npz_out),
                "importance_csv": str(imp_csv),
                "summary_svg": str(seed_out / "shap_summary.svg"),
                "bar_svg": str(seed_out / "shap_bar.svg"),
            },
        }
        with open(seed_out / "shap_manifest.json", "w", encoding="utf-8") as f:
            json.dump(seed_manifest, f, indent=2)
        
        per_seed_manifests.append(seed_manifest)

        # Store for aggregation
        imp_df2 = imp_df.copy()
        imp_df2["seed"] = seed
        imp_df2["seed_name"] = seed_name
        per_seed_importances.append(imp_df2)

    # Aggregate importance
    print(f"\n{'='*60}")
    print("[AGGREGATE] Computing cross-seed statistics")
    
    if not per_seed_importances:
        print("[ERROR] No seeds were successfully processed!")
        sys.exit(1)
    
    imp_all = pd.concat(per_seed_importances, ignore_index=True)
    agg = (
        imp_all.groupby("feature")["mean_abs_shap"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_abs_shap_mean", "std": "mean_abs_shap_sd"})
        .sort_values("mean_abs_shap_mean", ascending=False)
    )
    
    out_sum = reports_dir / "06_shap_best_model_summary.csv"
    agg.to_csv(out_sum, index=False)
    print(f"[AGGREGATE] Saved summary: {out_sum}")
    print(f"[AGGREGATE] Top 5 features across all seeds:")
    print(agg.head().to_string(index=False))

    # Save global manifest
    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "environment": environment_report(),
        "feature_config": str(feat_cfg_path),
        "fp_cache": str(fp_cache),
        "fp_sha256": sha256_file(fp_cache),
        "per_seed": per_seed_manifests,
        "outputs": {
            "summary_csv": str(out_sum),
            "out_dir": str(out_dir),
        },
    }
    out_manifest = reports_dir / "06_shap_manifest.json"
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"[AGGREGATE] Saved manifest: {out_manifest}")

    # Final summary
    print("\n" + "="*60)
    print(" SHAP ANALYSIS COMPLETE")
    print(f" Model: {cfg.model}")
    print(f" Seeds processed successfully: {len(per_seed_manifests)}")
    print(f" Output directory: {out_dir}")
    print(f" Summary CSV: {out_sum}")
    print(f" Manifest: {out_manifest}")
    print(f" Plots generated: {len(per_seed_manifests)} summary + {len(per_seed_manifests)} bar plots")
    print("="*60)


if __name__ == "__main__":
    main()