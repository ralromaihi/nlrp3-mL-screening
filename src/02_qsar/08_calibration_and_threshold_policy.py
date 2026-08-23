#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_calibration_and_threshold_policy.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    brier_score_loss,
    matthews_corrcoef,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# -----------------------------
# Style (Times New Roman + Bold)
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
    mpl.rcParams["legend.fontsize"] = 12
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
# Utility
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_best_model(out_root: Path) -> str:
    p = out_root / "reports" / "03_best_model_by_mean_auc.csv"
    if not p.exists():
        raise SystemExit(f"Missing: {p} (run Step-5 first)")
    df = pd.read_csv(p)
    if df.empty or "model" not in df.columns:
        raise SystemExit(f"Bad file: {p}")
    return str(df.iloc[0]["model"])


def find_pred_files(seed_dir: Path, model: str) -> Tuple[Path, Path, str, str]:
    """
    Returns (train_oof_csv, test_csv, y_pred_col_train, y_pred_col_test)
    Auto-detects column names from common patterns, separately for train and test.
    """
    candidates = [
        (seed_dir / f"predictions_{model}_train_oof.csv", seed_dir / f"predictions_{model}_test.csv"),
        (seed_dir / f"pred_{model}_train_oof.csv", seed_dir / f"pred_{model}_test.csv"),
        (seed_dir / "predictions" / f"{model}_train_oof.csv", seed_dir / "predictions" / f"{model}_test.csv"),
        (seed_dir / "predictions" / f"predictions_{model}_train_oof.csv", seed_dir / "predictions" / f"predictions_{model}_test.csv"),
    ]
    
    for tr, te in candidates:
        if tr.exists() and te.exists():
            # Auto-detect column names separately
            try:
                tr_sample = pd.read_csv(tr, nrows=1)
                te_sample = pd.read_csv(te, nrows=1)
                
                # Common patterns for prediction column names (including YOUR format)
                common_names = [
                    "y_pred", "y_pred_proba", "probability", "prob", "pred", 
                    "prediction", "y_score", "score", "proba", "y_oof", "y_test"
                ]
                
                # Find which column exists (excluding y_true)
                tr_cols = set(tr_sample.columns)
                te_cols = set(te_sample.columns)
                
                # Check train file
                pred_col_tr = None
                for col in common_names:
                    if col in tr_cols:
                        pred_col_tr = col
                        break
                
                # Check test file
                pred_col_te = None
                for col in common_names:
                    if col in te_cols:
                        pred_col_te = col
                        break
                
                if pred_col_tr is None:
                    raise SystemExit(f"Could not find prediction column in {tr}.\n"
                                   f"Columns found: {list(tr_sample.columns)}\n"
                                   f"Looking for one of: {common_names}")
                
                if pred_col_te is None:
                    raise SystemExit(f"Could not find prediction column in {te}.\n"
                                   f"Columns found: {list(te_sample.columns)}\n"
                                   f"Looking for one of: {common_names}")
                
                if "y_true" not in tr_cols:
                    raise SystemExit(f"Missing 'y_true' column in {tr}. Columns found: {list(tr_sample.columns)}")
                
                if "y_true" not in te_cols:
                    raise SystemExit(f"Missing 'y_true' column in {te}. Columns found: {list(te_sample.columns)}")
                
                return tr, te, pred_col_tr, pred_col_te
                
            except Exception as e:
                continue
    
    raise FileNotFoundError(f"Could not locate prediction CSVs for model={model} in {seed_dir}")


def calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """
    Equal-width bins on probability [0,1].
    Returns a table with:
      bin_left, bin_right, n, mean_pred, frac_pos
    """
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i < len(edges) - 2:
            m = (y_prob >= lo) & (y_prob < hi)
        else:
            m = (y_prob >= lo) & (y_prob <= hi)
        n = int(m.sum())
        if n == 0:
            rows.append({"bin_left": lo, "bin_right": hi, "n": 0, "mean_pred": np.nan, "frac_pos": np.nan})
            continue
        rows.append({
            "bin_left": lo,
            "bin_right": hi,
            "n": n,
            "mean_pred": float(np.mean(y_prob[m])),
            "frac_pos": float(np.mean(y_true[m])),
        })
    return pd.DataFrame(rows)


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_hat = (y_prob >= thr).astype(int)

    mcc = float(matthews_corrcoef(y_true, y_hat)) if np.unique(y_true).size > 1 else np.nan
    bal = float(balanced_accuracy_score(y_true, y_hat)) if np.unique(y_true).size > 1 else np.nan
    prec = float(precision_score(y_true, y_hat, zero_division=0))
    rec = float(recall_score(y_true, y_hat, zero_division=0))
    f1 = float(f1_score(y_true, y_hat, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan

    return {
        "thr": float(thr),
        "MCC": mcc,
        "BalAcc": bal,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "Specificity": spec,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray, criterion: str = "mcc") -> Tuple[float, pd.DataFrame]:
    """
    Chooses threshold on train OOF.
    criterion: 'mcc' or 'balacc'
    """
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float)

    # grid over unique probs (fast enough for QSAR size); add endpoints
    grid = np.unique(np.clip(y_prob, 0, 1))
    if grid.size > 2000:
        # subsample grid for speed
        grid = np.quantile(y_prob, np.linspace(0, 1, 2001))
        grid = np.unique(np.clip(grid, 0, 1))
    grid = np.unique(np.concatenate([grid, np.array([0.5])]))

    rows = []
    for t in grid:
        rows.append(evaluate_at_threshold(y_true, y_prob, float(t)))
    df = pd.DataFrame(rows)

    crit = "MCC" if criterion.lower() == "mcc" else "BalAcc"
    # Prefer higher criterion; tie-break by F1 then precision
    df = df.sort_values([crit, "F1", "Precision"], ascending=False)
    best_thr = float(df.iloc[0]["thr"])
    return best_thr, df


def plot_calibration_overlay(
    cal_tr: pd.DataFrame,
    cal_te: pd.DataFrame,
    title: str,
    out_svg: Path,
    font_family: str,
    brier_tr: Optional[float] = None,
    brier_te: Optional[float] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 6.0))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

    # Train OOF
    ax.plot(cal_tr["mean_pred"], cal_tr["frac_pos"], marker="o",
            label=f"Train (OOF) Brier={brier_tr:.3f}" if brier_tr is not None else "Train (OOF)")

    # Test
    ax.plot(cal_te["mean_pred"], cal_te["frac_pos"], marker="o",
            label=f"Test Brier={brier_te:.3f}" if brier_te is not None else "Test")

    ax.set_xlabel("Mean predicted probability", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("Observed fraction positive", fontfamily=font_family, fontweight="bold")
    ax.set_title(title, fontfamily=font_family, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    _bold_ticks(ax, font_family)

    _save_svg(fig, out_svg)


# -----------------------------
# Config
# -----------------------------
@dataclass
class CalibConfig:
    out_root: str
    seeds: List[int]
    models: List[str]
    criterion: str
    n_bins: int
    font_family: str
    created_utc: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=None, help="If omitted, use best model")
    ap.add_argument("--criterion", choices=["mcc", "balacc"], default="mcc")
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    reports = out_root / "reports"
    figures_pub = out_root / "figures_pub"
    reports.mkdir(parents=True, exist_ok=True)
    figures_pub.mkdir(parents=True, exist_ok=True)

    apply_pub_style(args.font_family)

    if args.models is None or len(args.models) == 0:
        models = [detect_best_model(out_root)]
    else:
        models = [str(m) for m in args.models]

    cfg = CalibConfig(
        out_root=str(out_root),
        seeds=args.seeds,
        models=models,
        criterion=str(args.criterion),
        n_bins=int(args.n_bins),
        font_family=str(args.font_family),
        created_utc=datetime.utcnow().isoformat() + "Z",
    )

    eval_pub = out_root / "eval_pub"

    all_threshold_rows = []
    all_calib_rows = []

    for model in cfg.models:
        # One overlay figure per model, showing per-seed mean curves
        per_seed_curves_tr = []
        per_seed_curves_te = []
        briers_tr = []
        briers_te = []

        for seed in cfg.seeds:
            seed_name = f"seed{seed}"
            seed_dir = eval_pub / seed_name
            cal_dir = seed_dir / "calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)

            tr_path, te_path, y_pred_col_tr, y_pred_col_te = find_pred_files(seed_dir, model)

            tr = pd.read_csv(tr_path)
            te = pd.read_csv(te_path)
            
            # Verify required columns exist
            if "y_true" not in tr.columns:
                raise SystemExit(f"Missing 'y_true' column in {tr_path}")
            if y_pred_col_tr not in tr.columns:
                raise SystemExit(f"Missing prediction column '{y_pred_col_tr}' in {tr_path}")
            if "y_true" not in te.columns:
                raise SystemExit(f"Missing 'y_true' column in {te_path}")
            if y_pred_col_te not in te.columns:
                raise SystemExit(f"Missing prediction column '{y_pred_col_te}' in {te_path}")
            
            ytr = tr["y_true"].astype(int).values
            ptr = tr[y_pred_col_tr].astype(float).values
            yte = te["y_true"].astype(int).values
            pte = te[y_pred_col_te].astype(float).values

            # Brier scores
            b_tr = float(brier_score_loss(ytr, np.clip(ptr, 0, 1)))
            b_te = float(brier_score_loss(yte, np.clip(pte, 0, 1)))

            # Calibration bins
            cal_tr = calibration_bins(ytr, ptr, n_bins=cfg.n_bins)
            cal_te = calibration_bins(yte, pte, n_bins=cfg.n_bins)

            cal_tr_out = cal_dir / f"calibration_{model}_train_oof.csv"
            cal_te_out = cal_dir / f"calibration_{model}_test.csv"
            cal_tr.to_csv(cal_tr_out, index=False)
            cal_te.to_csv(cal_te_out, index=False)

            # Threshold policy (learn on train OOF)
            thr, thr_grid = choose_threshold(ytr, ptr, criterion=cfg.criterion)
            thr_grid_out = cal_dir / f"threshold_grid_{model}_train_oof.csv"
            thr_grid.to_csv(thr_grid_out, index=False)

            # Evaluate at selected threshold on train OOF and test
            tr_eval = evaluate_at_threshold(ytr, ptr, thr)
            te_eval = evaluate_at_threshold(yte, pte, thr)

            all_threshold_rows.append({
                "model": model,
                "seed": seed,
                "seed_name": seed_name,
                "criterion": cfg.criterion,
                "threshold": float(thr),
                "train_oof_MCC": tr_eval["MCC"],
                "train_oof_BalAcc": tr_eval["BalAcc"],
                "test_MCC": te_eval["MCC"],
                "test_BalAcc": te_eval["BalAcc"],
                "test_Precision": te_eval["Precision"],
                "test_Recall": te_eval["Recall"],
                "test_F1": te_eval["F1"],
                "test_Specificity": te_eval["Specificity"],
                "brier_train_oof": b_tr,
                "brier_test": b_te,
                "train_pred_file": str(tr_path),
                "test_pred_file": str(te_path),
                "cal_train_file": str(cal_tr_out),
                "cal_test_file": str(cal_te_out),
            })

            # For mean curve overlay: keep curves
            per_seed_curves_tr.append(cal_tr)
            per_seed_curves_te.append(cal_te)
            briers_tr.append(b_tr)
            briers_te.append(b_te)

            # Per-seed calibration plot
            plot_calibration_overlay(
                cal_tr=cal_tr,
                cal_te=cal_te,
                title=f"Calibration – {model} – {seed_name}",
                out_svg=cal_dir / f"calibration_{model}_{seed_name}.svg",
                font_family=cfg.font_family,
                brier_tr=b_tr,
                brier_te=b_te,
            )

        # Build mean curves across seeds (bin-wise average of mean_pred and frac_pos)
        def mean_curve(curves: List[pd.DataFrame]) -> pd.DataFrame:
            # align by bin edges
            base = curves[0][["bin_left", "bin_right"]].copy()
            mp = np.vstack([c["mean_pred"].values for c in curves])
            fp = np.vstack([c["frac_pos"].values for c in curves])
            base["mean_pred_mean"] = np.nanmean(mp, axis=0)
            base["frac_pos_mean"] = np.nanmean(fp, axis=0)
            return base.rename(columns={"mean_pred_mean": "mean_pred", "frac_pos_mean": "frac_pos"})

        cal_tr_mean = mean_curve(per_seed_curves_tr)
        cal_te_mean = mean_curve(per_seed_curves_te)

        b_tr_mean = float(np.mean(briers_tr)) if briers_tr else None
        b_te_mean = float(np.mean(briers_te)) if briers_te else None

        plot_calibration_overlay(
            cal_tr=cal_tr_mean,
            cal_te=cal_te_mean,
            title=f"Calibration (mean across seeds) – {model}",
            out_svg=figures_pub / f"calibration_{model}_seeds.svg",
            font_family=cfg.font_family,
            brier_tr=b_tr_mean,
            brier_te=b_te_mean,
        )

    # Save threshold policy tables
    thr_df = pd.DataFrame(all_threshold_rows)
    thr_out = reports / "08_thresholds_per_seed.csv"
    thr_df.to_csv(thr_out, index=False)

    # Mean ± SD per model
    rows = []
    for model, g in thr_df.groupby("model"):
        rows.append({
            "model": model,
            "criterion": cfg.criterion,
            "threshold_mean": float(np.mean(g["threshold"].values)),
            "threshold_sd": float(np.std(g["threshold"].values, ddof=1)) if len(g) > 1 else 0.0,
            "brier_train_oof_mean": float(np.mean(g["brier_train_oof"].values)),
            "brier_train_oof_sd": float(np.std(g["brier_train_oof"].values, ddof=1)) if len(g) > 1 else 0.0,
            "brier_test_mean": float(np.mean(g["brier_test"].values)),
            "brier_test_sd": float(np.std(g["brier_test"].values, ddof=1)) if len(g) > 1 else 0.0,
            "test_MCC_mean": float(np.mean(g["test_MCC"].values)),
            "test_MCC_sd": float(np.std(g["test_MCC"].values, ddof=1)) if len(g) > 1 else 0.0,
            "test_BalAcc_mean": float(np.mean(g["test_BalAcc"].values)),
            "test_BalAcc_sd": float(np.std(g["test_BalAcc"].values, ddof=1)) if len(g) > 1 else 0.0,
            "test_F1_mean": float(np.mean(g["test_F1"].values)),
            "test_F1_sd": float(np.std(g["test_F1"].values, ddof=1)) if len(g) > 1 else 0.0,
        })
    summary = pd.DataFrame(rows)
    sum_out = reports / "08_calibration_summary_mean_sd.csv"
    summary.to_csv(sum_out, index=False)

    # Threshold policy JSON (fixed decisions for manuscript)
    policy = {
        "created_utc": cfg.created_utc,
        "out_root": str(out_root),
        "seeds": cfg.seeds,
        "models": cfg.models,
        "decision_threshold_selection": {
            "selection_set": "train_oof",
            "criterion": cfg.criterion,
            "notes": "Threshold selected on train out-of-fold predictions to avoid test leakage; applied unchanged to test.",
        },
        "calibration": {
            "n_bins": cfg.n_bins,
            "binning": "equal-width bins over [0,1]",
            "metrics": ["brier_train_oof", "brier_test"],
        },
        "files": {
            "thresholds_per_seed_csv": str(thr_out),
            "summary_mean_sd_csv": str(sum_out),
            "figures_pattern": str(figures_pub / "calibration_<MODEL>_seeds.svg"),
        },
    }
    policy_out = reports / "08_threshold_policy.json"
    policy_out.write_text(json.dumps(policy, indent=2), encoding="utf-8")

    # Manifest with hashes
    manifest = {
        "created_utc": cfg.created_utc,
        "config": asdict(cfg),
        "outputs": [
            {"file": str(thr_out), "sha256": sha256_file(thr_out)},
            {"file": str(sum_out), "sha256": sha256_file(sum_out)},
            {"file": str(policy_out), "sha256": sha256_file(policy_out)},
        ],
        "figures_dir": str(figures_pub),
    }
    man_out = reports / "08_calibration_manifest.json"
    man_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Step-10 calibration + threshold policy complete")
    print(f"- {thr_out}")
    print(f"- {sum_out}")
    print(f"- {policy_out}")
    print(f"- {man_out}")
    print(f"- Figures: {figures_pub}\n")


if __name__ == "__main__":
    main()