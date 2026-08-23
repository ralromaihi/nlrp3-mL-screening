#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_aggregate_seeds_and_make_tables.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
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
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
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
        "numpy": _safe_cmd(["python", "-c", "import numpy as np; print(np.__version__)"]),
        "pandas": _safe_cmd(["python", "-c", "import pandas as pd; print(pd.__version__)"]),
        "sklearn": _safe_cmd(["python", "-c", "import sklearn; print(sklearn.__version__)"]),
        "matplotlib": _safe_cmd(["python", "-c", "import matplotlib; print(matplotlib.__version__)"]),
    }


# -----------------------------
# Plot overlays per model (seeds)
# -----------------------------
def plot_seed_overlays_roc(
    curves: List[Tuple[str, np.ndarray, np.ndarray, float]],
    title: str,
    out_svg: Path,
    font_family: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for label, fpr, tpr, aucv in curves:
        ax.plot(fpr, tpr, label=f"{label} AUC={aucv:.3f}")
    ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.6)
    ax.set_xlabel("False Positive Rate", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontfamily=font_family, fontweight="bold")
    ax.set_title(title, fontfamily=font_family, fontweight="bold")
    ax.legend(frameon=False, prop={"family": font_family, "weight": "bold"})
    _bold_ticks(ax, font_family)
    _save_svg(fig, out_svg)


def plot_seed_overlays_pr(
    curves: List[Tuple[str, np.ndarray, np.ndarray, float]],
    title: str,
    out_svg: Path,
    font_family: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for label, recall, precision, apv in curves:
        ax.plot(recall, precision, label=f"{label} AP={apv:.3f}")
    ax.set_xlabel("Recall", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("Precision", fontfamily=font_family, fontweight="bold")
    ax.set_title(title, fontfamily=font_family, fontweight="bold")
    ax.legend(frameon=False, prop={"family": font_family, "weight": "bold"})
    _bold_ticks(ax, font_family)
    _save_svg(fig, out_svg)


def load_pred(path: Path, kind: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    kind:
      - "test": expects columns y_true, y_pred
      - "train_oof": expects columns y_true, y_oof
    """
    df = pd.read_csv(path)
    if kind == "test":
        y_true = df["y_true"].astype(int).values
        y_score = df["y_pred"].astype(float).values
    else:
        y_true = df["y_true"].astype(int).values
        y_score = df["y_oof"].astype(float).values
    return y_true, y_score


# -----------------------------
# Config
# -----------------------------
@dataclass
class AggConfig:
    out_root: str
    seeds: List[int]
    models: Optional[List[str]]
    font_family: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="e.g., QSAR_ML_Project")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=None, help="Optional explicit model list")
    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    cfg = AggConfig(
        out_root=str(Path(args.out_root).resolve()),
        seeds=args.seeds,
        models=args.models if args.models and len(args.models) > 0 else None,
        font_family=args.font_family,
    )

    apply_pub_style(cfg.font_family)

    out_root = Path(cfg.out_root)
    eval_pub = out_root / "eval_pub"
    reports = out_root / "reports"
    figs = out_root / "figures_pub"
    reports.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    # 1) Collect per-seed metrics
    all_rows = []
    inputs_hashed = []

    for seed in cfg.seeds:
        seed_name = f"seed{seed}"
        seed_dir = eval_pub / seed_name
        metrics_csv = seed_dir / "metrics_models.csv"
        if not metrics_csv.exists():
            raise SystemExit(f"Missing: {metrics_csv}")

        mdf = pd.read_csv(metrics_csv)
        mdf["seed"] = seed
        mdf["seed_name"] = seed_name
        all_rows.append(mdf)

        inputs_hashed.append({
            "seed_name": seed_name,
            "metrics_models_csv": str(metrics_csv),
            "metrics_sha256": sha256_file(metrics_csv),
        })

    df_all = pd.concat(all_rows, ignore_index=True)

    # 2) Detect models if not given
    models = cfg.models if cfg.models is not None else sorted(df_all["model"].unique().tolist())

    # 3) Save “across seeds” table
    out_all = reports / "03_metrics_across_seeds.csv"
    df_all.to_csv(out_all, index=False)

    # 4) Mean ± SD per model (key metrics)
    key_cols = []
    for c in ["AUC_test", "AP_test", "AUC_train_oof", "AP_train_oof", "MCC_test", "BalAcc_test"]:
        if c in df_all.columns:
            key_cols.append(c)

    agg = (
        df_all[df_all["model"].isin(models)]
        .groupby("model")[key_cols]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Flatten columns: AUC_test_mean, AUC_test_sd, ...
    agg.columns = ["model"] + [f"{a}_{b}" for a, b in agg.columns.tolist()[1:]]
    out_ms = reports / "03_metrics_mean_sd.csv"
    agg.to_csv(out_ms, index=False)

    # 5) Rank best model (primary ranking by mean test AUC, then mean test AP)
    rank_df = agg.copy()
    if "AUC_test_mean" in rank_df.columns:
        rank_df = rank_df.sort_values(
            by=[c for c in ["AUC_test_mean", "AP_test_mean"] if c in rank_df.columns],
            ascending=False
        )
    out_rank = reports / "03_best_model_by_mean_auc.csv"
    rank_df.to_csv(out_rank, index=False)

    # 6) Make per-model seed overlay figures (Train OOF + Test) using prediction CSVs
    fig_records = []
    for model in models:
        roc_test_curves = []
        pr_test_curves = []
        roc_oof_curves = []
        pr_oof_curves = []

        for seed in cfg.seeds:
            seed_name = f"seed{seed}"
            seed_dir = eval_pub / seed_name

            p_test = seed_dir / f"predictions_{model}_test.csv"
            p_oof = seed_dir / f"predictions_{model}_train_oof.csv"

            if p_test.exists():
                yt, ys = load_pred(p_test, kind="test")
                aucv = float(roc_auc_score(yt, ys))
                apv = float(average_precision_score(yt, ys))
                fpr, tpr, _ = roc_curve(yt, ys)
                prec, rec, _ = precision_recall_curve(yt, ys)
                roc_test_curves.append((seed_name, fpr, tpr, aucv))
                pr_test_curves.append((seed_name, rec, prec, apv))
                fig_records.append({"file": str(p_test), "sha256": sha256_file(p_test)})
            else:
                print(f"[WARN] missing: {p_test}")

            if p_oof.exists():
                yt, ys = load_pred(p_oof, kind="train_oof")
                aucv = float(roc_auc_score(yt, ys))
                apv = float(average_precision_score(yt, ys))
                fpr, tpr, _ = roc_curve(yt, ys)
                prec, rec, _ = precision_recall_curve(yt, ys)
                roc_oof_curves.append((seed_name, fpr, tpr, aucv))
                pr_oof_curves.append((seed_name, rec, prec, apv))
                fig_records.append({"file": str(p_oof), "sha256": sha256_file(p_oof)})
            else:
                print(f"[WARN] missing: {p_oof}")

        # Write figures only if at least one seed exists
        if len(roc_test_curves) > 0:
            plot_seed_overlays_roc(
                roc_test_curves,
                title=f"Test ROC (seeds) – {model}",
                out_svg=figs / f"roc_test_{model}_seeds.svg",
                font_family=cfg.font_family,
            )
        if len(pr_test_curves) > 0:
            plot_seed_overlays_pr(
                pr_test_curves,
                title=f"Test PR (seeds) – {model}",
                out_svg=figs / f"pr_test_{model}_seeds.svg",
                font_family=cfg.font_family,
            )
        if len(roc_oof_curves) > 0:
            plot_seed_overlays_roc(
                roc_oof_curves,
                title=f"Train OOF ROC (seeds) – {model}",
                out_svg=figs / f"roc_train_oof_{model}_seeds.svg",
                font_family=cfg.font_family,
            )
        if len(pr_oof_curves) > 0:
            plot_seed_overlays_pr(
                pr_oof_curves,
                title=f"Train OOF PR (seeds) – {model}",
                out_svg=figs / f"pr_train_oof_{model}_seeds.svg",
                font_family=cfg.font_family,
            )

    # 7) Manifest for reproducibility
    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "environment": environment_report(),
        "inputs": inputs_hashed,
        "outputs": [
            {"file": str(out_all), "sha256": sha256_file(out_all)},
            {"file": str(out_ms), "sha256": sha256_file(out_ms)},
            {"file": str(out_rank), "sha256": sha256_file(out_rank)},
        ],
        "prediction_files_used": fig_records,
        "figures_dir": str(figs),
        "reports_dir": str(reports),
    }
    out_manifest = reports / "03_aggregate_manifest.json"
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDONE: Step-5 aggregation complete")
    print(f"- {out_all}")
    print(f"- {out_ms}")
    print(f"- {out_rank}")
    print(f"- Figures: {figs}")
    print(f"- Manifest: {out_manifest}\n")


if __name__ == "__main__":
    main()
