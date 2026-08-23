#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_error_slicing_by_similarity_properties_and_scaffold_frequency.py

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
    matthews_corrcoef,
    balanced_accuracy_score,
)

# RDKit for Murcko scaffolds
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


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
        "numpy": _safe_cmd(["python", "-c", "import numpy as np; print(np.__version__)"]),
        "pandas": _safe_cmd(["python", "-c", "import pandas as pd; print(pd.__version__)"]),
        "sklearn": _safe_cmd(["python", "-c", "import sklearn; print(sklearn.__version__)"]),
        "matplotlib": _safe_cmd(["python", "-c", "import matplotlib; print(matplotlib.__version__)"]),
        "rdkit": _safe_cmd(["python", "-c", "import rdkit; print(rdkit.__version__)"]),
    }


# -----------------------------
# Metrics
# -----------------------------
def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def _safe_mcc_balacc(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Tuple[Optional[float], Optional[float]]:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None, None
    y_hat = (y_score >= thr).astype(int)
    return float(matthews_corrcoef(y_true, y_hat)), float(balanced_accuracy_score(y_true, y_hat))


def metrics_pack(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, Any]:
    auc = _safe_auc(y_true, y_score)
    ap = _safe_ap(y_true, y_score)
    mcc, bal = _safe_mcc_balacc(y_true, y_score, thr=thr)
    return {"n": int(y_true.size), "AUC": auc, "AP": ap, "MCC": mcc, "BalAcc": bal}


# -----------------------------
# Binning
# -----------------------------
def make_bins(values: np.ndarray, edges: List[float], label_prefix: str) -> pd.Categorical:
    edges = sorted(list(map(float, edges)))
    # Ensure coverage
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if edges[0] > vmin:
        edges = [vmin] + edges
    if edges[-1] < vmax:
        edges = edges + [vmax]
    labels = [f"{label_prefix}[{edges[i]:.2f},{edges[i+1]:.2f})" for i in range(len(edges) - 1)]
    return pd.cut(values, bins=edges, labels=labels, include_lowest=True, right=False)


def quantile_bins(values: np.ndarray, q: int, label_prefix: str) -> pd.Categorical:
    q = max(2, int(q))
    qs = np.unique(np.quantile(values, np.linspace(0, 1, q + 1)))
    if qs.size < 3:
        med = float(np.median(values))
        qs = np.unique(np.array([values.min(), med, values.max()]))
        if qs.size < 3:
            qs = np.unique(np.array([values.min(), values.max() + 1e-9]))
    labels = [f"{label_prefix}[{qs[i]:.3g},{qs[i+1]:.3g})" for i in range(len(qs) - 1)]
    return pd.cut(values, bins=qs, labels=labels, include_lowest=True, right=False)


# -----------------------------
# Slicing computation
# -----------------------------
def slice_and_summarize(
    df: pd.DataFrame,
    group_col: str,
    thr: float,
    seed_name: str,
    model: str,
    slice_type: str,
) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col, dropna=False):
        y_true = sub["y_true"].astype(int).values
        y_score = sub["y_pred"].astype(float).values
        m = metrics_pack(y_true, y_score, thr=thr)
        rows.append({
            "seed_name": seed_name,
            "model": model,
            "slice_type": slice_type,
            "slice_bin": str(g),
            **m,
        })
    return pd.DataFrame(rows)


# -----------------------------
# Figures: metric vs bins
# -----------------------------
def plot_metric_vs_bins(
    df_bins: pd.DataFrame,
    metric_mean_col: str,
    title: str,
    out_svg: Path,
    font_family: str,
) -> None:
    xlabels = df_bins["slice_bin"].astype(str).tolist()
    yvals = df_bins[metric_mean_col].astype(float).values

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.plot(range(len(xlabels)), yvals, marker="o")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=35, ha="right",
                       fontfamily=font_family, fontweight="bold")
    ax.set_ylabel(metric_mean_col.replace("_mean", "") + " (mean across seeds)",
                  fontfamily=font_family, fontweight="bold")
    ax.set_title(title, fontfamily=font_family, fontweight="bold")
    _bold_ticks(ax, font_family)
    _save_svg(fig, out_svg)


# -----------------------------
# Murcko scaffolds
# -----------------------------
def murcko_scaffold_smiles(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(m)
    if scaf is None:
        return ""
    return Chem.MolToSmiles(scaf, isomericSmiles=False)


def compute_scaffolds(smiles: List[str]) -> List[str]:
    out = []
    for s in smiles:
        out.append(murcko_scaffold_smiles(str(s)))
    return out


def scaffold_freq_bins(freq: np.ndarray, edges: List[int]) -> pd.Categorical:
    # edges are integer counts, we bin as [e_i, e_{i+1})
    edges = sorted([int(x) for x in edges])
    if edges[0] > int(freq.min()):
        edges = [int(freq.min())] + edges
    if edges[-1] <= int(freq.max()):
        edges = edges + [int(freq.max()) + 1]
    labels = [f"scaf_freq[{edges[i]},{edges[i+1]})" for i in range(len(edges) - 1)]
    return pd.cut(freq, bins=edges, labels=labels, include_lowest=True, right=False)


# -----------------------------
# Config
# -----------------------------
@dataclass
class SliceConfig:
    out_root: str
    seeds: List[int]
    models: Optional[List[str]]
    smiles_col: str
    ad_threshold: float
    threshold_for_cm: float
    sim_bins: List[float]
    prop_quantiles: int
    scaf_bins: List[int]
    font_family: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--smiles_col", default="canonical_smiles")

    ap.add_argument("--ad_threshold", type=float, default=0.35)
    ap.add_argument("--threshold_for_cm", type=float, default=0.5)

    ap.add_argument("--sim_bins", nargs="+", type=float, default=[0.0, 0.2, 0.35, 0.5, 0.7, 1.0])
    ap.add_argument("--prop_quantiles", type=int, default=4)

    # scaffold frequency bins (TRAIN+VAL counts)
    # default edges represent: [0,1) unseen, [1,2) seen once, [2,6) 2-5, [6,21) 6-20, [21,inf) common
    ap.add_argument("--scaf_bins", nargs="+", type=int, default=[0, 1, 2, 6, 21, 1000000])

    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    cfg = SliceConfig(
        out_root=str(Path(args.out_root).resolve()),
        seeds=args.seeds,
        models=args.models if args.models and len(args.models) > 0 else None,
        smiles_col=args.smiles_col,
        ad_threshold=float(args.ad_threshold),
        threshold_for_cm=float(args.threshold_for_cm),
        sim_bins=list(map(float, args.sim_bins)),
        prop_quantiles=int(args.prop_quantiles),
        scaf_bins=list(map(int, args.scaf_bins)),
        font_family=args.font_family,
    )

    apply_pub_style(cfg.font_family)

    out_root = Path(cfg.out_root)
    reports = out_root / "reports"
    figures_pub = out_root / "figures_pub"
    reports.mkdir(parents=True, exist_ok=True)
    figures_pub.mkdir(parents=True, exist_ok=True)

    dedup_csv = out_root / "data" / "03_dedup.csv"
    if not dedup_csv.exists():
        raise SystemExit(f"Missing: {dedup_csv}")
    prop_df = pd.read_csv(dedup_csv)

    if cfg.smiles_col not in prop_df.columns:
        raise SystemExit(f"Missing SMILES column in 03_dedup.csv: {cfg.smiles_col}")

    # Property columns (optional)
    prop_cols = []
    for c in ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotB", "Rings"]:
        if c in prop_df.columns:
            prop_cols.append(c)

    # Compute scaffolds once (global)
    print("Computing Murcko scaffolds (one-time)...")
    scaffolds = compute_scaffolds(prop_df[cfg.smiles_col].astype(str).tolist())
    prop_df["murcko_scaffold"] = scaffolds
    print("Done.\n")

    # Auto-detect models if not provided
    eval_pub = out_root / "eval_pub"
    if cfg.models is None:
        seed1_metrics = eval_pub / f"seed{cfg.seeds[0]}" / "metrics_models.csv"
        if not seed1_metrics.exists():
            raise SystemExit(f"Missing metrics to auto-detect models: {seed1_metrics}")
        cfg.models = sorted(pd.read_csv(seed1_metrics)["model"].unique().tolist())
    models = cfg.models

    all_long = []

    for seed in cfg.seeds:
        seed_name = f"seed{seed}"
        seed_dir = eval_pub / seed_name
        err_dir = seed_dir / "error_slices"
        err_dir.mkdir(parents=True, exist_ok=True)

        split_csv = out_root / "splits" / f"scaffold_seed{seed}.csv"
        if not split_csv.exists():
            raise SystemExit(f"Missing split file: {split_csv}")
        split_df = pd.read_csv(split_csv)
        if "split" not in split_df.columns:
            raise SystemExit(f"'split' column missing in: {split_csv}")
        if len(split_df) != len(prop_df):
            raise SystemExit(
                f"Row mismatch: split rows ({len(split_df)}) != 03_dedup.csv rows ({len(prop_df)})."
            )

        split_labels = split_df["split"].astype(str).values
        idx_train = np.where(split_labels == "train")[0]
        idx_val = np.where(split_labels == "val")[0]
        idx_test = np.where(split_labels == "test")[0]
        idx_trval = np.concatenate([idx_train, idx_val])

        # Scaffold frequency in TRAIN+VAL for this seed
        scaf_train = prop_df.loc[idx_trval, "murcko_scaffold"].astype(str)
        scaf_counts = scaf_train.value_counts(dropna=False).to_dict()

        def scaf_freq_for_idx(i: int) -> int:
            sc = str(prop_df.loc[i, "murcko_scaffold"])
            return int(scaf_counts.get(sc, 0))

        test_scaf_freq = np.array([scaf_freq_for_idx(int(i)) for i in idx_test], dtype=int)

        seed_inputs = []
        for model in models:
            ad_file = seed_dir / "ad" / f"ad_scores_{model}_test.csv"
            if not ad_file.exists():
                print(f"[WARN] missing AD file: {ad_file}")
                continue

            ad = pd.read_csv(ad_file)
            need_cols = {"idx", "y_true", "y_pred", "sim_max"}
            if not need_cols.issubset(ad.columns):
                raise SystemExit(f"Bad AD file: {ad_file} (missing {need_cols - set(ad.columns)})")

            ad["idx"] = ad["idx"].astype(int)

            # Merge properties
            tmp = ad.merge(
                prop_df.reset_index().rename(columns={"index": "idx"}),
                on="idx",
                how="left",
                validate="one_to_one",
            )

            # Similarity bins
            tmp["sim_bin"] = make_bins(tmp["sim_max"].astype(float).values, cfg.sim_bins, label_prefix="sim")
            sim_slices = slice_and_summarize(
                tmp.dropna(subset=["sim_bin"]),
                group_col="sim_bin",
                thr=cfg.threshold_for_cm,
                seed_name=seed_name,
                model=model,
                slice_type="similarity",
            )

            # Domain bins (in/out)
            if "in_domain" in tmp.columns:
                tmp["domain_bin"] = tmp["in_domain"].map({
                    1: f"in_domain(sim>={cfg.ad_threshold})",
                    0: f"out_domain(sim<{cfg.ad_threshold})",
                })
                dom_slices = slice_and_summarize(
                    tmp,
                    group_col="domain_bin",
                    thr=cfg.threshold_for_cm,
                    seed_name=seed_name,
                    model=model,
                    slice_type="domain",
                )
            else:
                dom_slices = pd.DataFrame()

            # Property bins (quantiles)
            prop_slices_list = []
            for pc in prop_cols:
                v = tmp[pc].astype(float).values
                if np.all(np.isnan(v)) or np.nanmin(v) == np.nanmax(v):
                    continue
                tmp[f"{pc}_bin"] = quantile_bins(
                    np.nan_to_num(v, nan=float(np.nanmedian(v))),
                    cfg.prop_quantiles,
                    label_prefix=f"{pc}=",
                )
                prop_slices_list.append(
                    slice_and_summarize(
                        tmp.dropna(subset=[f"{pc}_bin"]),
                        group_col=f"{pc}_bin",
                        thr=cfg.threshold_for_cm,
                        seed_name=seed_name,
                        model=model,
                        slice_type=f"property:{pc}",
                    )
                )
            prop_slices = pd.concat(prop_slices_list, ignore_index=True) if prop_slices_list else pd.DataFrame()

            # Confidence bins (y_pred quantiles)
            conf_slices = pd.DataFrame()
            try:
                yp = tmp["y_pred"].astype(float).values
                tmp["conf_bin"] = quantile_bins(yp, cfg.prop_quantiles, label_prefix="p=")
                conf_slices = slice_and_summarize(
                    tmp.dropna(subset=["conf_bin"]),
                    group_col="conf_bin",
                    thr=cfg.threshold_for_cm,
                    seed_name=seed_name,
                    model=model,
                    slice_type="confidence",
                )
            except Exception:
                conf_slices = pd.DataFrame()

            # NEW: Scaffold frequency bins (based on TRAIN+VAL counts)
            # Map scaffold frequency onto tmp rows (tmp corresponds to test)
            tmp = tmp.sort_values("idx").reset_index(drop=True)
            # Align test_scaf_freq by idx_test ordering
            # Build dict idx->freq for fast mapping
            idx2freq = {int(i): int(f) for i, f in zip(idx_test.tolist(), test_scaf_freq.tolist())}
            tmp["scaffold_freq_trainval"] = tmp["idx"].map(lambda i: idx2freq.get(int(i), 0)).astype(int)
            tmp["scaf_bin"] = scaffold_freq_bins(tmp["scaffold_freq_trainval"].values, cfg.scaf_bins)

            scaf_slices = slice_and_summarize(
                tmp.dropna(subset=["scaf_bin"]),
                group_col="scaf_bin",
                thr=cfg.threshold_for_cm,
                seed_name=seed_name,
                model=model,
                slice_type="scaffold_freq_trainval",
            )

            # Combine and save
            long_df = pd.concat([sim_slices, dom_slices, prop_slices, conf_slices, scaf_slices], ignore_index=True)
            long_out = err_dir / f"error_slices_{model}_long.csv"
            long_df.to_csv(long_out, index=False)

            # Save the enriched test table (optional, but useful)
            enriched_out = err_dir / f"test_enriched_{model}.csv"
            keep_cols_enriched = [
                "idx", "y_true", "y_pred", "sim_max", "sim_topk_mean",
                "in_domain" if "in_domain" in tmp.columns else None,
                "murcko_scaffold", "scaffold_freq_trainval",
            ]
            keep_cols_enriched = [c for c in keep_cols_enriched if c is not None and c in tmp.columns]
            tmp[keep_cols_enriched].to_csv(enriched_out, index=False)

            # Per-seed figures for scaffold bins (optional)
            if not scaf_slices.empty:
                for metric in ["AUC", "AP", "MCC"]:
                    if metric in scaf_slices.columns and scaf_slices[metric].notna().any():
                        # simple per-seed plot
                        fig, ax = plt.subplots(figsize=(9.5, 5.6))
                        xlabels = scaf_slices["slice_bin"].astype(str).tolist()
                        yvals = scaf_slices[metric].astype(float).values
                        ax.plot(range(len(xlabels)), yvals, marker="o")
                        ax.set_xticks(range(len(xlabels)))
                        ax.set_xticklabels(xlabels, rotation=35, ha="right",
                                           fontfamily=cfg.font_family, fontweight="bold")
                        ax.set_ylabel(metric, fontfamily=cfg.font_family, fontweight="bold")
                        ax.set_title(f"{metric} vs Scaffold frequency – {model} – {seed_name}",
                                     fontfamily=cfg.font_family, fontweight="bold")
                        _bold_ticks(ax, cfg.font_family)
                        _save_svg(fig, err_dir / f"{metric.lower()}_vs_scaffoldfreq_{model}_{seed_name}.svg")

            all_long.append(long_df)
            seed_inputs.append({
                "model": model,
                "ad_file": str(ad_file),
                "ad_sha256": sha256_file(ad_file),
                "split_csv": str(split_csv),
                "split_sha256": sha256_file(split_csv),
                "long_out": str(long_out),
                "enriched_out": str(enriched_out),
            })

        # Per-seed manifest
        seed_manifest = {
            "seed_name": seed_name,
            "seed": seed,
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "config": asdict(cfg),
            "inputs": seed_inputs,
            "dedup_csv": str(dedup_csv),
            "dedup_sha256": sha256_file(dedup_csv),
            "outputs_dir": str(err_dir),
        }
        with open(err_dir / "error_slices_manifest.json", "w", encoding="utf-8") as f:
            json.dump(seed_manifest, f, indent=2)

    # Across-seeds aggregation
    if not all_long:
        raise SystemExit("No error-slice outputs were produced. Ensure Step-6 AD files exist.")

    df_all_long = pd.concat(all_long, ignore_index=True)
    out_all = reports / "05_error_slices_across_seeds.csv"
    df_all_long.to_csv(out_all, index=False)

    metric_cols = ["AUC", "AP", "MCC", "BalAcc"]
    keep = [c for c in metric_cols if c in df_all_long.columns]

    agg = (
        df_all_long.groupby(["model", "slice_type", "slice_bin"])[keep + ["n"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg.columns = (
        ["model", "slice_type", "slice_bin"]
        + [f"{a}_{b}" for a, b in agg.columns.tolist()[3:]]
    )
    out_ms = reports / "05_error_slices_mean_sd.csv"
    agg.to_csv(out_ms, index=False)

    # Manuscript-level figures: mean metric vs scaffold-frequency bins across seeds
    for model in sorted(df_all_long["model"].unique().tolist()):
        sub = agg[(agg["model"] == model) & (agg["slice_type"] == "scaffold_freq_trainval")].copy()
        if sub.empty:
            continue

        # Sort by left edge in label scaf_freq[a,b)
        def left_edge(lbl: str) -> int:
            try:
                s = lbl.split("[", 1)[1].split(",", 1)[0]
                return int(float(s))
            except Exception:
                return 0

        sub["left"] = sub["slice_bin"].astype(str).map(left_edge)
        sub = sub.sort_values("left").drop(columns=["left"])

        for metric in ["AUC", "AP", "MCC"]:
            mcol = f"{metric}_mean"
            if mcol not in sub.columns or sub[mcol].isna().all():
                continue
            plot_metric_vs_bins(
                sub[["slice_bin", mcol]].copy(),
                metric_mean_col=mcol,
                title=f"{metric} vs Scaffold frequency (train+val counts) – {model}",
                out_svg=figures_pub / f"error_{metric.lower()}_vs_scaffoldfreq_{model}.svg",
                font_family=cfg.font_family,
            )

    # Global manifest
    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "environment": environment_report(),
        "inputs": {
            "dedup_csv": str(dedup_csv),
            "dedup_sha256": sha256_file(dedup_csv),
            "ad_files_pattern": str(out_root / "eval_pub" / "seedX" / "ad" / "ad_scores_<MODEL>_test.csv"),
            "split_files_pattern": str(out_root / "splits" / "scaffold_seedX.csv"),
        },
        "outputs": [
            {"file": str(out_all), "sha256": sha256_file(out_all)},
            {"file": str(out_ms), "sha256": sha256_file(out_ms)},
        ],
        "figures_dir": str(figures_pub),
    }
    out_manifest = reports / "05_error_slices_manifest.json"
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDONE: Step-7 error slicing (similarity + properties + scaffold frequency) complete")
    print(f"- {out_all}")
    print(f"- {out_ms}")
    print(f"- Scaffold figures: {figures_pub}")
    print(f"- Manifest: {out_manifest}\n")


if __name__ == "__main__":
    main()
