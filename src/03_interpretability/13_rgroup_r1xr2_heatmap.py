#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14b_rgroup_r1xr2_heatmap.py

Create a heatmap-style SAR table of (R1 label × R2 label) with mean score and counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem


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
    mpl.rcParams["xtick.labelsize"] = 12
    mpl.rcParams["ytick.labelsize"] = 12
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
# Helpers
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rgroup_label_from_smiles(smi: Optional[str]) -> str:
    if smi is None:
        return "NONE"
    smi = str(smi).strip()
    if smi == "" or smi.lower() == "nan":
        return "NONE"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "INVALID"
    return Chem.MolToSmiles(m, isomericSmiles=False)


def shorten_label(label: str, max_len: int = 18) -> str:
    return label if len(label) <= max_len else (label[:max_len] + "...")


# -----------------------------
# Config
# -----------------------------
@dataclass
class HeatmapConfig:
    out_root: str
    min_count: int
    top_labels: int
    font_family: str
    created_utc: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--min_count", type=int, default=3, help="Cells with count < min_count are masked in the heatmap")
    ap.add_argument("--top_labels", type=int, default=20, help="Max number of R1 and R2 labels to keep (by frequency)")
    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    apply_pub_style(args.font_family)

    cfg = HeatmapConfig(
        out_root=str(out_root),
        min_count=int(args.min_count),
        top_labels=int(args.top_labels),
        font_family=str(args.font_family),
        created_utc=datetime.utcnow().isoformat() + "Z",
    )

    rg_dir = out_root / "interpretability" / "rgroups"
    in_csv = rg_dir / "02_rgroup_assignments.csv"
    if not in_csv.exists():
        raise SystemExit(f"Missing: {in_csv} (run Step-14 first)")

    df = pd.read_csv(in_csv)
    for col in ["R1", "R2", "score_mean"]:
        if col not in df.columns:
            raise SystemExit(f"{in_csv} missing required column: {col}")

    df["R1_label"] = df["R1"].map(rgroup_label_from_smiles)
    df["R2_label"] = df["R2"].map(rgroup_label_from_smiles)
    df["score_mean"] = pd.to_numeric(df["score_mean"], errors="coerce")

    df = df.dropna(subset=["score_mean"]).copy()

    # Keep top labels by frequency to avoid huge heatmaps
    top_r1 = df["R1_label"].value_counts().head(cfg.top_labels).index.tolist()
    top_r2 = df["R2_label"].value_counts().head(cfg.top_labels).index.tolist()
    df2 = df[df["R1_label"].isin(top_r1) & df["R2_label"].isin(top_r2)].copy()

    # Pivot tables: mean score and counts
    mean_tbl = df2.pivot_table(index="R1_label", columns="R2_label", values="score_mean", aggfunc="mean")

    # IMPORTANT: counts should be 0 where no combination exists
    cnt_tbl = df2.pivot_table(index="R1_label", columns="R2_label", values="score_mean", aggfunc="count", fill_value=0)

    # Align counts to mean table shape
    cnt_tbl = cnt_tbl.reindex(index=mean_tbl.index, columns=mean_tbl.columns, fill_value=0)

    out_mean = rg_dir / "05_R1xR2_mean_score.csv"
    out_cnt = rg_dir / "05_R1xR2_counts.csv"
    mean_tbl.to_csv(out_mean)
    cnt_tbl.to_csv(out_cnt)

    # Mask low-count or NaN mean cells for plotting
    mean_mat = mean_tbl.values.astype(float)
    cnt_mat = cnt_tbl.values.astype(float)

    mask = (cnt_mat < cfg.min_count) | np.isnan(mean_mat)
    mean_mat_masked = np.ma.array(mean_mat, mask=mask)

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    im = ax.imshow(mean_mat_masked, aspect="auto")

    xlabels = [shorten_label(str(c)) for c in mean_tbl.columns.tolist()]
    ylabels = [shorten_label(str(r)) for r in mean_tbl.index.tolist()]
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontfamily=cfg.font_family, fontweight="bold")
    ax.set_yticklabels(ylabels, fontfamily=cfg.font_family, fontweight="bold")

    ax.set_xlabel("R2 substituent", fontfamily=cfg.font_family, fontweight="bold")
    ax.set_ylabel("R1 substituent", fontfamily=cfg.font_family, fontweight="bold")
    ax.set_title(
        f"R1 × R2 mean screening score (masked if n<{cfg.min_count})",
        fontfamily=cfg.font_family,
        fontweight="bold",
    )

    _bold_ticks(ax, cfg.font_family)

    # Annotate (skip masked / missing)
    n_cells = mean_mat.shape[0] * mean_mat.shape[1]
    do_annot = n_cells <= 400
    if do_annot:
        for i in range(mean_mat.shape[0]):
            for j in range(mean_mat.shape[1]):
                if mask[i, j]:
                    continue
                c = cnt_mat[i, j]
                m = mean_mat[i, j]
                if not np.isfinite(c) or not np.isfinite(m) or c <= 0:
                    continue
                ax.text(
                    j,
                    i,
                    f"{m:.2f}\n(n={int(c)})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontfamily=cfg.font_family,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Mean score", fontfamily=cfg.font_family, fontweight="bold")

    out_svg = rg_dir / "05_R1xR2_heatmap.svg"
    _save_svg(fig, out_svg)

    manifest: Dict[str, Any] = {
        "created_utc": cfg.created_utc,
        "config": asdict(cfg),
        "inputs": {
            "rgroup_assignments_csv": {"path": str(in_csv), "sha256": sha256_file(in_csv)},
        },
        "outputs": {
            "mean_score_csv": {"path": str(out_mean), "sha256": sha256_file(out_mean)},
            "counts_csv": {"path": str(out_cnt), "sha256": sha256_file(out_cnt)},
            "heatmap_svg": {"path": str(out_svg), "sha256": sha256_file(out_svg)},
        },
        "notes": [
            "Heatmap uses top labels by frequency (top_labels).",
            "Cells with count < min_count or missing combinations are masked in the plot.",
        ],
    }
    (rg_dir / "05_R1xR2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: R1×R2 heatmap generated")
    print(f"- {out_mean}")
    print(f"- {out_cnt}")
    print(f"- {out_svg}")
    print(f"- {rg_dir / '05_R1xR2_manifest.json'}\n")


if __name__ == "__main__":
    main()
