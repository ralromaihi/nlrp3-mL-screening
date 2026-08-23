#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_screen_04_post_analysis_umap_ad_diversity.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

from sklearn.decomposition import PCA

# UMAP (install: umap-learn)
try:
    import umap
except Exception:
    umap = None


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
# Reproducibility
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# -----------------------------
# Robust NPZ loader (PATCH)
# -----------------------------
def load_npz_robust(path: Path) -> Any:
    """
    Tries allow_pickle=False first (preferred).
    If NPZ contains object arrays (e.g., ids saved as dtype=object), falls back to allow_pickle=True.
    """
    try:
        return np.load(path, allow_pickle=True)
    except ValueError as e:
        if "Object arrays cannot be loaded" in str(e):
            return np.load(path, allow_pickle=True)
        raise


# -----------------------------
# Fingerprint utilities
# -----------------------------
def np_to_bitvect_row(x01: np.ndarray) -> DataStructs.ExplicitBitVect:
    """
    Convert 0/1 uint8 array into RDKit ExplicitBitVect.
    """
    n = int(x01.size)
    bv = DataStructs.ExplicitBitVect(n)
    on = np.flatnonzero(x01.astype(np.uint8))
    for i in on:
        bv.SetBit(int(i))
    return bv


def build_bitvects(X01: np.ndarray) -> List[DataStructs.ExplicitBitVect]:
    return [np_to_bitvect_row(X01[i]) for i in range(X01.shape[0])]


def max_tanimoto_to_train(train_bvs: List[DataStructs.ExplicitBitVect],
                          query_bv: DataStructs.ExplicitBitVect) -> float:
    sims = DataStructs.BulkTanimotoSimilarity(query_bv, train_bvs)
    return float(max(sims)) if sims else 0.0


# -----------------------------
# Diversity selection (Butina)
# -----------------------------
def butina_diverse_pick(bvs: List[DataStructs.ExplicitBitVect],
                        scores: np.ndarray,
                        cutoff: float = 0.35,
                        k: int = 20) -> List[int]:
    """
    Cluster by distance = 1 - tanimoto, using Butina.
    Then pick top scoring compound per cluster, then take top-k clusters by score.
    cutoff: distance cutoff (so 0.35 means similarity 0.65).
    """
    n = len(bvs)
    if n == 0:
        return []

    # Condensed distance list required by Butina
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(bvs[i], bvs[:i])
        dists.extend([1.0 - s for s in sims])

    clusters = Butina.ClusterData(dists, nPts=n, distThresh=float(cutoff), isDistData=True)

    reps = []
    for cl in clusters:
        cl = list(cl)
        best = max(cl, key=lambda idx: float(scores[idx]))
        reps.append(best)

    reps = sorted(reps, key=lambda idx: float(scores[idx]), reverse=True)
    return reps[: int(k)]


# -----------------------------
# UMAP embedding + plotting (AD-colored + counts in legend)
# -----------------------------
def compute_umap_embedding(X: np.ndarray,
                           n_neighbors: int,
                           min_dist: float,
                           random_state: int = 1) -> np.ndarray:
    if umap is None:
        raise SystemExit("umap-learn is not installed. Install: pip install umap-learn")
    reducer = umap.UMAP(
        n_neighbors=int(n_neighbors),
        min_dist=float(min_dist),
        n_components=2,
        metric="euclidean",
        random_state=int(random_state),
    )
    return reducer.fit_transform(X)


def plot_umap(full_xy: np.ndarray,
              is_top: np.ndarray,
              in_domain: np.ndarray,
              out_svg: Path,
              font_family: str,
              title: str) -> None:
    """
    AD-colored UMAP:
    - Library points split into: in-domain vs out-of-domain
    - Top hits overlay on top (still marked as top)
    Legend includes counts (library + top + in/out AD).
    """
    mask_top = np.asarray(is_top).astype(bool)
    mask_in = np.asarray(in_domain).astype(bool)
    mask_out = ~mask_in

    # Base library (exclude top from base layers to avoid double-plotting)
    base_out = (~mask_top) & mask_out
    base_in = (~mask_top) & mask_in

    # Top overlay split by AD
    top_out = mask_top & mask_out
    top_in = mask_top & mask_in

    fig, ax = plt.subplots(figsize=(9.0, 6.8))

    # plot order: out-of-domain first, then in-domain, then top overlays
    ax.scatter(
        full_xy[base_out, 0], full_xy[base_out, 1],
        s=8, alpha=0.25,
        label=f"Library (out of AD) (N={int(base_out.sum())})"
    )
    ax.scatter(
        full_xy[base_in, 0], full_xy[base_in, 1],
        s=8, alpha=0.40,
        label=f"Library (in AD) (N={int(base_in.sum())})"
    )
    ax.scatter(
        full_xy[top_out, 0], full_xy[top_out, 1],
        s=26, alpha=0.95, marker="X",
        label=f"Top hits (out of AD) (N={int(top_out.sum())})"
    )
    ax.scatter(
        full_xy[top_in, 0], full_xy[top_in, 1],
        s=26, alpha=0.95, marker="o",
        label=f"Top hits (in AD) (N={int(top_in.sum())})"
    )

    ax.set_xlabel("UMAP-1", fontfamily=font_family, fontweight="bold")
    ax.set_ylabel("UMAP-2", fontfamily=font_family, fontweight="bold")
    ax.set_title(title, fontfamily=font_family, fontweight="bold")
    ax.legend(frameon=False, prop={"family": font_family, "weight": "bold"})
    _bold_ticks(ax, font_family)
    _save_svg(fig, out_svg)


# -----------------------------
# Config
# -----------------------------
@dataclass
class Step12Config:
    out_root: str
    seed: int
    topn: int
    ad_threshold: float
    diverse_k: int
    butina_dist_cutoff: float
    umap_neighbors: int
    umap_min_dist: float
    umap_sample: int
    random_state: int
    font_family: str
    created_utc: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seed", type=int, default=1, help="Which split seed defines TRAIN+VAL for AD (seed1 recommended)")
    ap.add_argument("--topn", type=int, default=200)
    ap.add_argument("--ad_threshold", type=float, default=0.35)
    ap.add_argument("--diverse_k", type=int, default=20)
    ap.add_argument("--butina_dist_cutoff", type=float, default=0.35, help="Distance cutoff (1 - tanimoto)")
    ap.add_argument("--umap_neighbors", type=int, default=25)
    ap.add_argument("--umap_min_dist", type=float, default=0.10)
    ap.add_argument("--umap_sample", type=int, default=60000, help="Subsample size for UMAP plot; 0 disables subsampling")
    ap.add_argument("--random_state", type=int, default=1)
    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    apply_pub_style(args.font_family)

    cfg = Step12Config(
        out_root=str(out_root),
        seed=int(args.seed),
        topn=int(args.topn),
        ad_threshold=float(args.ad_threshold),
        diverse_k=int(args.diverse_k),
        butina_dist_cutoff=float(args.butina_dist_cutoff),
        umap_neighbors=int(args.umap_neighbors),
        umap_min_dist=float(args.umap_min_dist),
        umap_sample=int(args.umap_sample),
        random_state=int(args.random_state),
        font_family=str(args.font_family),
        created_utc=datetime.utcnow().isoformat() + "Z",
    )

    # Paths
    dedup_csv = out_root / "data" / "03_dedup.csv"
    feat_cfg_json = out_root / "features" / "feature_config.json"
    screen_ref = out_root / "screen" / "01_screen_refined.csv"
    screen_fp = out_root / "screen" / "02_fp_screen.npz"
    screen_pred = out_root / "screen" / "03_screen_predictions.csv"
    split_csv = out_root / "splits" / f"scaffold_seed{cfg.seed}.csv"

    fig_dir = out_root / "screen" / "figures_pub"
    rep_dir = out_root / "screen" / "reports"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    for p in [dedup_csv, feat_cfg_json, screen_ref, screen_fp, screen_pred, split_csv]:
        if not p.exists():
            raise SystemExit(f"Missing: {p}")

    # Load training FP cache from feature_config.json
    feat_cfg = read_json(feat_cfg_json)
    fp_cache = Path(feat_cfg.get("fp_cache", ""))
    if not fp_cache.is_absolute():
        fp_cache = (out_root / fp_cache).resolve()
    if not fp_cache.exists():
        raise SystemExit(f"Fingerprint cache not found: {fp_cache}")

    train_npz = load_npz_robust(fp_cache)
    if "X" not in train_npz.files:
        raise SystemExit(f"Missing 'X' in train fingerprint cache: {fp_cache}")
    X_train_full = train_npz["X"].astype(np.uint8)

    # split defines which rows are train/val/test for the SAME order as X_train_full
    s = pd.read_csv(split_csv)
    if "split" not in s.columns:
        raise SystemExit(f"Bad split file (no 'split'): {split_csv}")
    if len(s) != X_train_full.shape[0]:
        raise SystemExit(f"Row mismatch: split rows {len(s)} != train X rows {X_train_full.shape[0]}")

    idx_trval = np.where(s["split"].astype(str).isin(["train", "val"]).values)[0]
    X_trval = X_train_full[idx_trval]

    # Convert train+val to bitvects once
    train_bvs = build_bitvects(X_trval)

    # Load screening fingerprints (robust to object-type ids)
    scr_npz = load_npz_robust(screen_fp)

    if "X" not in scr_npz.files or "ids" not in scr_npz.files:
        raise SystemExit(f"Missing keys in {screen_fp} (expected: X, ids)")

    X_scr = np.asarray(scr_npz["X"]).astype(np.uint8)
    scr_ids = np.asarray(scr_npz["ids"]).astype(str)

    # Load screening predictions
    pred = pd.read_csv(screen_pred)
    required_cols = {"public_id", "score_mean"}
    missing = required_cols - set(pred.columns)
    if missing:
        raise SystemExit(f"Missing required columns in {screen_pred}: {missing}")

    # Ensure predictions aligned to scr_ids
    if len(pred) != X_scr.shape[0]:
        raise SystemExit("Row mismatch between screening predictions and screening fingerprints")
    if not np.all(pred["public_id"].astype(str).values == scr_ids):
        pred = pred.set_index("public_id").loc[scr_ids].reset_index()

    # Identify Top-N by ensemble score
    pred_sorted = pred.sort_values("score_mean", ascending=False).reset_index(drop=True)
    top_ids = set(pred_sorted.head(cfg.topn)["public_id"].astype(str).tolist())
    is_top = pred["public_id"].astype(str).isin(top_ids).values

    # -----------------------------
    # A) Applicability Domain for ALL screening (max Tanimoto to train+val)
    # -----------------------------
    print("Computing AD similarity (max Tanimoto to train+val)...")
    sims = np.zeros((X_scr.shape[0],), dtype=np.float32)
    for i in range(X_scr.shape[0]):
        bv = np_to_bitvect_row(X_scr[i])
        sims[i] = max_tanimoto_to_train(train_bvs, bv)

    pred["ad_max_tanimoto_trainval"] = sims
    pred["in_domain"] = (pred["ad_max_tanimoto_trainval"].values >= cfg.ad_threshold).astype(int)

    out_ad = out_root / "screen" / "04_screen_with_ad.csv"
    pred.to_csv(out_ad, index=False)

    # Top hits in-domain
    top = pred_sorted.copy()
    top = top.merge(pred[["public_id", "ad_max_tanimoto_trainval", "in_domain"]], on="public_id", how="left")
    top_in = top[(top["public_id"].astype(str).isin(top_ids)) & (top["in_domain"] == 1)].copy()
    out_top_in = out_root / "screen" / "04_top_hits_in_domain.csv"
    top_in.sort_values("score_mean", ascending=False).to_csv(out_top_in, index=False)

    # -----------------------------
    # B) Diversity selection (on Top-N in-domain)
    # -----------------------------
    print("Selecting diverse representatives (Butina clustering)...")
    topN_df = pred_sorted.head(cfg.topn).copy()
    topN_df = topN_df.merge(pred[["public_id", "in_domain"]], on="public_id", how="left")
    topN_df = topN_df[topN_df["in_domain"] == 1].copy()

    top_ids_list = topN_df["public_id"].astype(str).values.tolist()
    idx_map = {pid: i for i, pid in enumerate(scr_ids.tolist())}
    top_idx = [idx_map[pid] for pid in top_ids_list]
    X_top = X_scr[top_idx]
    bvs_top = build_bitvects(X_top)
    scores_top = topN_df["score_mean"].astype(float).values

    pick_local = butina_diverse_pick(
        bvs=bvs_top,
        scores=scores_top,
        cutoff=cfg.butina_dist_cutoff,
        k=cfg.diverse_k,
    )
    diverse_df = topN_df.iloc[pick_local].copy()
    out_diverse = out_root / "screen" / "04_top_hits_diverse.csv"
    diverse_df.sort_values("score_mean", ascending=False).to_csv(out_diverse, index=False)

    # -----------------------------
    # C) UMAP (full library + highlight Top-N) with AD coloring
    # -----------------------------
    print("Computing UMAP embedding for visualization...")
    n = X_scr.shape[0]
    rng = np.random.default_rng(cfg.random_state)

    if cfg.umap_sample and n > cfg.umap_sample:
        idx_top = np.where(is_top)[0]
        remaining = np.where(~is_top)[0]
        k = max(cfg.umap_sample - idx_top.size, 0)
        idx_rest = rng.choice(remaining, size=min(k, remaining.size), replace=False) if k > 0 else np.array([], dtype=int)
        idx_vis = np.unique(np.concatenate([idx_top, idx_rest]))
    else:
        idx_vis = np.arange(n, dtype=int)

    X_vis = X_scr[idx_vis].astype(np.float32)
    is_top_vis = is_top[idx_vis]
    in_domain_all = pred["in_domain"].astype(int).values
    in_domain_vis = in_domain_all[idx_vis].astype(bool)

    # PCA->50 for UMAP speed
    X_scaled = X_vis
    pca_dim = min(50, X_scaled.shape[1], X_scaled.shape[0] - 1) if X_scaled.shape[0] > 2 else 2
    if pca_dim >= 2:
        pca = PCA(n_components=pca_dim, random_state=cfg.random_state)
        X_pca = pca.fit_transform(X_scaled)
    else:
        X_pca = X_scaled

    xy = compute_umap_embedding(
        X=X_pca,
        n_neighbors=cfg.umap_neighbors,
        min_dist=cfg.umap_min_dist,
        random_state=cfg.random_state,
    )

    out_umap = fig_dir / "umap_full_top.svg"
    plot_umap(
        full_xy=xy,
        is_top=is_top_vis,
        in_domain=in_domain_vis,
        out_svg=out_umap,
        font_family=cfg.font_family,
        title=f"UMAP of screening library (Top-{cfg.topn} highlighted; AD colored)",
    )

    # -----------------------------
    # Manifest
    # -----------------------------
    manifest: Dict[str, Any] = {
        "created_utc": cfg.created_utc,
        "config": asdict(cfg),
        "inputs": {
            "dedup_csv": {"path": str(dedup_csv), "sha256": sha256_file(dedup_csv)},
            "feature_config_json": {"path": str(feat_cfg_json), "sha256": sha256_file(feat_cfg_json)},
            "fp_cache": {"path": str(fp_cache), "sha256": sha256_file(fp_cache)},
            "split_csv": {"path": str(split_csv), "sha256": sha256_file(split_csv)},
            "screen_refined_csv": {"path": str(screen_ref), "sha256": sha256_file(screen_ref)},
            "screen_fp_npz": {"path": str(screen_fp), "sha256": sha256_file(screen_fp)},
            "screen_predictions_csv": {"path": str(screen_pred), "sha256": sha256_file(screen_pred)},
        },
        "outputs": {
            "screen_with_ad_csv": {"path": str(out_ad), "sha256": sha256_file(out_ad)},
            "top_hits_in_domain_csv": {"path": str(out_top_in), "sha256": sha256_file(out_top_in)},
            "top_hits_diverse_csv": {"path": str(out_diverse), "sha256": sha256_file(out_diverse)},
            "umap_svg": {"path": str(out_umap), "sha256": sha256_file(out_umap)},
        },
        "counts": {
            "n_screen": int(n),
            "n_visualized_umap": int(len(idx_vis)),
            "n_top": int(cfg.topn),
            "n_in_domain_total": int(pred["in_domain"].sum()),
            "n_top_in_domain": int(top_in.shape[0]),
            "n_diverse_selected": int(diverse_df.shape[0]),
        }
    }
    (rep_dir / "screen_post_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Step-12 post-screening analysis complete")
    print(f"- {out_ad}")
    print(f"- {out_top_in}")
    print(f"- {out_diverse}")
    print(f"- {out_umap}")
    print(f"- {rep_dir / 'screen_post_manifest.json'}\n")


if __name__ == "__main__":
    main()
