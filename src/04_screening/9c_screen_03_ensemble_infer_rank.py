#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11c_screen_03_ensemble_infer_rank.py

"""

from __future__ import annotations

import argparse, json, hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_best_model(out_root: Path) -> str:
    p = out_root / "reports" / "03_best_model_by_mean_auc.csv"
    if not p.exists():
        raise SystemExit(f"Missing: {p}")
    df = pd.read_csv(p)
    if df.empty or "model" not in df.columns:
        raise SystemExit(f"Bad: {p}")
    return str(df.iloc[0]["model"])


def find_model_file(seed_dir: Path, model: str) -> Path:
    candidates = [
        seed_dir / f"model_{model}.joblib",
        seed_dir / f"model_{model}.pkl",
        seed_dir / "models" / f"{model}.joblib",
        seed_dir / "models" / f"{model}.pkl",
        seed_dir / "models" / f"model_{model}.joblib",
        seed_dir / "models" / f"model_{model}.pkl",
        seed_dir / f"{model}.joblib",
        seed_dir / f"{model}.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    hits = list(seed_dir.rglob("*.joblib")) + list(seed_dir.rglob("*.pkl"))
    for p in hits:
        if model.lower() in p.name.lower():
            return p
    raise FileNotFoundError(f"Model file not found for {model} in {seed_dir}")


def predict_prob(mdl, X: np.ndarray) -> np.ndarray:
    if hasattr(mdl, "predict_proba"):
        p = mdl.predict_proba(X)
        if p.ndim == 2 and p.shape[1] >= 2:
            return p[:, 1]
        return p.ravel()
    if hasattr(mdl, "decision_function"):
        s = mdl.decision_function(X)
        # map to (0,1) via logistic for comparability
        return 1.0 / (1.0 + np.exp(-s))
    y = mdl.predict(X)
    y = np.asarray(y).astype(float).ravel()
    # if already 0/1, keep; else squash
    if np.nanmin(y) >= 0 and np.nanmax(y) <= 1:
        return y
    return 1.0 / (1.0 + np.exp(-y))


def _load_npz_robust(fp_npz: Path) -> Any:
    """
    Robust loader:
    - tries allow_pickle=False (preferred)
    - if the file contains object arrays (e.g., ids stored as dtype=object), falls back to allow_pickle=True
    """
    try:
        return np.load(fp_npz, allow_pickle=False)
    except ValueError as e:
        msg = str(e)
        if "Object arrays cannot be loaded" in msg:
            return np.load(fp_npz, allow_pickle=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--model", default=None, help="If omitted, use best model from reports/03_best_model_by_mean_auc.csv")
    ap.add_argument("--topn", type=int, default=200)
    ap.add_argument("--font_family", default="Times New Roman")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    apply_pub_style(args.font_family)

    screen_dir = out_root / "screen"
    rep_dir = screen_dir / "reports"
    fig_dir = screen_dir / "figures_pub"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = args.model if args.model is not None else detect_best_model(out_root)

    ref_csv = screen_dir / "01_screen_refined.csv"
    fp_npz = screen_dir / "02_fp_screen.npz"
    if not ref_csv.exists():
        raise SystemExit(f"Missing: {ref_csv} (run 11A)")
    if not fp_npz.exists():
        raise SystemExit(f"Missing: {fp_npz} (run 11B)")

    ref = pd.read_csv(ref_csv)

    # -------- PATCH: robust NPZ loading (fixes allow_pickle=False crash) --------
    npz = _load_npz_robust(fp_npz)
    # ---------------------------------------------------------------------------

    X = npz["X"].astype(np.float32)

    # ids are not used downstream, but keep them for compatibility if present
    ids = None
    if "ids" in npz.files:
        try:
            ids = np.asarray(npz["ids"]).astype(str)
        except Exception:
            ids = None

    if len(ref) != X.shape[0]:
        raise SystemExit("Row mismatch between 01_screen_refined.csv and 02_fp_screen.npz")

    eval_pub = out_root / "eval_pub"

    per_seed = []
    model_files = []
    for seed in args.seeds:
        seed_name = f"seed{seed}"
        seed_dir = eval_pub / seed_name
        mf = find_model_file(seed_dir, model)
        mdl = joblib.load(mf)
        p = predict_prob(mdl, X)
        per_seed.append(p)
        model_files.append((seed_name, mf))

    P = np.vstack(per_seed)  # (n_seeds, N)
    p_mean = np.mean(P, axis=0)
    p_sd = np.std(P, axis=0, ddof=1) if P.shape[0] > 1 else np.zeros_like(p_mean)

    out_pred = ref.copy()
    out_pred["score_mean"] = p_mean
    out_pred["score_sd"] = p_sd
    for i, seed in enumerate(args.seeds):
        out_pred[f"score_seed{seed}"] = P[i, :]

    out_all = screen_dir / "03_screen_predictions.csv"
    out_pred.to_csv(out_all, index=False)

    out_top = screen_dir / "03_screen_top_hits.csv"
    out_pred.sort_values("score_mean", ascending=False).head(int(args.topn)).to_csv(out_top, index=False)

    # Histogram
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    ax.hist(out_pred["score_mean"].astype(float).values, bins=50)
    ax.set_xlabel("Ensemble score (mean probability)", fontfamily=args.font_family, fontweight="bold")
    ax.set_ylabel("Count", fontfamily=args.font_family, fontweight="bold")
    ax.set_title(f"Screening score distribution – {model}", fontfamily=args.font_family, fontweight="bold")
    _bold_ticks(ax, args.font_family)
    _save_svg(fig, fig_dir / "screen_score_hist.svg")

    manifest: Dict[str, Any] = {
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "out_root": str(out_root),
        "model": model,
        "seeds": args.seeds,
        "inputs": {
            "screen_refined_csv": str(ref_csv),
            "screen_refined_sha256": sha256_file(ref_csv),
            "fp_screen_npz": str(fp_npz),
            "fp_screen_sha256": sha256_file(fp_npz),
            "model_files": [{"seed": s, "path": str(p), "sha256": sha256_file(p)} for s, p in model_files],
        },
        "outputs": {
            "predictions_csv": str(out_all),
            "predictions_sha256": sha256_file(out_all),
            "top_hits_csv": str(out_top),
            "top_hits_sha256": sha256_file(out_top),
            "hist_svg": str(fig_dir / "screen_score_hist.svg"),
        },
        "topn": int(args.topn),
    }
    (rep_dir / "screen_infer_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Screening inference complete")
    print(f"- {out_all}")
    print(f"- {out_top}")
    print(f"- {fig_dir / 'screen_score_hist.svg'}")
    print(f"- {rep_dir / 'screen_infer_manifest.json'}\n")


if __name__ == "__main__":
    main()
