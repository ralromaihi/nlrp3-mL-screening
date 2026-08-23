#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_applicability_domain_tanimoto.py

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

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
)

# RDKit for fast Tanimoto
from rdkit import DataStructs
from rdkit.DataStructs.cDataStructs import ExplicitBitVect


# -----------------------------
# Helpers: reproducibility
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
        "rdkit": _safe_cmd(["python", "-c", "import rdkit; print(rdkit.__version__)"]),
        "sklearn": _safe_cmd(["python", "-c", "import sklearn; print(sklearn.__version__)"]),
    }


# -----------------------------
# Fingerprint utilities
# -----------------------------
def npbits_to_rdkit_bv(bits01: np.ndarray) -> ExplicitBitVect:
    """
    Convert a 0/1 numpy vector (length n_bits) to RDKit ExplicitBitVect.
    """
    n_bits = int(bits01.shape[0])
    bv = ExplicitBitVect(n_bits)
    onbits = np.flatnonzero(bits01 > 0.5)
    for b in onbits.tolist():
        bv.SetBit(int(b))
    return bv


def build_bv_list(X: np.ndarray, n_bits: int) -> List[ExplicitBitVect]:
    """
    X is float32 array with 0/1 values; convert each row to ExplicitBitVect.
    """
    out: List[ExplicitBitVect] = []
    for i in range(X.shape[0]):
        out.append(npbits_to_rdkit_bv(X[i],))
    return out


def _to_bv_list(X: np.ndarray) -> List[ExplicitBitVect]:
    n_bits = int(X.shape[1])
    out: List[ExplicitBitVect] = []
    for i in range(X.shape[0]):
        bv = ExplicitBitVect(n_bits)
        onbits = np.flatnonzero(X[i] > 0.5)
        for b in onbits.tolist():
            bv.SetBit(int(b))
        out.append(bv)
    return out


def tanimoto_max_and_topk_mean(
    test_bvs: List[ExplicitBitVect],
    train_bvs: List[ExplicitBitVect],
    topk: int,
    chunk_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each test fingerprint, compute:
      - max similarity to all train_bvs
      - mean of top-k similarities to all train_bvs

    Uses RDKit BulkTanimotoSimilarity (fast in C++).
    """
    n_test = len(test_bvs)
    sim_max = np.zeros(n_test, dtype=np.float32)
    sim_topk_mean = np.zeros(n_test, dtype=np.float32)

    topk = max(1, int(topk))
    chunk_size = max(1, int(chunk_size))

    for i0 in range(0, n_test, chunk_size):
        i1 = min(n_test, i0 + chunk_size)
        for i in range(i0, i1):
            sims = DataStructs.BulkTanimotoSimilarity(test_bvs[i], train_bvs)
            # sims is a Python list of floats
            if len(sims) == 0:
                sim_max[i] = 0.0
                sim_topk_mean[i] = 0.0
                continue
            sims_arr = np.asarray(sims, dtype=np.float32)
            sim_max[i] = float(sims_arr.max())
            if topk >= sims_arr.size:
                sim_topk_mean[i] = float(sims_arr.mean())
            else:
                # partial sort for top-k
                idx = np.argpartition(sims_arr, -topk)[-topk:]
                sim_topk_mean[i] = float(sims_arr[idx].mean())

    return sim_max, sim_topk_mean


# -----------------------------
# Metrics by subset
# -----------------------------
def subset_metrics(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, Any]:
    if y_true.size == 0:
        return {"n": 0, "AUC": None, "AP": None, "MCC": None, "BalAcc": None}
    # AUC requires both classes
    auc = None
    ap = None
    if np.unique(y_true).size >= 2:
        auc = float(roc_auc_score(y_true, y_score))
        ap = float(average_precision_score(y_true, y_score))
    y_hat = (y_score >= thr).astype(int)
    mcc = float(matthews_corrcoef(y_true, y_hat)) if np.unique(y_true).size >= 2 else None
    bal = float(balanced_accuracy_score(y_true, y_hat)) if np.unique(y_true).size >= 2 else None
    return {"n": int(y_true.size), "AUC": auc, "AP": ap, "MCC": mcc, "BalAcc": bal}


# -----------------------------
# Config
# -----------------------------
@dataclass
class ADConfig:
    out_root: str
    seeds: List[int]
    models: Optional[List[str]]
    ad_threshold: float
    topk: int
    chunk_size: int
    threshold_for_cm: float


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="e.g., QSAR_ML_Project")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=None, help="Optional explicit model list")
    ap.add_argument("--ad_threshold", type=float, default=0.35, help="Similarity threshold for in-domain")
    ap.add_argument("--topk", type=int, default=5, help="Mean of top-K similarities")
    ap.add_argument("--chunk_size", type=int, default=256, help="Chunking over test molecules")
    ap.add_argument("--threshold_for_cm", type=float, default=0.5, help="Probability threshold for MCC/BalAcc")
    args = ap.parse_args()

    cfg = ADConfig(
        out_root=str(Path(args.out_root).resolve()),
        seeds=args.seeds,
        models=args.models if args.models and len(args.models) > 0 else None,
        ad_threshold=float(args.ad_threshold),
        topk=int(args.topk),
        chunk_size=int(args.chunk_size),
        threshold_for_cm=float(args.threshold_for_cm),
    )

    out_root = Path(cfg.out_root)
    reports = out_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    # Load fingerprint cache from feature_config.json
    feat_cfg_path = out_root / "features" / "feature_config.json"
    if not feat_cfg_path.exists():
        raise SystemExit(f"Missing feature config: {feat_cfg_path} (run Script-02 first)")

    feat_cfg = json.loads(feat_cfg_path.read_text(encoding="utf-8"))
    fp_cache = Path(feat_cfg["fp_cache"])
    if not fp_cache.is_absolute():
        fp_cache = (out_root / fp_cache).resolve()
    if not fp_cache.exists():
        raise SystemExit(f"Missing fingerprint cache: {fp_cache}")

    npz = np.load(fp_cache)
    X_full = npz["X"]  # float32 0/1
    # y_full = npz["y"]  # not needed here

    # Convert to RDKit bit-vectors once (used by all seeds)
    print("Converting fingerprints to RDKit bit-vectors (one-time)...")
    bvs_full = _to_bv_list(X_full)
    print(f"Done: {len(bvs_full)} fingerprints.\n")

    all_seed_summary_rows = []

    # Determine model list (if not provided): read from seed1 metrics
    eval_pub = out_root / "eval_pub"
    if cfg.models is None:
        seed1_metrics = eval_pub / f"seed{cfg.seeds[0]}" / "metrics_models.csv"
        if not seed1_metrics.exists():
            raise SystemExit(f"Missing metrics to auto-detect models: {seed1_metrics}")
        cfg.models = sorted(pd.read_csv(seed1_metrics)["model"].unique().tolist())

    models = cfg.models

    # Per seed
    for seed in cfg.seeds:
        seed_name = f"seed{seed}"
        seed_dir = eval_pub / seed_name
        split_csv = out_root / "splits" / f"scaffold_seed{seed}.csv"
        if not split_csv.exists():
            raise SystemExit(f"Missing split file: {split_csv}")

        split_df = pd.read_csv(split_csv)
        if "split" not in split_df.columns:
            raise SystemExit(f"'split' column missing in: {split_csv}")

        if len(split_df) != len(bvs_full):
            raise SystemExit(
                f"Row mismatch: {split_csv} rows ({len(split_df)}) != fingerprint rows ({len(bvs_full)}). "
                "Do not modify dataset after splits/features were created."
            )

        split_labels = split_df["split"].astype(str).values
        idx_train = np.where(split_labels == "train")[0]
        idx_val = np.where(split_labels == "val")[0]
        idx_test = np.where(split_labels == "test")[0]
        idx_trval = np.concatenate([idx_train, idx_val])

        train_bvs = [bvs_full[i] for i in idx_trval]
        test_bvs = [bvs_full[i] for i in idx_test]

        # Compute similarity stats for this seed (independent of model)
        print(f"[{seed_name}] Computing AD similarity for test set vs train+val ...")
        sim_max, sim_topk_mean = tanimoto_max_and_topk_mean(
            test_bvs=test_bvs,
            train_bvs=train_bvs,
            topk=cfg.topk,
            chunk_size=cfg.chunk_size,
        )
        in_domain = (sim_max >= cfg.ad_threshold).astype(int)

        # Prepare AD folder
        ad_dir = seed_dir / "ad"
        ad_dir.mkdir(parents=True, exist_ok=True)

        # Save a seed-level AD base table (no model predictions)
        base_ad = pd.DataFrame({
            "idx": idx_test.astype(int),
            "sim_max": sim_max.astype(float),
            "sim_topk_mean": sim_topk_mean.astype(float),
            "in_domain": in_domain.astype(int),
        })
        base_ad.to_csv(ad_dir / "ad_scores_base_test.csv", index=False)

        # Evaluate each model with AD stratification
        seed_model_rows = []

        for model in models:
            pred_path = seed_dir / f"predictions_{model}_test.csv"
            if not pred_path.exists():
                print(f"[WARN] missing predictions for {seed_name} {model}: {pred_path}")
                continue

            pred = pd.read_csv(pred_path)
            if not {"y_true", "y_pred"}.issubset(pred.columns):
                raise SystemExit(f"Bad predictions file: {pred_path} (expected y_true,y_pred)")

            y_true = pred["y_true"].astype(int).values
            y_pred = pred["y_pred"].astype(float).values

            if len(y_true) != len(idx_test):
                raise SystemExit(
                    f"Prediction length mismatch for {seed_name} {model}: "
                    f"{len(y_true)} != n_test({len(idx_test)})."
                )

            out_df = base_ad.copy()
            out_df["y_true"] = y_true
            out_df["y_pred"] = y_pred
            out_df.to_csv(ad_dir / f"ad_scores_{model}_test.csv", index=False)

            # Metrics overall and stratified
            overall = subset_metrics(y_true, y_pred, thr=cfg.threshold_for_cm)
            in_m = subset_metrics(y_true[in_domain == 1], y_pred[in_domain == 1], thr=cfg.threshold_for_cm)
            out_m = subset_metrics(y_true[in_domain == 0], y_pred[in_domain == 0], thr=cfg.threshold_for_cm)

            row = {
                "seed_name": seed_name,
                "seed": seed,
                "model": model,
                "ad_threshold": cfg.ad_threshold,
                "topk": cfg.topk,
                "n_test": int(len(y_true)),
                "n_in_domain": int(np.sum(in_domain == 1)),
                "n_out_domain": int(np.sum(in_domain == 0)),
                "AUC_test": overall["AUC"],
                "AP_test": overall["AP"],
                "MCC_test": overall["MCC"],
                "BalAcc_test": overall["BalAcc"],
                "AUC_in_domain": in_m["AUC"],
                "AP_in_domain": in_m["AP"],
                "MCC_in_domain": in_m["MCC"],
                "BalAcc_in_domain": in_m["BalAcc"],
                "AUC_out_domain": out_m["AUC"],
                "AP_out_domain": out_m["AP"],
                "MCC_out_domain": out_m["MCC"],
                "BalAcc_out_domain": out_m["BalAcc"],
                "pred_file": str(pred_path),
                "pred_sha256": sha256_file(pred_path),
            }
            seed_model_rows.append(row)
            all_seed_summary_rows.append(row)

        # Save per-seed AD summary
        if len(seed_model_rows) > 0:
            pd.DataFrame(seed_model_rows).to_csv(ad_dir / "ad_summary_by_model.csv", index=False)

        # Save per-seed manifest
        seed_manifest = {
            "seed_name": seed_name,
            "seed": seed,
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "feature_config": str(feat_cfg_path),
            "fp_cache": str(fp_cache),
            "fp_sha256": sha256_file(fp_cache),
            "split_csv": str(split_csv),
            "split_sha256": sha256_file(split_csv),
            "ad_threshold": cfg.ad_threshold,
            "topk": cfg.topk,
            "chunk_size": cfg.chunk_size,
            "threshold_for_cm": cfg.threshold_for_cm,
            "models": models,
            "outputs": {
                "base": str(ad_dir / "ad_scores_base_test.csv"),
                "per_model_pattern": str(ad_dir / "ad_scores_<MODEL>_test.csv"),
                "summary": str(ad_dir / "ad_summary_by_model.csv"),
            },
        }
        with open(ad_dir / "ad_manifest.json", "w", encoding="utf-8") as f:
            json.dump(seed_manifest, f, indent=2)

        print(f"[{seed_name}] AD saved to: {ad_dir}\n")

    # Global summaries across seeds
    if len(all_seed_summary_rows) == 0:
        raise SystemExit("No AD summaries collected (missing prediction files?).")

    df_all = pd.DataFrame(all_seed_summary_rows)
    out_all = reports / "04_ad_across_seeds.csv"
    df_all.to_csv(out_all, index=False)

    # Mean ± SD across seeds per model
    metric_cols = [
        "AUC_test", "AP_test", "MCC_test", "BalAcc_test",
        "AUC_in_domain", "AP_in_domain", "MCC_in_domain", "BalAcc_in_domain",
        "AUC_out_domain", "AP_out_domain", "MCC_out_domain", "BalAcc_out_domain",
    ]
    keep_cols = [c for c in metric_cols if c in df_all.columns]

    agg = (
        df_all.groupby("model")[keep_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg.columns = ["model"] + [f"{a}_{b}" for a, b in agg.columns.tolist()[1:]]
    out_ms = reports / "04_ad_mean_sd.csv"
    agg.to_csv(out_ms, index=False)

    # Global manifest
    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "config": asdict(cfg),
        "environment": environment_report(),
        "inputs": {
            "feature_config": str(feat_cfg_path),
            "fp_cache": str(fp_cache),
            "fp_sha256": sha256_file(fp_cache),
        },
        "outputs": [
            {"file": str(out_all), "sha256": sha256_file(out_all)},
            {"file": str(out_ms), "sha256": sha256_file(out_ms)},
        ],
    }
    out_manifest = reports / "04_ad_manifest.json"
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDONE: Step-6 Applicability Domain complete")
    print(f"- {out_all}")
    print(f"- {out_ms}")
    print(f"- Manifest: {out_manifest}\n")


if __name__ == "__main__":
    main()
