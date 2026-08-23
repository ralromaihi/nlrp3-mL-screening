#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_scaffold_split_generation.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


# -----------------------------
# Helpers
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def murcko_scaffold(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(m)
    if scaf is None:
        return ""
    return Chem.MolToSmiles(scaf)


def scaffold_split_indices(
    smiles_list: List[str],
    seed: int,
    train_frac: float,
    val_frac: float,
    test_frac: float,
) -> np.ndarray:
    """
    Return an array of split labels (train/val/test) using whole-scaffold grouping.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    scaffolds = [murcko_scaffold(s) for s in smiles_list]

    # group indices by scaffold
    groups: Dict[str, List[int]] = {}
    for idx, sc in enumerate(scaffolds):
        groups.setdefault(sc, []).append(idx)

    # sort by group size then shuffle
    items = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(items)

    n = len(smiles_list)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    # rest = test

    split = np.array([""] * n, dtype=object)
    c_train = 0
    c_val = 0

    for _, idxs in items:
        if c_train + len(idxs) <= n_train:
            split[idxs] = "train"
            c_train += len(idxs)
        elif c_val + len(idxs) <= n_val:
            split[idxs] = "val"
            c_val += len(idxs)
        else:
            split[idxs] = "test"

    return split


def split_summary(df: pd.DataFrame, split_col: str, y_col: str | None) -> dict:
    out = {}
    for part in ["train", "val", "test"]:
        sub = df[df[split_col] == part]
        out[part] = {
            "n": int(len(sub)),
            "pos": int(sub[y_col].sum()) if (y_col and y_col in sub.columns) else None,
        }
    return out


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="Project root (same as Script-00 out_root), e.g., QSAR_ML_Project")
    ap.add_argument("--dedup_csv", default=None, help="Default: {out_root}/data/03_dedup.csv")
    ap.add_argument("--smiles_col", default="canonical_smiles", help="SMILES column in 03_dedup.csv")
    ap.add_argument("--y_col", default=None, help="Optional binary label column to summarize class balance (e.g., Active)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="Seeds; outputs named seed1/seed2/seed3")
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    dedup_csv = Path(args.dedup_csv).resolve() if args.dedup_csv else (out_root / "data" / "03_dedup.csv")
    if not dedup_csv.exists():
        raise SystemExit(f"Missing input: {dedup_csv}")

    splits_dir = out_root / "splits"
    reports_dir = out_root / "reports"
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dedup_csv)
    if args.smiles_col not in df.columns:
        raise SystemExit(f"SMILES column not found: {args.smiles_col}")

    smiles = df[args.smiles_col].astype(str).tolist()

    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "out_root": str(out_root),
        "dedup_csv": str(dedup_csv),
        "dedup_sha256": sha256_file(dedup_csv),
        "smiles_col": args.smiles_col,
        "y_col": args.y_col,
        "fractions": {"train": args.train_frac, "val": args.val_frac, "test": args.test_frac},
        "seeds": [],
    }

    for seed in args.seeds:
        seed_name = f"seed{seed}"
        split = scaffold_split_indices(
            smiles_list=smiles,
            seed=seed,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
        )

        out_df = df.copy()
        out_df["split"] = split
        out_df["seed_name"] = seed_name

        out_path = splits_dir / f"scaffold_{seed_name}.csv"   # scaffold_seed1.csv format
        # If you strictly want scaffold_seed1.csv naming:
        out_path = splits_dir / f"scaffold_seed{seed}.csv"

        out_df.to_csv(out_path, index=False)

        seed_info = {
            "seed": seed,
            "seed_name": seed_name,
            "split_csv": str(out_path),
            "split_sha256": sha256_file(out_path),
            "summary": split_summary(out_df, "split", args.y_col),
        }
        manifest["seeds"].append(seed_info)

    with open(reports_dir / "01_scaffold_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== DONE: Scaffold splits generated ===")
    print(f"Input:  {dedup_csv}")
    print(f"Out:    {splits_dir}/scaffold_seed1.csv ... scaffold_seed3.csv")
    print(f"Report: {reports_dir}/01_scaffold_split_manifest.json")
    print("======================================\n")


if __name__ == "__main__":
    main()
