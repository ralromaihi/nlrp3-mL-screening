#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
9b_screen_02_build_fingerprints.py

"""

from __future__ import annotations
import argparse, json, hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_feature_config(out_root: Path) -> Dict[str, Any]:
    p = out_root / "features" / "feature_config.json"
    if not p.exists():
        raise SystemExit(f"Missing training feature_config.json: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def morgan_fp_bits(mol, radius: int, n_bits: int, use_chirality: bool) -> np.ndarray:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=int(radius), nBits=int(n_bits), useChirality=bool(use_chirality))
    arr = np.zeros((int(n_bits),), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--smiles_col", default="canonical_smiles")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    screen_dir = out_root / "screen"
    rep_dir = screen_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_feature_config(out_root)
    fp_kind = str(cfg.get("fp_kind", "Morgan"))
    radius = int(cfg.get("radius", 2))
    n_bits = int(cfg.get("n_bits", 2048))
    use_chirality = bool(cfg.get("use_chirality", False))

    if fp_kind.lower() != "morgan":
        raise SystemExit(f"feature_config fp_kind={fp_kind} not supported in screening (expected Morgan).")

    in_csv = screen_dir / "01_screen_refined.csv"
    if not in_csv.exists():
        raise SystemExit(f"Missing: {in_csv} (run 11A first)")
    df = pd.read_csv(in_csv)
    if args.smiles_col not in df.columns:
        raise SystemExit(f"Missing smiles column {args.smiles_col} in {in_csv}")

    X = np.zeros((len(df), n_bits), dtype=np.uint8)
    bad = 0
    for i, smi in enumerate(df[args.smiles_col].astype(str).tolist()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad += 1
            continue
        X[i, :] = morgan_fp_bits(m, radius=radius, n_bits=n_bits, use_chirality=use_chirality)

    out_npz = screen_dir / "02_fp_screen.npz"
    np.savez_compressed(out_npz, X=X, ids=df["public_id"].astype(str).values)

    manifest: Dict[str, Any] = {
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "inputs": {
            "screen_refined_csv": str(in_csv),
            "screen_refined_sha256": sha256_file(in_csv),
            "feature_config_json": str(out_root / "features" / "feature_config.json"),
            "feature_config_sha256": sha256_file(out_root / "features" / "feature_config.json"),
        },
        "fp_config_used": {
            "fp_kind": fp_kind,
            "radius": radius,
            "n_bits": n_bits,
            "use_chirality": use_chirality,
        },
        "outputs": {
            "fp_screen_npz": str(out_npz),
            "fp_screen_sha256": sha256_file(out_npz),
        },
        "counts": {
            "n_screen": int(len(df)),
            "n_bad_smiles": int(bad),
        }
    }
    (rep_dir / "fp_screen_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Screening fingerprints built")
    print(f"- {out_npz}")
    print(f"- {rep_dir / 'fp_screen_manifest.json'}\n")


if __name__ == "__main__":
    main()
