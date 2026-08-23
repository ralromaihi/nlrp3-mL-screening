#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11a_screen_01_prepare_database.py
"""

from __future__ import annotations
import argparse, json, hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from rdkit import Chem


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canon_smiles(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--smiles_col", default="canonical_smiles")
    ap.add_argument("--id_col", default=None)
    ap.add_argument("--name_col", default=None)
    ap.add_argument("--drop_salts", action="store_true", help="Optional: remove multi-fragment entries (keeps largest fragment).")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    screen_dir = out_root / "screen"
    rep_dir = screen_dir / "reports"
    screen_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)
    if args.smiles_col not in df.columns:
        raise SystemExit(f"Missing smiles_col='{args.smiles_col}' in {args.in_csv}")

    # Make stable IDs
    if args.id_col and args.id_col in df.columns:
        df["public_id"] = df[args.id_col].astype(str)
    else:
        df["public_id"] = [f"LIB_{i+1:08d}" for i in range(len(df))]

    if args.name_col and args.name_col in df.columns:
        df["name"] = df[args.name_col].astype(str)
    else:
        df["name"] = df["public_id"]

    # Canonicalize + validate
    can = []
    valid = 0
    for smi in df[args.smiles_col].astype(str).tolist():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            can.append(None)
            continue
        if args.drop_salts:
            frags = Chem.GetMolFrags(m, asMols=True)
            if len(frags) > 1:
                frags = sorted(frags, key=lambda x: x.GetNumHeavyAtoms(), reverse=True)
                m = frags[0]
        can_s = Chem.MolToSmiles(m, isomericSmiles=True)
        can.append(can_s)
        valid += 1

    df["canonical_smiles"] = can
    before = len(df)
    df = df.dropna(subset=["canonical_smiles"]).copy()
    after_valid = len(df)

    # Deduplicate by canonical_smiles (keep first occurrence)
    df = df.drop_duplicates(subset=["canonical_smiles"]).copy()
    after_dedup = len(df)

    out_csv = screen_dir / "01_screen_refined.csv"
    df[["public_id", "name", "canonical_smiles"]].to_csv(out_csv, index=False)

    manifest: Dict[str, Any] = {
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "input_csv": str(Path(args.in_csv).resolve()),
        "input_sha256": sha256_file(Path(args.in_csv).resolve()),
        "output_csv": str(out_csv),
        "output_sha256": sha256_file(out_csv),
        "counts": {
            "rows_in": int(before),
            "rows_valid_smiles": int(after_valid),
            "rows_deduplicated": int(after_dedup),
        },
        "settings": {
            "smiles_col": args.smiles_col,
            "id_col": args.id_col,
            "name_col": args.name_col,
            "drop_salts": bool(args.drop_salts),
        }
    }
    (rep_dir / "screen_prep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Screening DB prepared")
    print(f"- {out_csv}")
    print(f"- {rep_dir / 'screen_prep_manifest.json'}\n")


if __name__ == "__main__":
    main()
