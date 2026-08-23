#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_interpret_top_bits_substructures_svg.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem, Draw


# -----------------------------
# Helpers
# -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def detect_best_model(out_root: Path) -> str:
    p = out_root / "reports" / "03_best_model_by_mean_auc.csv"
    if not p.exists():
        raise SystemExit(f"Missing: {p}")
    df = pd.read_csv(p)
    if df.empty or "model" not in df.columns:
        raise SystemExit(f"Bad: {p}")
    return str(df.iloc[0]["model"])


def pick_feature_index_column(shap_df: pd.DataFrame) -> str:
    """
    Robustly choose the column that contains the fingerprint bit index.

    Accept common names:
    - feature_index (expected)
    - feature
    - bit
    - feature_id
    - fp_bit

    If none exist, try to auto-detect: first column that looks integer-like.
    """
    preferred = ["feature_index", "feature", "bit", "feature_id", "fp_bit"]
    for c in preferred:
        if c in shap_df.columns:
            return c

    for c in shap_df.columns:
        s = shap_df[c]
        if pd.api.types.is_integer_dtype(s):
            return c
        try:
            x = pd.to_numeric(s, errors="coerce")
            ok = x.notna().mean()
            if ok > 0.95:
                return c
        except Exception:
            pass

    raise SystemExit(
        "Could not find a feature/bit index column in 06_shap_best_model_summary.csv. "
        f"Available columns: {list(shap_df.columns)}"
    )


def parse_bit_indices(series: pd.Series) -> List[int]:
    """
    Accept values like:
      12
      "12"
      "f12"
      "feature_12"
      "bit_12"
    Extract the first integer group.
    """
    s = series.astype(str).str.strip()

    num = pd.to_numeric(s, errors="coerce")
    if num.notna().any():
        return num.dropna().astype(int).tolist()

    extracted = s.str.extract(r"(\d+)", expand=False)
    num2 = pd.to_numeric(extracted, errors="coerce")
    return num2.dropna().astype(int).tolist()


# -----------------------------
# Morgan bit → environment mapping
# -----------------------------
def morgan_bitinfo(
    mol: Chem.Mol, radius: int, n_bits: int, use_chirality: bool
) -> Dict[int, List[Tuple[int, int]]]:
    bitInfo: Dict[int, List[Tuple[int, int]]] = {}
    _ = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=int(radius),
        nBits=int(n_bits),
        useChirality=bool(use_chirality),
        bitInfo=bitInfo,
    )
    return bitInfo


def atoms_in_env(mol: Chem.Mol, center_atom: int, radius: int) -> List[int]:
    if radius <= 0:
        return [int(center_atom)]
    env_bonds = AllChem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center_atom))
    atoms = {int(center_atom)}
    for bidx in env_bonds:
        b = mol.GetBondWithIdx(int(bidx))
        atoms.add(int(b.GetBeginAtomIdx()))
        atoms.add(int(b.GetEndAtomIdx()))
    return sorted(atoms)


# -----------------------------
# SAFE SVG grid writer (PATCH)
# -----------------------------
def write_grid_svg_rdkit(
    mols: List[Chem.Mol],
    legends: List[str],
    highlight_atoms_list: List[List[int]],
    out_svg: Path,
    n_cols: int,
    cell_w: int,
    cell_h: int,
) -> None:
    """
    Create a single valid SVG grid using RDKit (no manual SVG merging).
    This avoids 'Opening and ending tag mismatch' errors.
    """
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    svg = Draw.MolsToGridImage(
        mols,
        molsPerRow=int(n_cols),
        subImgSize=(int(cell_w), int(cell_h)),
        legends=legends,
        highlightAtomLists=highlight_atoms_list,
        useSVG=True,
    )
    out_svg.write_text(svg, encoding="utf-8")


# -----------------------------
# Config
# -----------------------------
@dataclass
class BitPanelConfig:
    out_root: str
    smiles_col: str
    top_bits: int
    examples_per_bit: int
    max_mols_scan: int
    cell_w: int
    cell_h: int
    n_cols: int
    created_utc: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--smiles_col", default="canonical_smiles")
    ap.add_argument("--top_bits", type=int, default=30)
    ap.add_argument("--examples_per_bit", type=int, default=1)
    ap.add_argument("--max_mols_scan", type=int, default=20000)
    ap.add_argument("--cell_w", type=int, default=340)
    ap.add_argument("--cell_h", type=int, default=240)
    ap.add_argument("--n_cols", type=int, default=3)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    model = detect_best_model(out_root)

    cfg = BitPanelConfig(
        out_root=str(out_root),
        smiles_col=str(args.smiles_col),
        top_bits=int(args.top_bits),
        examples_per_bit=int(args.examples_per_bit),
        max_mols_scan=int(args.max_mols_scan),
        cell_w=int(args.cell_w),
        cell_h=int(args.cell_h),
        n_cols=int(args.n_cols),
        created_utc=datetime.utcnow().isoformat() + "Z",
    )

    dedup_csv = out_root / "data" / "03_dedup.csv"
    feat_cfg_json = out_root / "features" / "feature_config.json"
    shap_sum_csv = out_root / "reports" / "06_shap_best_model_summary.csv"

    for p in [dedup_csv, feat_cfg_json, shap_sum_csv]:
        if not p.exists():
            raise SystemExit(f"Missing: {p}")

    feat_cfg = read_json(feat_cfg_json)
    radius = int(feat_cfg.get("radius", 2))
    n_bits = int(feat_cfg.get("n_bits", 2048))
    use_chirality = bool(feat_cfg.get("use_chirality", False))

    shap_df = pd.read_csv(shap_sum_csv)
    idx_col = pick_feature_index_column(shap_df)

    parsed = parse_bit_indices(shap_df[idx_col])
    top_bits = parsed[: int(cfg.top_bits)]

    if len(top_bits) == 0:
        raise SystemExit(
            f"Could not parse any bit indices from column '{idx_col}' in {shap_sum_csv}. "
            f"Example values: {shap_df[idx_col].astype(str).head(10).tolist()}"
        )

    df = pd.read_csv(dedup_csv)
    if cfg.smiles_col not in df.columns:
        raise SystemExit(f"Missing smiles_col={cfg.smiles_col} in {dedup_csv}")

    need = {int(b): cfg.examples_per_bit for b in top_bits}
    chosen: Dict[int, List[Dict[str, Any]]] = {int(b): [] for b in top_bits}

    scan_n = min(cfg.max_mols_scan, len(df))
    for i in range(scan_n):
        smi = str(df.iloc[i][cfg.smiles_col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        bitInfo = morgan_bitinfo(mol, radius=radius, n_bits=n_bits, use_chirality=use_chirality)

        for bit in top_bits:
            if need[bit] <= 0:
                continue
            if bit not in bitInfo:
                continue

            (aidx, rad) = bitInfo[bit][0]
            hl_atoms = atoms_in_env(mol, aidx, rad)
            chosen[bit].append(
                {
                    "smiles": smi,
                    "row_index": int(i),
                    "center_atom": int(aidx),
                    "env_radius": int(rad),
                    "highlight_atoms": hl_atoms,
                }
            )
            need[bit] -= 1

        if all(v <= 0 for v in need.values()):
            break

    # Build output rows + RDKit grid inputs
    rows = []
    grid_mols: List[Chem.Mol] = []
    grid_legends: List[str] = []
    grid_hl_atoms: List[List[int]] = []

    out_dir = out_root / "interpretability" / "substructures"
    out_dir.mkdir(parents=True, exist_ok=True)

    for bit in top_bits:
        items = chosen.get(bit, [])
        if not items:
            rows.append(
                {
                    "bit": int(bit),
                    "found": 0,
                    "example_smiles": None,
                    "row_index": None,
                    "center_atom": None,
                    "env_radius": None,
                }
            )
            # Dummy molecule keeps grid layout stable
            grid_mols.append(Chem.MolFromSmiles("C"))
            grid_legends.append(f"bit {int(bit)}: not found")
            grid_hl_atoms.append([])
            continue

        ex = items[0]
        rows.append(
            {
                "bit": int(bit),
                "found": 1,
                "example_smiles": ex["smiles"],
                "row_index": int(ex["row_index"]),
                "center_atom": int(ex["center_atom"]),
                "env_radius": int(ex["env_radius"]),
            }
        )

        mol = Chem.MolFromSmiles(ex["smiles"])
        if mol is None:
            mol = Chem.MolFromSmiles("C")
            hl = []
            leg = f"bit {int(bit)}: invalid SMILES"
        else:
            hl = [int(a) for a in ex["highlight_atoms"]]
            leg = f"bit {int(bit)} (r={int(ex['env_radius'])})"

        grid_mols.append(mol)
        grid_legends.append(leg)
        grid_hl_atoms.append(hl)

    out_table = out_dir / "top30_bits_table.csv"
    pd.DataFrame(rows).to_csv(out_table, index=False)

    out_svg = out_dir / "top30_bits_grid.svg"
    write_grid_svg_rdkit(
        mols=grid_mols,
        legends=grid_legends,
        highlight_atoms_list=grid_hl_atoms,
        out_svg=out_svg,
        n_cols=cfg.n_cols,
        cell_w=cfg.cell_w,
        cell_h=cfg.cell_h,
    )

    manifest = {
        "created_utc": cfg.created_utc,
        "best_model": model,
        "config": asdict(cfg),
        "inputs": {
            "dedup_csv": {"path": str(dedup_csv), "sha256": sha256_file(dedup_csv)},
            "feature_config_json": {"path": str(feat_cfg_json), "sha256": sha256_file(feat_cfg_json)},
            "shap_summary_csv": {"path": str(shap_sum_csv), "sha256": sha256_file(shap_sum_csv)},
        },
        "shap_bit_column_used": idx_col,
        "fp_config_used": {"radius": radius, "n_bits": n_bits, "use_chirality": use_chirality},
        "outputs": {
            "bits_table_csv": {"path": str(out_table), "sha256": sha256_file(out_table)},
            "grid_svg": {"path": str(out_svg), "sha256": sha256_file(out_svg)},
        },
        "notes": [
            "Interpretation is based on Morgan fingerprint bit environments (bitInfo) and SHAP-ranked bits.",
            "These fragments approximate contributing substructures; they are not full R-group decomposition.",
            "Grid SVG is generated by RDKit MolsToGridImage(useSVG=True) to avoid invalid SVG tag merging.",
        ],
    }
    (out_dir / "substructure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Top-bit substructure panel generated")
    print(f"- {out_svg}")
    print(f"- {out_table}")
    print(f"- {out_dir / 'substructure_manifest.json'}\n")


if __name__ == "__main__":
    main()
