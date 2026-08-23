#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_rgroup_decomposition_score_correlation.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold

from rdkit.Chem.rdRGroupDecomposition import RGroupDecomposition, RGroupDecompositionParameters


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


def murcko_scaffold_smiles(mol: Chem.Mol) -> Optional[str]:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaf, isomericSmiles=False)
    except Exception:
        return None


def rgroup_label_from_smiles(smi: Any) -> str:
    """
    Normalize R-group fragment for grouping.
    If empty/None -> 'NONE'
    """
    if smi is None:
        return "NONE"
    smi = str(smi).strip()
    if smi == "" or smi.lower() == "nan":
        return "NONE"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "INVALID"
    return Chem.MolToSmiles(m, isomericSmiles=False)


def summarize_effects(assign_df: pd.DataFrame,
                      score_col: str,
                      rcols: List[str],
                      min_group_n: int) -> pd.DataFrame:
    """
    For each R-group position and label, compute:
    - n
    - mean score
    - delta vs global mean
    """
    global_mean = float(assign_df[score_col].mean())
    rows = []
    for rc in rcols:
        tmp = assign_df[[rc, score_col]].copy()
        tmp["label"] = tmp[rc].map(rgroup_label_from_smiles)
        g = tmp.groupby("label", dropna=False)[score_col].agg(["count", "mean"]).reset_index()
        g = g.rename(columns={"count": "n", "mean": "score_mean"})
        g["delta_vs_global"] = g["score_mean"] - global_mean
        g["position"] = rc
        g = g[g["n"] >= int(min_group_n)].copy()
        rows.append(g)
    if not rows:
        return pd.DataFrame(columns=["position", "label", "n", "score_mean", "delta_vs_global"])
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values(["position", "delta_vs_global"], ascending=[True, False]).reset_index(drop=True)
    return out


def pick_alignment_enum(params: RGroupDecompositionParameters) -> None:
    """
    RDKit alignment enums vary by version/build. This function safely picks
    the best available alignment option.
    """
    # Some builds expose: RGroupDecompositionParameters.Alignment (capital A)
    # Others expose: RGroupDecompositionParameters.alignment (property returning enum type)
    enum_obj = None

    for attr in ["Alignment", "alignment"]:
        if hasattr(RGroupDecompositionParameters, attr):
            enum_obj = getattr(RGroupDecompositionParameters, attr)
            break

    if enum_obj is None:
        return  # no alignment control available

    # If it's a property, we cannot access members like .MCS on it directly
    # So we try to get the enum type from the instance if possible
    if isinstance(enum_obj, property):
        # cannot reliably enumerate; skip
        return

    # Try common member names
    for name in ["MCS", "MCSAlign", "None", "NoAlignment", "Greedy"]:
        if hasattr(enum_obj, name):
            try:
                setattr(params, "alignment", getattr(enum_obj, name))
                return
            except Exception:
                pass

    # If nothing works, just leave default
    return


def write_panel_svg_rdkit(mols: List[Chem.Mol],
                          legends: List[str],
                          out_svg: Path,
                          n_cols: int,
                          cell_w: int,
                          cell_h: int) -> None:
    """
    Valid SVG panel using RDKit (avoids tag mismatch).
    """
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    svg = Draw.MolsToGridImage(
        mols,
        molsPerRow=int(n_cols),
        subImgSize=(int(cell_w), int(cell_h)),
        legends=legends,
        useSVG=True,
    )
    out_svg.write_text(svg, encoding="utf-8")


# -----------------------------
# Config
# -----------------------------
@dataclass
class Step14Config:
    out_root: str
    topn: int
    use_in_domain: int
    min_series_size: int
    max_mols: int
    max_rgroups: int
    min_group_n: int
    panel_n: int
    panel_cols: int
    cell_w: int
    cell_h: int
    created_utc: str


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--topn", type=int, default=200)
    ap.add_argument("--use_in_domain", type=int, default=1, help="If 1 and 04_screen_with_ad.csv exists, filter in_domain==1")
    ap.add_argument("--min_series_size", type=int, default=25)
    ap.add_argument("--max_mols", type=int, default=300)
    ap.add_argument("--max_rgroups", type=int, default=3)
    ap.add_argument("--min_group_n", type=int, default=5)
    ap.add_argument("--panel_n", type=int, default=24)
    ap.add_argument("--panel_cols", type=int, default=4)
    ap.add_argument("--cell_w", type=int, default=320)
    ap.add_argument("--cell_h", type=int, default=240)
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    pred_csv = out_root / "screen" / "03_screen_predictions.csv"
    ad_csv = out_root / "screen" / "04_screen_with_ad.csv"
    feat_cfg_json = out_root / "features" / "feature_config.json"

    if not pred_csv.exists():
        raise SystemExit(f"Missing: {pred_csv}")
    if not feat_cfg_json.exists():
        raise SystemExit(f"Missing: {feat_cfg_json}")

    cfg = Step14Config(
        out_root=str(out_root),
        topn=int(args.topn),
        use_in_domain=int(args.use_in_domain),
        min_series_size=int(args.min_series_size),
        max_mols=int(args.max_mols),
        max_rgroups=int(args.max_rgroups),
        min_group_n=int(args.min_group_n),
        panel_n=int(args.panel_n),
        panel_cols=int(args.panel_cols),
        cell_w=int(args.cell_w),
        cell_h=int(args.cell_h),
        created_utc=datetime.utcnow().isoformat() + "Z",
    )

    out_dir = out_root / "interpretability" / "rgroups"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pred_csv)
    need_cols = {"public_id", "canonical_smiles", "score_mean"}
    if not need_cols.issubset(df.columns):
        raise SystemExit(f"{pred_csv} must contain columns: {sorted(need_cols)}")

    # AD filtering (optional)
    if cfg.use_in_domain == 1 and ad_csv.exists():
        ad = pd.read_csv(ad_csv)
        if {"public_id", "in_domain"}.issubset(ad.columns):
            df = df.merge(ad[["public_id", "in_domain"]], on="public_id", how="left")
            df = df[df["in_domain"].fillna(0).astype(int) == 1].copy()

    # TopN
    df = df.sort_values("score_mean", ascending=False).head(cfg.topn).copy()

    # Murcko scaffold
    scaffolds = []
    for smi in df["canonical_smiles"].astype(str).tolist():
        m = Chem.MolFromSmiles(smi)
        scaffolds.append(murcko_scaffold_smiles(m) if m is not None else None)
    df["murcko_scaffold"] = scaffolds
    df = df.dropna(subset=["murcko_scaffold"]).copy()

    if df.empty:
        raise SystemExit("No valid Murcko scaffolds found. Increase --topn or disable AD filtering.")

    sc_counts = df["murcko_scaffold"].value_counts()
    core_smi = str(sc_counts.index[0])
    core_n = int(sc_counts.iloc[0])

    if core_n < cfg.min_series_size:
        raise SystemExit(
            f"Most frequent scaffold size is {core_n} (< min_series_size={cfg.min_series_size}). "
            "Increase --topn or lower --min_series_size."
        )

    (out_dir / "01_selected_core_scaffold.smi").write_text(core_smi + "\n", encoding="utf-8")

    series = df[df["murcko_scaffold"] == core_smi].copy().head(cfg.max_mols).reset_index(drop=True)

    core_mol = Chem.MolFromSmiles(core_smi)
    if core_mol is None:
        raise SystemExit("Selected core scaffold SMILES is not parseable (unexpected).")

    # Prepare molecules
    series_mols = []
    keep = []
    for i, row in series.iterrows():
        m = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if m is None:
            continue
        series_mols.append(m)
        keep.append(i)
    series = series.loc[keep].reset_index(drop=True)

    # R-group decomposition
    params = RGroupDecompositionParameters()
    params.removeHydrogensPostMatch = True
    # Robust alignment selection across RDKit versions
    try:
        pick_alignment_enum(params)
    except Exception:
        pass

    rgd = RGroupDecomposition([core_mol], params)
    for m in series_mols:
        rgd.Add(m)

    _ = rgd.Process()

    rows = rgd.GetRGroupsAsRows(asSmiles=True)
    if not rows:
        raise SystemExit("R-group decomposition produced no rows. Try increasing --topn or selecting another scaffold.")

    assign = pd.DataFrame(rows)

    rcols = [c for c in assign.columns if c.startswith("R")]
    rcols = sorted(rcols, key=lambda x: int(x[1:]) if x[1:].isdigit() else 999)[: cfg.max_rgroups]

    assign["public_id"] = series["public_id"].astype(str).values
    assign["canonical_smiles"] = series["canonical_smiles"].astype(str).values
    assign["score_mean"] = series["score_mean"].astype(float).values

    out_assign = out_dir / "02_rgroup_assignments.csv"
    assign.to_csv(out_assign, index=False)

    # Summary
    summary_rows = []
    for rc in rcols:
        tmp = assign[rc].map(rgroup_label_from_smiles)
        vc = tmp.value_counts().reset_index()
        vc.columns = ["label", "n"]
        vc["position"] = rc
        summary_rows.append(vc)
    summary = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    out_summary = out_dir / "03_rgroup_summary.csv"
    summary.to_csv(out_summary, index=False)

    # Effects
    effects = summarize_effects(assign_df=assign, score_col="score_mean", rcols=rcols, min_group_n=cfg.min_group_n)
    out_effects = out_dir / "04_rgroup_effects.csv"
    effects.to_csv(out_effects, index=False)

    # Panel SVG (safe)
    panel_df = assign.sort_values("score_mean", ascending=False).head(cfg.panel_n).copy()
    panel_mols = []
    panel_legends = []
    for _, r in panel_df.iterrows():
        m = Chem.MolFromSmiles(str(r["canonical_smiles"]))
        if m is None:
            continue
        parts = [str(r["public_id"]), f"{float(r['score_mean']):.3f}"]
        for rc in rcols:
            lab = rgroup_label_from_smiles(r.get(rc, None))
            if len(lab) > 18:
                lab = lab[:18] + "..."
            parts.append(f"{rc}:{lab}")
        panel_mols.append(m)
        panel_legends.append(" | ".join(parts))

    panel_svg = out_dir / "rgroups_panel_top.svg"
    write_panel_svg_rdkit(
        mols=panel_mols,
        legends=panel_legends,
        out_svg=panel_svg,
        n_cols=cfg.panel_cols,
        cell_w=cfg.cell_w,
        cell_h=cfg.cell_h,
    )

    # Manifest
    feat_cfg = read_json(feat_cfg_json)
    manifest: Dict[str, Any] = {
        "created_utc": cfg.created_utc,
        "config": asdict(cfg),
        "inputs": {
            "screen_predictions_csv": {"path": str(pred_csv), "sha256": sha256_file(pred_csv)},
            "screen_with_ad_csv": {
                "path": str(ad_csv),
                "exists": bool(ad_csv.exists()),
                "sha256": sha256_file(ad_csv) if ad_csv.exists() else None,
            },
            "feature_config_json": {"path": str(feat_cfg_json), "sha256": sha256_file(feat_cfg_json)},
        },
        "selected_core_scaffold": {"smiles": core_smi, "series_size_in_topn": core_n, "series_used_n": int(len(series))},
        "outputs": {
            "core_smi": {"path": str(out_dir / "01_selected_core_scaffold.smi"), "sha256": sha256_file(out_dir / "01_selected_core_scaffold.smi")},
            "assignments_csv": {"path": str(out_assign), "sha256": sha256_file(out_assign)},
            "summary_csv": {"path": str(out_summary), "sha256": sha256_file(out_summary)},
            "effects_csv": {"path": str(out_effects), "sha256": sha256_file(out_effects)},
            "panel_svg": {"path": str(panel_svg), "sha256": sha256_file(panel_svg)},
        },
        "feature_config_snapshot": feat_cfg,
        "notes": [
            "Alignment enum in RDKit differs across versions; script auto-selects best available option.",
            "SVG panel is generated via RDKit MolsToGridImage(useSVG=True) to ensure valid SVG.",
        ],
    }
    (out_dir / "rgroups_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDONE: Step-14 R-group decomposition + score correlation")
    print(f"- Core scaffold: {core_smi} (series size in topN={core_n})")
    print(f"- {out_assign}")
    print(f"- {out_summary}")
    print(f"- {out_effects}")
    print(f"- {panel_svg}")
    print(f"- {out_dir / 'rgroups_manifest.json'}\n")


if __name__ == "__main__":
    main()
