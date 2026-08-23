"""Shared paths and small data helpers for the NLRP3 figure scripts."""
import os
import functools
import numpy as np
import pandas as pd

# manuscript_figures/ -> QSAR_ML_Project/ -> NLRP3_QSAR/ -> Rehmat Paper/
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, ".."))          # QSAR_ML_Project
ROOT = os.path.abspath(os.path.join(PROJ, "..", ".."))     # Rehmat Paper
OUT = os.path.join(ROOT, "Manuscript", "Figures")
SI_OUT = os.path.join(OUT, "SI")            # supplementary figures

SEEDS = [1, 2, 3]
TARGET = "NLRP3 (ChEMBL1741208)"
ACTIVE_CUTOFF = 6.0        # pIC50 >= 6.0  <=> IC50 <= 1 uM  -> active
AD_THRESHOLD = 0.35        # Tanimoto similarity threshold for applicability domain


def P(*parts):
    """Path inside the QSAR_ML_Project tree."""
    return os.path.join(PROJ, *parts)


@functools.lru_cache(maxsize=None)
def murcko_scaffold(smiles):
    """Bemis-Murcko generic scaffold SMILES; '' on failure."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return ""
        core = MurckoScaffold.GetScaffoldForMol(m)
        return Chem.MolToSmiles(core) if core is not None else ""
    except Exception:
        return ""


def add_scaffold(df, smiles_col="canonical_smiles"):
    """Attach a 'scaffold' column of Murcko scaffolds (largest fragment stripped)."""
    out = df.copy()
    def _clean(s):
        # keep the largest fragment (drop salts) before scaffolding
        s = str(s)
        frag = max(s.split("."), key=len) if "." in s else s
        return murcko_scaffold(frag)
    out["scaffold"] = out[smiles_col].map(_clean)
    return out


def parse_confusion(s):
    """Parse a '[[tn, fp], [fn, tp]]' string into a 2x2 int array."""
    import ast
    return np.array(ast.literal_eval(s), dtype=int)


def load_predictions(model, seed, split="test"):
    """Return (y_true, y_score) for one model / seed / split."""
    df = pd.read_csv(P("eval_pub", f"seed{seed}", f"predictions_{model}_{split}.csv"))
    # the test files store the score as 'y_pred', the cross-validated
    # training files as 'y_oof'
    col = "y_pred" if "y_pred" in df.columns else "y_oof"
    return df["y_true"].values.astype(int), df[col].values.astype(float)
