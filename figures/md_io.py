"""Readers for the cpptraj / MMPBSA.py outputs under MD/ (NLRP3 project).

Adapted from the shared toolkit for the NLRP3 NACHT-domain simulations:
- 550-residue protein (no ligand pseudo-residue in the RMSF files);
- ligand hydrogen-bond partner token is ``LIG``;
- the cpptraj eigenvalue-fraction step produced empty output, so variance
  fractions are recomputed here from the eigenvalues stored in ``*-evecs.dat``.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import _common as C

MD = os.path.join(C.ROOT, "MD")
ROOT = C.ROOT

# ---------------------------------------------------------------------------
# Trajectory timing: 500 ns production, written every 50 ps -> 10,000 frames.
# ---------------------------------------------------------------------------
NS_PER_FRAME = 0.05
TOTAL_NS = 500

# MM-GBSA sampled over the final 50 ns of each trajectory.
MMGBSA_WINDOW_NS = 50

# NLRP3 NACHT-domain construct length in the simulated topology.
N_RES = 550


def _find(system, sub, pattern):
    """Locate a file by suffix; prefixes are inconsistent between systems."""
    hits = sorted(glob.glob(os.path.join(MD, system, sub, pattern)))
    return hits[0] if hits else None


def _read_xy(path):
    """cpptraj two-column .dat: comment header, then index + value."""
    d = pd.read_csv(path, sep=r"\s+", comment="#", header=None,
                    names=["idx", "val"], engine="python")
    return d["idx"].to_numpy(float), d["val"].to_numpy(float)


def time_ns(n):
    return np.arange(n) * NS_PER_FRAME


def rmsd(system, kind="Backbone"):
    p = _find(system, "rmsd_rmsf", f"*_{kind}_RMSD.dat")
    if p is None:
        return None, None
    _, v = _read_xy(p)
    return time_ns(len(v)), v


def ligand_rmsd(system):
    p = _find(system, "ligand_rmsd", "*_lig_rmsd.dat")
    if p is None:
        return None, None
    _, v = _read_xy(p)
    return time_ns(len(v)), v


def rmsf(system):
    p = _find(system, "rmsd_rmsf", "*_RMSF.dat")
    if p is None:
        return None, None
    res, v = _read_xy(p)
    keep = res <= N_RES                     # drop any ligand pseudo-residue
    return res[keep].astype(int), v[keep]


def rog(system):
    p = _find(system, "rg", "*_RoG.dat")
    if p is None:
        return None, None
    _, v = _read_xy(p)
    return time_ns(len(v)), v


def pca_projection(system):
    """Frame-wise projection onto the first three principal components."""
    p = _find(system, "pca", "*_projection.txt")
    if p is None:
        return None
    return pd.read_csv(p, sep=r"\s+", comment="#", header=None,
                       names=["frame", "PC1", "PC2", "PC3"], engine="python")


def pca_fraction(system):
    """Per-mode variance fraction, cumulative fraction and eigenvalue.

    Recomputed from the eigenvalues in ``*-evecs.dat`` because the cpptraj
    ``modes eigenval`` step wrote an empty file. Fractions are expressed
    relative to the sum of the stored (essential) modes.
    """
    p = _find(system, "pca", "*-evecs.dat")
    if p is None:
        return None
    eigvals, expect = [], False
    with open(p) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("****"):
                expect = True
                continue
            if expect:
                parts = s.split()
                # a mode header line is: "<mode index> <eigenvalue>"
                if len(parts) >= 2:
                    try:
                        eigvals.append(float(parts[1]))
                    except ValueError:
                        pass
                expect = False
    eig = np.array(eigvals, dtype=float)
    if eig.size == 0:
        return None
    frac = eig / eig.sum()
    return pd.DataFrame({"mode": np.arange(1, len(eig) + 1),
                         "frac": frac,
                         "cumulative": np.cumsum(frac),
                         "eigenvalue": eig})


def hbonds(system):
    """Average hydrogen-bond table; keeps only protein-ligand contacts."""
    p = _find(system, "hbond", "*_avg.dat")
    if p is None:
        return None
    d = pd.read_csv(p, sep=r"\s+", comment="#", header=None,
                    names=["acceptor", "donorH", "donor", "frames",
                           "frac", "avg_dist", "avg_ang"], engine="python")

    def _resnum(field):
        m = re.match(r"[A-Z0-9]{1,4}_(\d+)", str(field).split("@")[0])
        return int(m.group(1)) if m else None

    # The ligand is the pseudo-residue numbered N_RES+1 (e.g. LIG_551 / RM5_551),
    # so the interaction is protein-ligand if exactly one side sits above N_RES.
    def _is_pl(r):
        a, dn = _resnum(r["acceptor"]), _resnum(r["donor"])
        return (a is not None and dn is not None) and ((a > N_RES) != (dn > N_RES))
    d = d[d.apply(_is_pl, axis=1)].copy()

    def partner(r):
        """Return the protein side of the interaction as e.g. 'Asp533'."""
        for field in (r["acceptor"], r["donor"]):
            tok = str(field).split("@")[0]
            m = re.match(r"([A-Z]{2,4})_(\d+)", tok)
            if m and int(m.group(2)) <= N_RES:
                aa, num = m.group(1), m.group(2)
                aa = {"HIE": "HIS", "HID": "HIS", "HIP": "HIS",
                      "ASH": "ASP", "GLH": "GLU", "CYX": "CYS"}.get(aa, aa)
                return f"{aa.capitalize()}{num}", int(num)
        return None, None

    got = [partner(r) for _, r in d.iterrows()]
    d["residue"] = [g[0] for g in got]
    d["resid"] = [g[1] for g in got]
    d = d[d["residue"].notna()]
    agg = (d.groupby(["residue", "resid"], as_index=False)
             .agg(occupancy=("frac", "sum"),
                  avg_dist=("avg_dist", "mean"),
                  avg_ang=("avg_ang", "mean"),
                  n_bonds=("frac", "size")))
    agg["occupancy"] = agg["occupancy"].clip(upper=1.0)
    return agg.sort_values("occupancy", ascending=False)


def mmgbsa(system):
    """Parse the 'Differences (Complex - Receptor - Ligand)' block."""
    p = _find(system, "mmgbsa", "*FINAL_RESULTS_MMPBSA.dat")
    if p is None:
        return None
    txt = open(p, encoding="utf-8", errors="ignore").read()
    block = txt.split("Differences (Complex - Receptor - Ligand)")[-1]
    out = {}
    for key in ["VDWAALS", "EEL", "EGB", "ESURF",
                "DELTA G gas", "DELTA G solv", "DELTA TOTAL"]:
        m = re.search(rf"^{re.escape(key)}\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
                      block, re.MULTILINE)
        if m:
            out[key] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    m = re.search(r"using\s+([\d.]+)\s+complex frames", txt)
    out["n_frames"] = float(m.group(1)) if m else np.nan
    return out


def equilibrated(v, frac=0.5):
    """Second half of a series, used for equilibrium averages."""
    return np.asarray(v)[int(len(v) * (1 - frac)):]


def binding_site_residues(systems, min_occ=0.05, top=None):
    """Residues that form protein-ligand H-bonds above ``min_occ`` in any
    ligand system, ordered by summed occupancy across systems (data-derived
    replacement for the example's hard-coded Mpro active site)."""
    tot = {}
    for s in systems:
        hb = hbonds(s)
        if hb is None:
            continue
        for _, r in hb.iterrows():
            if r["occupancy"] >= min_occ:
                tot[int(r["resid"])] = tot.get(int(r["resid"]), 0.0) + r["occupancy"]
    ordered = sorted(tot, key=tot.get, reverse=True)
    return sorted(ordered[:top]) if top else sorted(ordered)
