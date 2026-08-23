"""Render RDKit molecules / fingerprint-bit environments into matplotlib axes.

The chemistry figures (R-group decomposition, SHAP substructures) need real
2-D depictions next to the quantitative panels. RDKit draws to a PNG buffer at
high resolution and the buffer is placed in a normal matplotlib axis, so the
structures sit in the same figure grid, inherit the same panel labels and are
saved through the same `mpl_style.save()` path as everything else.

Drawing options follow the manuscript style: black bonds on white, no atom
indices, wide enough bond length that the depiction survives column-width
reduction.
"""
import io

import numpy as np
import matplotlib.pyplot as plt

import mpl_style as S

_PX = 900          # render size; downsampled by the figure, so err large


def _draw_opts(d, base_font=0.45):
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 2.0
    o.minFontSize = 12
    o.maxFontSize = 34
    o.multipleBondOffset = 0.16
    o.padding = 0.06
    try:
        o.baseFontSize = base_font
    except Exception:
        pass
    return o


def _png(drawer):
    return plt.imread(io.BytesIO(drawer.GetDrawingText()))


def mol_image(smiles, highlight_atoms=None, highlight_bonds=None,
              highlight_color=None, size=_PX):
    """Return an RGBA array of `smiles` drawn by RDKit, or None on failure."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    rdDepictor.Compute2DCoords(mol)
    try:
        rdDepictor.StraightenDepiction(mol)
    except Exception:
        pass

    d = rdMolDraw2D.MolDraw2DCairo(size, size)
    _draw_opts(d)
    col = highlight_color or S.C_ACTIVE
    rgb = tuple(int(col.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hl_a = list(highlight_atoms) if highlight_atoms else []
    hl_b = list(highlight_bonds) if highlight_bonds else []
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol,
        highlightAtoms=hl_a, highlightBonds=hl_b,
        highlightAtomColors={a: rgb for a in hl_a},
        highlightBondColors={b: rgb for b in hl_b},
    )
    d.FinishDrawing()
    return _png(d)


def bit_environment(smiles, center_atom, radius):
    """Atoms and bonds of the Morgan environment (centre, radius) in `smiles`."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, [], []
    if radius == 0:
        return mol, [int(center_atom)], []
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(center_atom))
    bonds = list(env)
    atoms = set([int(center_atom)])
    for b in bonds:
        bd = mol.GetBondWithIdx(b)
        atoms.add(bd.GetBeginAtomIdx())
        atoms.add(bd.GetEndAtomIdx())
    return mol, sorted(atoms), bonds


def bit_image(smiles, center_atom, radius, size=_PX, color=None):
    """Draw the molecule with one Morgan bit environment highlighted."""
    mol, atoms, bonds = bit_environment(smiles, center_atom, radius)
    if mol is None:
        return None
    return mol_image(smiles, highlight_atoms=atoms, highlight_bonds=bonds,
                     highlight_color=color, size=size)


def show_mol(ax, img, title=None, subtitle=None, title_size=8.0,
             sub_size=7.0, sub_color=None, frame=True):
    """Place a rendered depiction in `ax` with an optional caption block."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(frame)
        sp.set_linewidth(0.7)
        sp.set_color("#BFBFBF")
    if img is None:
        ax.text(0.5, 0.5, "structure\nunavailable", ha="center", va="center",
                fontsize=7, color=S.C_MUTED, transform=ax.transAxes)
        return
    ax.imshow(img, interpolation="antialiased")
    if title:
        ax.set_title(title, fontsize=title_size, pad=2.5)
    if subtitle:
        ax.text(0.5, -0.045, subtitle, ha="center", va="top", fontsize=sub_size,
                fontweight="bold", color=sub_color or S.C_INK,
                transform=ax.transAxes)


def rgroup_label(smarts):
    """Human-readable name for an R-group SMILES such as 'CO[*:1]' -> 'OCH3'."""
    key = str(smarts).split("[*:")[0]
    names = {
        "[H]": "H", "": "H",
        "O": "OH", "CO": "OCH$_3$", "C": "CH$_3$",
        "OC": "OCH$_3$", "N": "NH$_2$", "F": "F", "Cl": "Cl", "Br": "Br",
        "CC": "C$_2$H$_5$", "OO": "OOH",
        "CC(C)=CC": "prenyl", "CC(C)=CCC": "prenyl",
    }
    return names.get(key, key if key else "H")
