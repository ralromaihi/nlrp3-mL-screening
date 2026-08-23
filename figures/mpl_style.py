"""NLRP3 QSAR manuscript figures.


"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

# --- Nature Publishing Group qualitative palette -------------------------------
NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
       "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"]

# Semantic assignments used consistently across every figure
C_ACTIVE   = "#E64B35"   # red      - actives / hits / positive class
C_INACTIVE = "#4DBBD5"   # cyan     - inactives / negative class
C_TRAIN    = "#3C5488"   # navy     - train split
C_VAL      = "#00A087"   # teal     - validation split
C_TEST     = "#E64B35"   # red      - test split
C_BEST     = "#E64B35"   # red      - XGBoost (highlighted best model)
C_BASE     = "#8491B4"   # grey-blue- descriptor baseline models
C_ACCENT   = "#F39B7F"   # salmon
C_MUTED    = "#B09C85"   # taupe
C_INK      = "#1A1A1A"   # near-black for text / axes

# Sequential ramp for continuous colour maps (NPG-compatible, monotone lightness)
SEQ = ["#3C5488", "#4DBBD5", "#91D1C2", "#F39B7F", "#E64B35"]

# ---------------------------------------------------------------------------
# Machine-learning models.
#
# Fixed plot order (best first). XGBoost is the highlighted best model and is
# always red; the four descriptor baselines share the grey-blue baseline colour
# for grouped comparisons but each also has a distinct tint for per-model curves.
# ---------------------------------------------------------------------------
MODELS = ["XGB", "RF", "LR", "GB", "ANN"]
MODEL_LABEL = {"XGB": "XGBoost", "RF": "Random forest", "LR": "Logistic reg.",
               "GB": "Gradient boosting", "ANN": "Neural net"}
MODEL_SHORT = {"XGB": "XGB", "RF": "RF", "LR": "LR", "GB": "GB", "ANN": "ANN"}
# Distinct tint per model (used only where individual models must be told apart)
MODEL_COLOR = {"XGB": "#E64B35", "RF": "#3C5488", "LR": "#00A087",
               "GB": "#F39B7F", "ANN": "#8491B4"}
BEST_MODEL = "XGB"

# Data-split semantic colours
SPLIT_COLOR = {"train": C_TRAIN, "val": C_VAL, "test": C_TEST}
SPLIT_LABEL = {"train": "Train", "val": "Validation", "test": "Test"}

# Applicability-domain buckets
AD_COLORS = {"in_domain": "#00A087", "out_of_domain": "#B09C85"}

# Per-seed colours (3 scaffold splits) for overlaying curves
SEED_COLOR = {1: "#3C5488", 2: "#00A087", 3: "#F39B7F"}

# ---------------------------------------------------------------------------
# Molecular-dynamics systems (NLRP3 NACHT domain).
#
# Fixed plot order: apo enzyme, the 7ALV reference complex, then the five
# prioritised natural-product compounds in the docking/MD series order 1-5.
# Display labels carry the library catalogue code only (no leading index), per
# the manuscript convention. Each system keeps ONE colour and ONE line style
# across every MD figure so the key learned once is readable everywhere.
# ---------------------------------------------------------------------------
MD_SYSTEMS = [
    # folder,          label,        colour,     linestyle,          marker
    ("APO",         "Apo",        "#7E6148", (0, (5, 2)),        "o"),
    ("7ALV",        "7ALV (ref)", "#3C5488", (0, (6, 2, 1, 2)),  "s"),
    ("1-HY-N2600",  "HY-N2600",   "#E64B35", "-",                "^"),
    ("2-HY-B0442A", "HY-B0442A",  "#4DBBD5", "-",                "v"),
    ("3-HY-N0622",  "HY-N0622",   "#00A087", "-",                "D"),
    ("4-HY-N2299",  "HY-N2299",   "#F39B7F", "-",                "P"),
    ("5-HY-B1227",  "HY-B1227",   "#8491B4", "-",                "X"),
]

MD_COLOR = {s[0]: s[2] for s in MD_SYSTEMS}
MD_LABEL = {s[0]: s[1] for s in MD_SYSTEMS}
MD_LS = {s[0]: s[3] for s in MD_SYSTEMS}
MD_MARKER = {s[0]: s[4] for s in MD_SYSTEMS}

# The apo enzyme and the crystallographic complex are the two baselines every
# compound is judged against, so they are drawn heavier and on top.
MD_REFERENCE = ("APO", "7ALV")
MD_LW = {s[0]: (2.4 if s[0] in MD_REFERENCE else 1.4) for s in MD_SYSTEMS}
MD_Z = {s[0]: (6 if s[0] in MD_REFERENCE else 3) for s in MD_SYSTEMS}

# Systems that contain a ligand (apo has none)
MD_LIGAND_SYSTEMS = [s[0] for s in MD_SYSTEMS if s[0] != "APO"]

# NLRP3 NACHT-domain construct length (residues 1-550 in the simulated topology)
NLRP3_N_RES = 550


def _serif_stack():
    """Prefer real Times New Roman; fall back to metric-compatible serifs."""
    for name in ("Times New Roman", "Nimbus Roman No9 L", "Liberation Serif",
                 "FreeSerif", "DejaVu Serif"):
        try:
            if findfont(FontProperties(family=name), fallback_to_default=False):
                return name
        except Exception:
            continue
    return "serif"


FONT = _serif_stack()


def apply_style():
    mpl.rcParams.update({
        # ---- typography: Times New Roman, bold everywhere -------------------
        "font.family": "serif",
        "font.serif": [FONT, "Times New Roman", "DejaVu Serif"],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "mathtext.fontset": "stix",
        "mathtext.default": "bf",

        # ---- axes / spines ---------------------------------------------------
        "axes.edgecolor": C_INK,
        "axes.labelcolor": C_INK,
        "text.color": C_INK,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "axes.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=NPG),

        # ---- ticks -----------------------------------------------------------
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,

        # ---- legend ----------------------------------------------------------
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.columnspacing": 1.1,
        "legend.handletextpad": 0.5,

        # ---- output ----------------------------------------------------------
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",   # keep text editable in the SVG
        "pdf.fonttype": 42,
    })


def panel_label(ax, letter, dx=-0.16, dy=1.06, size=13):
    """Bold lowercase panel tag in the Nature style (a, b, c ...)."""
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=size, fontweight="bold", va="top", ha="left",
            color=C_INK, family="serif")


def bold_all(ax):
    """Force bold on tick labels, which rcParams does not always cover."""
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontweight("bold")
    if ax.get_legend():
        for t in ax.get_legend().get_texts():
            t.set_fontweight("bold")


def save(fig, outdir, name):
    """Write SVG (primary) plus PNG and PDF companions."""
    for ax in fig.get_axes():
        bold_all(ax)
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("svg", "png", "pdf"):
        p = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(p, format=ext)
        paths.append(p)
    plt.close(fig)
    print(f"  saved {name}  ->  " + ", ".join(os.path.basename(p) for p in paths))
    return paths
