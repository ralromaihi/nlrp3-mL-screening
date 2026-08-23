"""Figure 14 - R-group decomposition and structure-activity trends.

The dominant series among the top-ranked screening hits is a flavone
(2-phenyl-4H-chromen-4-one) core. Decomposing that series onto its nine
substitution vectors turns the model's ranking into a readable SAR: which
position tolerates which substituent, and how much each one moves the predicted
probability of activity.

Panels: (a) the core with its numbered substitution vectors; (b) how often each
substituent occupies each position; (c) the change in mean predicted score for
every occupied position/substituent pair; (d) the R1 x R2 combination map;
(e) predicted-score distribution of the series against the whole library;
(f) the highest-scoring members of the series.

All values are read from `interpretability/rgroups/` and `screen/`.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Patch

import mpl_style as S
import _common as C
import _mol_draw as MD

S.apply_style()

RG_DIR = ("interpretability", "rgroups")
POSITIONS = [f"R{i}" for i in range(1, 10)]
MIN_N = 3          # a position/substituent pair needs this many members to be shown
N_STRUCT = 5       # exemplar structures in panel (f)

# diverging map anchored on the series mean: cyan (worse) - white - red (better)
DIVERGING = LinearSegmentedColormap.from_list(
    "npg_div", [S.C_INACTIVE, "#DCF2F7", "#FFFFFF", "#FBD9D2", S.C_ACTIVE])


def load_series():
    """R-group assignments of the selected series, with the model score."""
    return pd.read_csv(C.P(*RG_DIR, "02_rgroup_assignments.csv"))


def load_core():
    with open(C.P(*RG_DIR, "01_selected_core_scaffold.smi")) as fh:
        return fh.read().strip().split()[0]


def position_effects(df, min_n=MIN_N):
    """Mean score and delta vs the series mean for each position/substituent."""
    grand = df["score_mean"].mean()
    rows = []
    for pos in POSITIONS:
        if pos not in df.columns:
            continue
        for label, grp in df.groupby(pos):
            if len(grp) < min_n:
                continue
            rows.append(dict(position=pos, label=label,
                             group=MD.rgroup_label(label), n=len(grp),
                             score_mean=grp["score_mean"].mean(),
                             delta=grp["score_mean"].mean() - grand))
    return pd.DataFrame(rows), grand


def figure14():
    df = load_series()
    core = load_core()
    core_r = df["Core"].iloc[0]
    eff, grand = position_effects(df)
    counts = pd.read_csv(C.P(*RG_DIR, "03_rgroup_summary.csv"))
    r1r2_mean = pd.read_csv(C.P(*RG_DIR, "05_R1xR2_mean_score.csv"), index_col=0)
    r1r2_n = pd.read_csv(C.P(*RG_DIR, "05_R1xR2_counts.csv"), index_col=0)
    screen = pd.read_csv(C.P("screen", "03_screen_predictions.csv"))

    fig = plt.figure(figsize=(7.2, 7.8))
    gs = fig.add_gridspec(3, 6, height_ratios=[0.92, 1.0, 0.56],
                          hspace=0.50, wspace=1.15,
                          left=0.095, right=0.985, top=0.945, bottom=0.065)

    # -- (a) the core and its substitution vectors ----------------------------
    ax = fig.add_subplot(gs[0, 0:2])
    MD.show_mol(ax, MD.mol_image(core_r),
                title="Flavone core of the dominant series",
                subtitle=f"{len(df)} library members", title_size=8.0, sub_size=7.0)
    S.panel_label(ax, "a", dx=-0.10, dy=1.20)

    # -- (b) substituent occupancy per position -------------------------------
    ax = fig.add_subplot(gs[0, 2:4])
    occ = (df[POSITIONS].apply(lambda c: c.map(MD.rgroup_label))
           .apply(pd.Series.value_counts).fillna(0))
    order = ["H", "OH", "OCH$_3$"]
    order += [g for g in occ.index if g not in order]
    occ = occ.reindex(order).dropna(how="all")
    col_of = {"H": S.C_MUTED, "OH": S.C_ACTIVE, "OCH$_3$": S.C_INACTIVE}
    x = np.arange(len(POSITIONS))
    bottom = np.zeros(len(POSITIONS))
    for g in occ.index:
        v = occ.loc[g, POSITIONS].values.astype(float)
        ax.bar(x, v, 0.74, bottom=bottom, color=col_of.get(g, S.C_ACCENT),
               edgecolor=S.C_INK, linewidth=0.7, label=g)
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels(POSITIONS, fontsize=7.4)
    ax.set_ylabel("Library members")
    ax.set_ylim(0, len(df) * 1.42)
    ax.legend(loc="upper center", ncol=2, fontsize=6.8, handlelength=1.0,
              columnspacing=0.9)
    ax.set_title("Substituent occupancy by position", pad=6)
    S.panel_label(ax, "b", dx=-0.24)

    # -- (c) score distribution of the series vs the screening library --------
    ax = fig.add_subplot(gs[0, 4:6])
    bins = np.linspace(0, max(screen["score_mean"].max(), df["score_mean"].max()), 46)
    ax.hist(screen["score_mean"], bins=bins, color=S.C_BASE, alpha=0.75,
            edgecolor="none", label=f"Library (n={len(screen)})", density=True)
    ax.hist(df["score_mean"], bins=bins, color=S.C_ACTIVE, alpha=0.80,
            edgecolor="none", label=f"Series (n={len(df)})", density=True)
    ax.axvline(grand, color=S.C_INK, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Predicted probability of activity")
    ax.set_ylabel("Density")
    ax.set_yscale("log")
    ax.annotate(f"series mean {grand:.3f}", xy=(grand, ax.get_ylim()[0] * 3.0),
                xytext=(0.40, 0.12), textcoords="axes fraction",
                fontsize=6.6, fontweight="bold", color=S.C_INK,
                arrowprops=dict(arrowstyle="-", color=S.C_INK, linewidth=0.8))
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("Series enrichment in the screen", pad=6)
    S.panel_label(ax, "c", dx=-0.26)

    # -- (d) position x substituent effect map --------------------------------
    ax = fig.add_subplot(gs[1, 0:4])
    groups = [g for g in ["OH", "H", "OCH$_3$"] if g in set(eff["group"])]
    groups += sorted(set(eff["group"]) - set(groups))
    M = np.full((len(groups), len(POSITIONS)), np.nan)
    N = np.zeros_like(M)
    for _, r in eff.iterrows():
        M[groups.index(r["group"]), POSITIONS.index(r["position"])] = r["delta"]
        N[groups.index(r["group"]), POSITIONS.index(r["position"])] = r["n"]
    vmax = np.nanmax(np.abs(M)) * 1.02
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(M, cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(POSITIONS)))
    ax.set_xticklabels(POSITIONS, fontsize=8)
    ax.set_yticks(np.arange(len(groups)))
    ax.set_yticklabels(groups, fontsize=8)
    ax.set_xticks(np.arange(-.5, len(POSITIONS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(groups), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for i in range(len(groups)):
        for j in range(len(POSITIONS)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=8,
                        color="#C9C9C9", fontweight="bold")
                continue
            strong = abs(M[i, j]) > 0.62 * vmax
            ax.text(j, i - 0.13, f"{M[i, j]:+.3f}", ha="center", va="center",
                    fontsize=6.9, fontweight="bold",
                    color="white" if strong else S.C_INK)
            ax.text(j, i + 0.24, f"n={int(N[i, j])}", ha="center", va="center",
                    fontsize=6.0, fontweight="bold",
                    color="#F2F2F2" if strong else S.C_MUTED)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055,
                      pad=0.20, aspect=42)
    cb.set_label("Δ predicted probability vs series mean", fontsize=7.6,
                 fontweight="bold")
    cb.ax.tick_params(labelsize=6.8)
    cb.outline.set_linewidth(0.8)
    ax.set_ylabel("Substituent")
    ax.set_title(f"Substituent effect by position (pairs with n ≥ {MIN_N})", pad=6)
    S.panel_label(ax, "d", dx=-0.10)

    # -- (e) R1 x R2 combination map ------------------------------------------
    ax = fig.add_subplot(gs[1, 4:6])
    r1 = list(r1r2_mean.index)
    r2 = list(r1r2_mean.columns)
    V = r1r2_mean.values.astype(float)
    Nc = r1r2_n.reindex(index=r1, columns=r2).values.astype(float)
    vmax2 = np.nanmax(np.abs(V - grand)) * 1.02
    im2 = ax.imshow(V - grand, cmap=DIVERGING,
                    norm=TwoSlopeNorm(vmin=-vmax2, vcenter=0.0, vmax=vmax2),
                    aspect="auto")
    ax.set_xticks(range(len(r2)))
    ax.set_xticklabels([MD.rgroup_label(c) for c in r2], fontsize=8)
    ax.set_yticks(range(len(r1)))
    ax.set_yticklabels([MD.rgroup_label(c) for c in r1], fontsize=8)
    ax.set_xticks(np.arange(-.5, len(r2), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(r1), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for i in range(len(r1)):
        for j in range(len(r2)):
            if np.isnan(V[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=8,
                        color="#C9C9C9", fontweight="bold")
                continue
            strong = abs(V[i, j] - grand) > 0.62 * vmax2
            ax.text(j, i - 0.11, f"{V[i, j]:.3f}", ha="center", va="center",
                    fontsize=6.9, fontweight="bold",
                    color="white" if strong else S.C_INK)
            ax.text(j, i + 0.22, f"n={int(Nc[i, j])}", ha="center", va="center",
                    fontsize=6.0, fontweight="bold",
                    color="#F2F2F2" if strong else S.C_MUTED)
    ax.set_xlabel("R2")
    ax.set_ylabel("R1")
    ax.set_title("R1 × R2 combinations\n(cell = mean predicted probability)",
                 pad=6, fontsize=9)
    S.panel_label(ax, "e", dx=-0.26)

    # -- (f) highest-scoring members of the series ----------------------------
    top = df.nlargest(N_STRUCT, "score_mean")
    sub_gs = gs[2, :].subgridspec(1, N_STRUCT, wspace=0.14)
    for k, (_, r) in enumerate(top.iterrows()):
        axm = fig.add_subplot(sub_gs[0, k])
        MD.show_mol(axm, MD.mol_image(r["canonical_smiles"]),
                    title=str(r["public_id"]),
                    subtitle=f"p(active) = {r['score_mean']:.3f}",
                    title_size=7.6, sub_size=6.6, sub_color=S.C_ACTIVE)
        if k == 0:
            S.panel_label(axm, "f", dx=-0.16, dy=1.20)

    fig.text(0.5, 0.012, "Positions are the numbered attachment vectors of the core in "
             "panel (a); values are model predictions, not measured potencies.",
             ha="center", fontsize=7.0, fontweight="bold", color=S.C_MUTED)

    S.save(fig, C.OUT, "Figure_14_rgroup_sar")


if __name__ == "__main__":
    print("Figure 14")
    figure14()
