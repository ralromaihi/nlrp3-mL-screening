"""Figure 2 - Scaffold-based data splitting.

Panels: (a) train / validation / test composition with distinct scaffold-group
counts, (b) pIC50 balance across splits, (c) Bemis-Murcko scaffold-group size
distribution, (d) active-fraction stability across the three scaffold-split
replicates (seeds).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mpl_style as S
import _common as C

S.apply_style()

ORDER = ["train", "val", "test"]


def _load_seed(seed):
    df = pd.read_csv(C.P("splits", f"scaffold_seed{seed}.csv"))
    return C.add_scaffold(df)


def figure2():
    seeds = {s: _load_seed(s) for s in C.SEEDS}
    main = seeds[C.SEEDS[0]]                      # seed 1 for the detailed panels

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(hspace=0.52, wspace=0.34, left=0.09, right=0.985,
                        top=0.93, bottom=0.10)

    # -- (a) split composition -------------------------------------------------
    ax = axes[0, 0]
    rows = [int((main["split"] == k).sum()) for k in ORDER]
    grps = [main[main["split"] == k]["scaffold"].nunique() for k in ORDER]
    x = np.arange(3)
    ax.bar(x - 0.19, rows, width=0.36, color=[S.SPLIT_COLOR[k] for k in ORDER],
           edgecolor=S.C_INK, linewidth=0.9)
    ax.bar(x + 0.19, grps, width=0.36, color=[S.SPLIT_COLOR[k] for k in ORDER],
           edgecolor=S.C_INK, linewidth=0.9, alpha=0.45, hatch="///")
    for xi, (v, g) in enumerate(zip(rows, grps)):
        ax.text(xi - 0.19, v + 8, f"{v:,}", ha="center", fontsize=7, fontweight="bold")
        ax.text(xi + 0.19, g + 8, f"{g:,}", ha="center", fontsize=7, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([S.SPLIT_LABEL[k] for k in ORDER])
    ax.set_ylabel("Count"); ax.set_ylim(0, max(rows) * 1.22)
    ax.legend(handles=[Patch(facecolor="#9E9E9E", edgecolor=S.C_INK, label="Compounds"),
                       Patch(facecolor="#9E9E9E", edgecolor=S.C_INK, alpha=0.45,
                             hatch="///", label="Scaffold groups")],
              loc="upper right", fontsize=7.4)
    ax.set_title("Split composition (seed 1)", pad=6)
    S.panel_label(ax, "a", dx=-0.155)

    # -- (b) pIC50 balance across splits (violin + box) ------------------------
    ax = axes[0, 1]
    data = [main[main["split"] == k]["pIC50"].dropna() for k in ORDER]
    vp = ax.violinplot(data, positions=x, widths=0.72, showextrema=False)
    for body, k in zip(vp["bodies"], ORDER):
        body.set_facecolor(S.SPLIT_COLOR[k]); body.set_alpha(0.42)
        body.set_edgecolor(S.C_INK); body.set_linewidth(0.9)
    bp = ax.boxplot(data, positions=x, widths=0.16, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", linewidth=1.5),
                    boxprops=dict(linewidth=0.9), whiskerprops=dict(linewidth=0.9),
                    capprops=dict(linewidth=0.9))
    for patch, k in zip(bp["boxes"], ORDER):
        patch.set_facecolor(S.SPLIT_COLOR[k]); patch.set_edgecolor(S.C_INK)
    ax.axhline(C.ACTIVE_CUTOFF, color=S.C_ACTIVE, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels([S.SPLIT_LABEL[k] for k in ORDER])
    ax.set_ylabel("pIC$_{50}$")
    ax.set_title("Potency balance across splits", pad=6)
    S.panel_label(ax, "b", dx=-0.155)

    # -- (c) scaffold group size distribution ----------------------------------
    ax = axes[1, 0]
    gsz = main.groupby("scaffold").size().values
    bins = np.logspace(0, np.log10(max(gsz.max(), 2)) + 0.05, 22)
    ax.hist(gsz, bins=bins, color=S.C_ACCENT, edgecolor=S.C_INK, linewidth=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Compounds per scaffold group"); ax.set_ylabel("Number of groups")
    ax.axvline(np.median(gsz), color=S.C_ACTIVE, linestyle="--", linewidth=1.4)
    ax.text(np.median(gsz) * 1.25, ax.get_ylim()[1] * 0.45,
            f"median = {int(np.median(gsz))}\nlargest = {int(gsz.max())}\n"
            f"singletons = {int((gsz == 1).sum())}",
            color=S.C_ACTIVE, fontsize=7.0, fontweight="bold")
    ax.set_title("Scaffold group sizes", pad=6)
    S.panel_label(ax, "c", dx=-0.155)

    # -- (d) active-fraction stability across seeds ----------------------------
    ax = axes[1, 1]
    for k in ORDER:
        fr = [seeds[s][seeds[s]["split"] == k]["Active"].mean() * 100 for s in C.SEEDS]
        ax.plot(C.SEEDS, fr, "-o", color=S.SPLIT_COLOR[k], markersize=6, linewidth=1.9,
                markeredgecolor="white", markeredgewidth=0.9, label=S.SPLIT_LABEL[k])
    ax.axhline(48.0, color=S.C_INK, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xticks(C.SEEDS); ax.set_xlabel("Scaffold-split replicate (seed)")
    ax.set_ylabel("Active compounds (%)")
    ax.set_ylim(30, 65)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=7.4)
    ax.set_title("Class balance across replicates", pad=6)
    S.panel_label(ax, "d", dx=-0.155)

    S.save(fig, C.OUT, "Figure_2_scaffold_splitting")


if __name__ == "__main__":
    print("Figure 2")
    figure2()
