"""Figure 1 - Dataset curation and chemical space of the NLRP3 inhibitor set.

Panels: (a) curation cascade from raw ChEMBL records to unique compounds,
(b) pIC50 distribution with the 1 uM activity cut-off, (c) active/inactive
class balance, (d) potency vs molecular weight, (e) polarity landscape,
(f) ten most frequent Bemis-Murcko scaffolds, (g) property profile radar.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mpl_style as S
import _common as C

S.apply_style()


def figure1():
    props = pd.read_csv(C.P("compound_level_with_properties.csv"))
    # raw / intermediate record counts for the curation cascade
    n_raw = sum(1 for _ in open(C.P("CHEMBL1741208_raw.csv"))) - 1
    n_activities = sum(1 for _ in open(C.P("row_level_with_pIC50.csv"))) - 1
    n_unique = len(props)

    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(3, 6, hspace=0.62, wspace=1.5,
                          left=0.08, right=0.985, top=0.945, bottom=0.075)

    # -- (a) curation cascade --------------------------------------------------
    ax = fig.add_subplot(gs[0, 0:3])
    steps = ["Raw ChEMBL\nrecords", "IC$_{50}$ activities\n(pIC$_{50}$ derived)",
             "Unique curated\ncompounds"]
    vals = [n_raw, n_activities, n_unique]
    cols = [S.C_MUTED, S.C_MUTED, S.C_BEST]
    b = ax.bar(range(3), vals, color=cols, edgecolor=S.C_INK, linewidth=0.9, width=0.62)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + n_raw * 0.02, f"{int(v):,}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(steps, fontsize=7.2)
    ax.set_ylabel("Records retained"); ax.set_ylim(0, max(vals) * 1.20)
    ax.set_title("Curation cascade", pad=6)
    S.panel_label(ax, "a", dx=-0.155)

    # -- (b) pIC50 distribution ------------------------------------------------
    ax = fig.add_subplot(gs[0, 3:6])
    ax.hist(props["pIC50"], bins=40, color=S.C_TRAIN, edgecolor="white", linewidth=0.4)
    ax.axvline(C.ACTIVE_CUTOFF, color=S.C_ACTIVE, linestyle="--", linewidth=1.6)
    ax.text(C.ACTIVE_CUTOFF + 0.08, ax.get_ylim()[1] * 0.92,
            "1 µM\ncut-off", color=S.C_ACTIVE, fontsize=7.4, fontweight="bold", va="top")
    ax.set_xlabel("pIC$_{50}$"); ax.set_ylabel("Compounds")
    ax.set_title("Potency distribution", pad=6)
    S.panel_label(ax, "b", dx=-0.155)

    # -- (c) class balance donut -----------------------------------------------
    ax = fig.add_subplot(gs[1, 0:2])
    n_act = int((props["Active"] == 1).sum()); n_ina = len(props) - n_act
    ax.pie([n_act, n_ina], colors=[S.C_ACTIVE, S.C_INACTIVE],
           startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.6))
    ax.text(0, 0.08, f"{len(props):,}", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(0, -0.22, "compounds", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.legend(handles=[Patch(facecolor=S.C_ACTIVE, label=f"Active  {n_act:,} ({n_act/len(props)*100:.0f}%)"),
                       Patch(facecolor=S.C_INACTIVE, label=f"Inactive  {n_ina:,} ({n_ina/len(props)*100:.0f}%)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7.2, ncol=1)
    ax.set_title("Class balance", pad=2)
    S.panel_label(ax, "c", dx=-0.10, dy=1.02)

    # -- (d) MW vs pIC50 -------------------------------------------------------
    ax = fig.add_subplot(gs[1, 2:4])
    for lab, c, m in [(0, S.C_INACTIVE, "Inactive"), (1, S.C_ACTIVE, "Active")]:
        d = props[props["Active"] == lab]
        ax.scatter(d["MolWt"], d["pIC50"], s=10, c=c, alpha=0.55,
                   linewidths=0, label=m, rasterized=True)
    ax.axhline(C.ACTIVE_CUTOFF, color=S.C_INK, linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Molecular weight (Da)"); ax.set_ylabel("pIC$_{50}$")
    ax.set_xlim(0, props["MolWt"].quantile(0.99) * 1.05)
    ax.legend(loc="lower right", markerscale=1.8, frameon=True, framealpha=0.92,
              facecolor="white", edgecolor="#C9C9C9", fontsize=7.4)
    ax.set_title("Potency vs size", pad=6)
    S.panel_label(ax, "d", dx=-0.24)

    # -- (e) TPSA vs pIC50 -----------------------------------------------------
    ax = fig.add_subplot(gs[1, 4:6])
    hb = ax.hexbin(props["TPSA"], props["pIC50"], gridsize=22, cmap="YlGnBu",
                   mincnt=1, linewidths=0.15, edgecolors="white")
    cb = fig.colorbar(hb, ax=ax, pad=0.03, fraction=0.055)
    cb.set_label("Count", fontsize=8, fontweight="bold")
    cb.ax.tick_params(labelsize=7)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_xlabel("TPSA (Å$^2$)"); ax.set_ylabel("pIC$_{50}$")
    ax.set_xlim(0, props["TPSA"].quantile(0.99) * 1.05)
    ax.set_title("Polarity landscape", pad=6)
    S.panel_label(ax, "e", dx=-0.26)

    # -- (f) top Murcko scaffolds ----------------------------------------------
    ax = fig.add_subplot(gs[2, 0:3])
    sc = C.add_scaffold(props)
    sc = sc[sc["scaffold"].astype(str).str.len() > 0]
    top = sc["scaffold"].value_counts().head(10)[::-1]
    ax.barh(range(len(top)), top.values, color=S.C_VAL, edgecolor=S.C_INK,
            linewidth=0.8, height=0.72)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"S{len(top)-i}" for i in range(len(top))], fontsize=7.5)
    for i, v in enumerate(top.values):
        ax.text(v + max(top.values) * 0.02, i, str(int(v)), va="center",
                fontsize=7, fontweight="bold")
    ax.set_xlabel("Compounds"); ax.set_ylabel("Scaffold rank")
    ax.set_xlim(0, max(top.values) * 1.16)
    ax.set_title("Ten most frequent scaffolds", pad=6)
    S.panel_label(ax, "f", dx=-0.145, dy=1.13)

    # -- (g) physicochemical radar ---------------------------------------------
    ax = fig.add_subplot(gs[2, 3:6], projection="polar")
    feats = ["MolWt", "LogP", "HBD", "HBA", "TPSA", "RotB"]
    labs = ["MW (Da)", "cLogP", "HBD", "HBA", "TPSA (Å$^2$)", "RotB"]
    fmt = ["{:.0f}", "{:.2f}", "{:.0f}", "{:.0f}", "{:.0f}", "{:.0f}"]
    lo = props[feats].quantile(0.02); hi = props[feats].quantile(0.98)
    ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist()
    ang += ang[:1]

    med = {}
    for lab, c, nm in [(1, S.C_ACTIVE, "Active"), (0, S.C_INACTIVE, "Inactive")]:
        m = props[props["Active"] == lab][feats].median()
        med[lab] = m
        v = ((m - lo) / (hi - lo)).clip(0, 1).tolist()
        v += v[:1]
        ax.plot(ang, v, color=c, linewidth=1.9, label=nm)
        ax.fill(ang, v, color=c, alpha=0.20)

    pos = ax.get_position()
    cx, cy = pos.x0 + pos.width / 2, pos.y0 + pos.height / 2
    k_s = 0.60
    ax.set_position([cx - pos.width * k_s / 2, cy - pos.height * k_s / 2 - 0.012,
                     pos.width * k_s, pos.height * k_s])

    for k, f in enumerate(feats):
        for dy, col, val in ((6.5, S.C_ACTIVE, med[1][f]),
                             (-6.5, S.C_INACTIVE, med[0][f])):
            ax.annotate(fmt[k].format(val), xy=(ang[k], 1.17),
                        textcoords="offset points", xytext=(0, dy),
                        color=col, fontsize=6.4, fontweight="bold",
                        ha="center", va="center", annotation_clip=False, zorder=6)

    ax.set_xticks(ang[:-1]); ax.set_xticklabels([])
    for k, lb in enumerate(labs):
        ax.annotate(lb, xy=(ang[k], 1.52), ha="center", va="center",
                    fontsize=7.0, fontweight="bold", color=S.C_INK,
                    annotation_clip=False)
    ax.set_yticks([0.25, 0.5, 0.75]); ax.set_yticklabels([])
    ax.set_ylim(0, 1); ax.grid(color="#C9C9C9", linewidth=0.6)
    ax.spines["polar"].set_edgecolor("#C9C9C9")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=7.4)
    ax.set_title("Property profile (median values)", pad=40, fontsize=9)
    S.panel_label(ax, "g", dx=-0.62, dy=1.60)

    S.save(fig, C.OUT, "Figure_1_dataset_curation_chemical_space")


if __name__ == "__main__":
    print("Figure 1")
    figure1()
