"""MD Figures 7-9: backbone/ligand stability (RMSD), residue flexibility (RMSF),
compactness (radius of gyration) for the NLRP3 simulations.

System order in every panel: Apo, 7ALV reference, then the five prioritised
compounds HY-N2600, HY-B0442A, HY-N0622, HY-N2299, HY-B1227.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpl_style as S
import md_io as M

OUT = os.path.join(M.ROOT, "Manuscript", "Figures")
S.apply_style()
SYS = [s[0] for s in S.MD_SYSTEMS]

EQ_NS = int(M.TOTAL_NS * 0.5)
EQ_LABEL = f"last {EQ_NS} ns"

# Residues that hydrogen-bond to the ligands (data-derived binding site)
SITE = M.binding_site_residues(S.MD_LIGAND_SYSTEMS, min_occ=0.05)


def smooth(v, w=100):
    """Running mean over w frames (w * NS_PER_FRAME ns)."""
    return pd.Series(v).rolling(w, center=True, min_periods=1).mean().to_numpy()


def legend_handles(systems=None):
    systems = systems or SYS
    return [Line2D([0], [0], color=S.MD_COLOR[s], linestyle=S.MD_LS[s],
                   linewidth=1.9, label=S.MD_LABEL[s]) for s in systems]


# ============================================================================
# FIGURE 7 - Structural stability (backbone + ligand RMSD)
# ============================================================================
def figure7():
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(3, 3, hspace=0.70, wspace=0.42,
                          left=0.085, right=0.985, top=0.885, bottom=0.075)

    # -- (a) backbone RMSD time series ----------------------------------------
    ax = fig.add_subplot(gs[0, :])
    for s in SYS:
        t, v = M.rmsd(s, "Backbone")
        ax.plot(t, v, color=S.MD_COLOR[s], alpha=0.16, linewidth=0.4)
        ax.plot(t, smooth(v), color=S.MD_COLOR[s], linestyle=S.MD_LS[s],
                linewidth=S.MD_LW[s], zorder=S.MD_Z[s])
    ax.set_xlabel("Time (ns)"); ax.set_ylabel("Backbone RMSD (Å)")
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, None)
    ax.legend(handles=legend_handles(), ncol=7, fontsize=6.6, loc="lower center",
              bbox_to_anchor=(0.5, 1.24), columnspacing=0.8)
    ax.set_title("Protein backbone stability", pad=8)
    S.panel_label(ax, "a", dx=-0.062, dy=1.40)

    # -- (b) equilibrium RMSD distributions -----------------------------------
    ax = fig.add_subplot(gs[1, :])
    data = [M.equilibrated(M.rmsd(s, "Backbone")[1]) for s in SYS]
    x = np.arange(len(SYS))
    vp = ax.violinplot(data, positions=x, widths=0.74, showextrema=False)
    for b, s in zip(vp["bodies"], SYS):
        b.set_facecolor(S.MD_COLOR[s]); b.set_alpha(0.45)
        b.set_edgecolor(S.C_INK); b.set_linewidth(0.8)
    bp = ax.boxplot(data, positions=x, widths=0.16, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", linewidth=1.4),
                    boxprops=dict(linewidth=0.8), whiskerprops=dict(linewidth=0.8),
                    capprops=dict(linewidth=0.8))
    for p, s in zip(bp["boxes"], SYS):
        p.set_facecolor(S.MD_COLOR[s]); p.set_edgecolor(S.C_INK)
    for xi, d in zip(x, data):
        ax.text(xi, np.percentile(d, 97.5) + 0.14, f"{d.mean():.2f}",
                ha="center", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([S.MD_LABEL[s] for s in SYS], fontsize=6.8)
    ax.set_ylabel("Backbone RMSD (Å)")
    ax.set_title(f"Equilibrium RMSD ({EQ_LABEL})", pad=6)
    S.panel_label(ax, "b", dx=-0.062, dy=1.20)

    # -- (c) ligand RMSD time series ------------------------------------------
    ax = fig.add_subplot(gs[2, 0:2])
    for s in S.MD_LIGAND_SYSTEMS:
        t, v = M.ligand_rmsd(s)
        if v is None:
            continue
        ax.plot(t, v, color=S.MD_COLOR[s], alpha=0.14, linewidth=0.4)
        ax.plot(t, smooth(v), color=S.MD_COLOR[s], linestyle=S.MD_LS[s],
                linewidth=S.MD_LW[s], zorder=S.MD_Z[s])
    ax.set_xlabel("Time (ns)"); ax.set_ylabel("Ligand RMSD (Å)")
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, None)
    ax.legend(handles=legend_handles(S.MD_LIGAND_SYSTEMS), ncol=2, fontsize=6.2,
              loc="upper left")
    ax.set_title("Ligand displacement within the binding site", pad=6)
    S.panel_label(ax, "c", dx=-0.115)

    # -- (d) ligand RMSD equilibrium ------------------------------------------
    ax = fig.add_subplot(gs[2, 2])
    lig = S.MD_LIGAND_SYSTEMS
    m = [M.equilibrated(M.ligand_rmsd(s)[1]).mean() for s in lig]
    e = [M.equilibrated(M.ligand_rmsd(s)[1]).std() for s in lig]
    y = np.arange(len(lig))
    ax.barh(y, m, xerr=e, color=[S.MD_COLOR[s] for s in lig], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66,
            error_kw=dict(elinewidth=0.9, ecolor=S.C_INK, capsize=2))
    for yi, (mm, ee) in enumerate(zip(m, e)):
        ax.text(mm + ee + 0.06, yi, f"{mm:.2f}", va="center", fontsize=6.4, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([S.MD_LABEL[s] for s in lig], fontsize=6.4)
    ax.invert_yaxis(); ax.set_xlabel("Ligand RMSD (Å)")
    ax.set_xlim(0, max(np.array(m) + np.array(e)) * 1.28)
    ax.set_title("Mean ± s.d.", pad=6, fontsize=9)
    S.panel_label(ax, "d", dx=-0.42)

    S.save(fig, OUT, "Figure_7_md_rmsd")


# ============================================================================
# FIGURE 8 - Residue flexibility (RMSF)
# ============================================================================
def figure8():
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(3, 1, hspace=0.58, left=0.085, right=0.985,
                          top=0.90, bottom=0.085)
    res_apo, f_apo = M.rmsf("APO")

    # -- (a) per-residue RMSF --------------------------------------------------
    # Termini fluctuate several-fold more than the folded core; the axis is
    # scaled to the core so the body of the chain stays readable and the peak
    # is called out in text.
    ax = fig.add_subplot(gs[0])
    tail_max = max(np.max(M.rmsf(s)[1]) for s in SYS)
    ymax = tail_max * 1.14
    for s in SYS:
        r, f = M.rmsf(s)
        ax.plot(r, f, color=S.MD_COLOR[s], linestyle=S.MD_LS[s], linewidth=1.0, alpha=0.9)
    for a in SITE:
        ax.axvline(a, color=S.C_ACTIVE, alpha=0.13, linewidth=1.6, zorder=0)
    ax.set_xlabel("Residue number"); ax.set_ylabel("RMSF (Å)")
    ax.set_xlim(1, M.N_RES); ax.set_ylim(0, ymax)
    # locate the residue carrying the tallest fluctuation (a flexible loop)
    pk_s = max(SYS, key=lambda s: np.max(M.rmsf(s)[1]))
    pr, pf = M.rmsf(pk_s); pk_res = int(pr[int(np.argmax(pf))])
    ax.annotate(f"flexible loop\npeak {tail_max:.1f} Å", xy=(pk_res, tail_max),
                xytext=(pk_res + 90, ymax * 0.86), ha="left", fontsize=6.2,
                fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8, color=S.C_INK))
    ax.text(0.005, 0.94, "shaded = ligand H-bond residues", transform=ax.transAxes,
            va="top", fontsize=6.2, fontweight="bold", color=S.C_ACTIVE)
    ax.legend(handles=legend_handles(), ncol=7, fontsize=6.6, loc="lower center",
              bbox_to_anchor=(0.5, 1.16), columnspacing=0.8)
    ax.set_title("Per-residue backbone fluctuation", pad=8)
    S.panel_label(ax, "a", dx=-0.062, dy=1.42)

    # -- (b) difference from apo ----------------------------------------------
    ax = fig.add_subplot(gs[1])
    LIG_ = S.MD_LIGAND_SYSTEMS
    for s in LIG_:
        r, f = M.rmsf(s)
        ax.plot(r, f - f_apo, color=S.MD_COLOR[s], linestyle=S.MD_LS[s], linewidth=1.0)
    ax.axhline(0, color=S.C_INK, linewidth=1.0)
    for a in SITE:
        ax.axvline(a, color=S.C_ACTIVE, alpha=0.13, linewidth=1.6, zorder=0)
    ax.set_xlabel("Residue number"); ax.set_ylabel("ΔRMSF vs apo (Å)")
    ax.set_xlim(1, M.N_RES)
    dmax = max(np.max(np.abs(M.rmsf(s)[1][3:-3] - f_apo[3:-3])) for s in LIG_)
    ax.set_ylim(-dmax * 1.75, dmax * 1.75)
    ax.text(0.995, 0.95, "negative = ligand rigidifies the protein",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
            fontweight="bold", color=S.C_INK)
    ax.legend(handles=legend_handles(LIG_), ncol=3, fontsize=6.2, loc="lower right",
              frameon=True, framealpha=0.92, facecolor="white", edgecolor="#C9C9C9")
    ax.set_title("Ligand-induced change in flexibility", pad=6)
    S.panel_label(ax, "b", dx=-0.062, dy=1.22)

    # -- (c) binding-site residues --------------------------------------------
    ax = fig.add_subplot(gs[2])
    x = np.arange(len(SITE))
    w = 0.8 / len(SYS)
    for j, s in enumerate(SYS):
        r, f = M.rmsf(s)
        rl = list(r)
        vals = [f[rl.index(a)] if a in rl else np.nan for a in SITE]
        ax.bar(x + (j - (len(SYS) - 1) / 2) * w, vals, width=w,
               color=S.MD_COLOR[s], edgecolor=S.C_INK, linewidth=0.35)
    ax.set_xticks(x); ax.set_xticklabels([str(a) for a in SITE], fontsize=6.2)
    ax.set_xlabel("Binding-site residue"); ax.set_ylabel("RMSF (Å)")
    ax.set_xlim(-0.6, len(SITE) - 0.4)
    ax.set_title("Flexibility of ligand-contacting residues", pad=6)
    S.panel_label(ax, "c", dx=-0.062)

    S.save(fig, OUT, "Figure_8_md_rmsf")


# ============================================================================
# FIGURE 9 - Radius of gyration
# ============================================================================
def figure9():
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42,
                          left=0.085, right=0.985, top=0.87, bottom=0.115)

    # -- (a) time series -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    for s in SYS:
        t, v = M.rog(s)
        ax.plot(t, v, color=S.MD_COLOR[s], alpha=0.14, linewidth=0.4)
        ax.plot(t, smooth(v), color=S.MD_COLOR[s], linestyle=S.MD_LS[s],
                linewidth=S.MD_LW[s], zorder=S.MD_Z[s])
    ax.set_xlabel("Time (ns)"); ax.set_ylabel("R$_g$ (Å)")
    ax.set_xlim(0, t[-1])
    ax.legend(handles=legend_handles(), ncol=7, fontsize=6.6, loc="upper center",
              bbox_to_anchor=(0.5, 1.34), columnspacing=0.8)
    ax.set_title("Compactness over the trajectory", pad=6)
    S.panel_label(ax, "a", dx=-0.062, dy=1.34)

    # -- (b) distributions -----------------------------------------------------
    ax = fig.add_subplot(gs[1, 0:2])
    for s in SYS:
        v = M.equilibrated(M.rog(s)[1])
        ax.hist(v, bins=60, density=True, histtype="step", linewidth=S.MD_LW[s],
                color=S.MD_COLOR[s], linestyle=S.MD_LS[s], zorder=S.MD_Z[s])
    ax.set_xlabel("R$_g$ (Å)"); ax.set_ylabel("Density")
    ax.set_title(f"Equilibrium distribution ({EQ_LABEL})", pad=6)
    S.panel_label(ax, "b", dx=-0.115)

    # -- (c) means -------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    m = [M.equilibrated(M.rog(s)[1]).mean() for s in SYS]
    e = [M.equilibrated(M.rog(s)[1]).std() for s in SYS]
    y = np.arange(len(SYS))
    ax.barh(y, m, xerr=e, color=[S.MD_COLOR[s] for s in SYS], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66,
            error_kw=dict(elinewidth=0.9, ecolor=S.C_INK, capsize=2))
    ax.set_yticks(y); ax.set_yticklabels([S.MD_LABEL[s] for s in SYS], fontsize=6.4)
    ax.invert_yaxis(); ax.set_xlabel("R$_g$ (Å)")
    ax.set_xlim(min(m) - 0.6, max(np.array(m) + np.array(e)) + 0.32)
    for yi, (mm, ee) in enumerate(zip(m, e)):
        ax.text(mm + ee + 0.04, yi, f"{mm:.2f}", va="center", fontsize=6.2, fontweight="bold")
    ax.set_title("Mean ± s.d.", pad=6, fontsize=9)
    S.panel_label(ax, "c", dx=-0.42)

    S.save(fig, OUT, "Figure_9_md_radius_of_gyration")


if __name__ == "__main__":
    print("MD Figures 7-9")
    figure7(); figure8(); figure9()
