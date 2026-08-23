"""MD Figures 10-12 and Tables 6-7: principal component analysis, protein-ligand
hydrogen bonding, and MM-GBSA binding free energy for the NLRP3 simulations.

Figure order follows the Results sections: 10 PCA, 11 hydrogen bonds, 12 MM-GBSA.
System order: Apo, 7ALV reference, then HY-N2600, HY-B0442A, HY-N0622,
HY-N2299, HY-B1227.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import mpl_style as S
import md_io as M

OUT = os.path.join(M.ROOT, "Manuscript", "Figures")
TOUT = os.path.join(M.ROOT, "Manuscript", "Tables")
os.makedirs(TOUT, exist_ok=True)
S.apply_style()
SYS = [s[0] for s in S.MD_SYSTEMS]
LIG = S.MD_LIGAND_SYSTEMS
REF = "7ALV"


def _to_md(df):
    esc = lambda v: str(v).replace("|", "\\|")
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |",
             "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(esc(r[c]) for c in df.columns) + " |")
    return "\n".join(lines) + "\n"


def write_table(df, name):
    df.to_csv(os.path.join(TOUT, f"{name}.csv"), index=False)
    with open(os.path.join(TOUT, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(_to_md(df))
    print(f"  {name}: {len(df)} rows")


# ============================================================================
# FIGURE 10 - Principal component analysis
# ============================================================================
def figure10():
    proj = {s: M.pca_projection(s) for s in SYS}
    lim = max(np.percentile(np.abs(proj[s][["PC1", "PC2"]].values), 99)
              for s in SYS) * 1.05

    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(4, 4, hspace=0.72, wspace=0.42,
                          left=0.085, right=0.985, top=0.945, bottom=0.075)

    # -- (a-g) per-system PC1/PC2 conformational subspace ---------------------
    for i, s in enumerate(SYS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        d = proj[s]
        ax.scatter(d["PC1"], d["PC2"], s=1.2, c=np.arange(len(d)), cmap="viridis",
                   alpha=0.55, linewidths=0, rasterized=True)
        ax.set_title(S.MD_LABEL[s], pad=4, fontsize=8, color=S.MD_COLOR[s])
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.tick_params(labelsize=6)
        if i % 4 == 0:
            ax.set_ylabel("PC2 (Å)", fontsize=8)
        if i // 4 == 1 or i >= 4:
            ax.set_xlabel("PC1 (Å)", fontsize=8)
        area = (np.percentile(d["PC1"], 97.5) - np.percentile(d["PC1"], 2.5)) * \
               (np.percentile(d["PC2"], 97.5) - np.percentile(d["PC2"], 2.5))
        ax.text(0.03, 0.965, f"area\n{area/1000:.1f}×10³ Å²", transform=ax.transAxes,
                va="top", fontsize=5.6, fontweight="bold")
        S.panel_label(ax, "abcdefg"[i], dx=-0.22, dy=1.30, size=11)

    # colour bar for simulation time
    cax = fig.add_subplot(gs[1, 3]); cax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(0, len(proj[SYS[0]]) * M.NS_PER_FRAME))
    cb = fig.colorbar(sm, ax=cax, fraction=0.42, pad=0.02, aspect=9)
    cb.set_label("Simulation time (ns)", fontsize=7, fontweight="bold")
    cb.ax.tick_params(labelsize=6.4)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")

    n_modes = len(M.pca_fraction(SYS[0]))

    # -- (h) scree plot --------------------------------------------------------
    ax = fig.add_subplot(gs[2, 0:2])
    for s in SYS:
        fr = M.pca_fraction(s)
        ax.plot(fr["mode"], fr["frac"] * 100, marker="o", color=S.MD_COLOR[s],
                linestyle=S.MD_LS[s], linewidth=1.5, markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(range(1, n_modes + 1))
    ax.set_title(f"Scree plot (first {n_modes} modes)", pad=6)
    S.panel_label(ax, "h", dx=-0.20, dy=1.30)

    # -- (i) cumulative variance ----------------------------------------------
    ax = fig.add_subplot(gs[2, 2:4])
    for s in SYS:
        fr = M.pca_fraction(s)
        ax.plot(fr["mode"], fr["cumulative"] * 100, marker="o", color=S.MD_COLOR[s],
                linestyle=S.MD_LS[s], linewidth=1.5, markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(80, color=S.C_INK, linestyle=":", linewidth=1.1)
    ax.text(n_modes - 0.2, 81, "80%", ha="right", fontsize=6.6, fontweight="bold")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Cumulative variance (%)")
    ax.set_xticks(range(1, n_modes + 1)); ax.set_ylim(40, 102)
    ax.set_title("Cumulative variance", pad=6)
    S.panel_label(ax, "i", dx=-0.20, dy=1.30)

    # -- (j) PC1 dominance -----------------------------------------------------
    ax = fig.add_subplot(gs[3, 0:2])
    pc1 = [M.pca_fraction(s)["frac"].iloc[0] * 100 for s in SYS]
    y = np.arange(len(SYS))
    ax.barh(y, pc1, color=[S.MD_COLOR[s] for s in SYS], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66)
    for yi, v in enumerate(pc1):
        ax.text(v + 0.7, yi, f"{v:.1f}%", va="center", fontsize=6.4, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([S.MD_LABEL[s] for s in SYS], fontsize=6.4)
    ax.invert_yaxis(); ax.set_xlabel("Variance in PC1 (%)")
    ax.set_xlim(0, max(pc1) * 1.20)
    ax.set_title("Dominance of the first mode", pad=6)
    S.panel_label(ax, "j", dx=-0.135)

    # -- (k) conformational subspace area -------------------------------------
    ax = fig.add_subplot(gs[3, 2:4])
    areas = []
    for s in SYS:
        d = proj[s]
        a = (np.percentile(d["PC1"], 97.5) - np.percentile(d["PC1"], 2.5)) * \
            (np.percentile(d["PC2"], 97.5) - np.percentile(d["PC2"], 2.5))
        areas.append(a / 1000)
    ax.barh(y, areas, color=[S.MD_COLOR[s] for s in SYS], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66)
    for yi, v in enumerate(areas):
        ax.text(v + max(areas) * 0.02, yi, f"{v:.1f}", va="center",
                fontsize=6.4, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([S.MD_LABEL[s] for s in SYS], fontsize=6.4)
    ax.invert_yaxis(); ax.set_xlabel("PC1–PC2 area sampled (×10³ Å²)")
    ax.set_xlim(0, max(areas) * 1.20)
    ax.set_title("Extent of conformational sampling", pad=6)
    S.panel_label(ax, "k", dx=-0.135)

    S.save(fig, OUT, "Figure_10_md_pca")


# ============================================================================
# FIGURE 11 + TABLE 6 - Hydrogen bonding
# ============================================================================
def figure11():
    hb = {s: M.hbonds(s) for s in LIG}
    keep = sorted({r for s in LIG for r in
                   hb[s].loc[hb[s]["occupancy"] >= 0.01, "resid"]})
    label = {}
    for s in LIG:
        for _, r in hb[s].iterrows():
            label[int(r["resid"])] = r["residue"]

    mat = np.zeros((len(LIG), len(keep)))
    for i, s in enumerate(LIG):
        m = hb[s].set_index("resid")["occupancy"].to_dict()
        for j, rid in enumerate(keep):
            mat[i, j] = m.get(rid, 0.0) * 100

    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.44,
                          left=0.135, right=0.975, top=0.90, bottom=0.145)

    # -- (a) occupancy heat map ------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    cmap = LinearSegmentedColormap.from_list(
        "occ", ["#FFFFFF", "#D6ECE6", "#91D1C2", "#00A087", "#1F6E6B", "#22314F"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([label[r] for r in keep], rotation=45, ha="right", fontsize=6.4)
    ax.set_yticks(range(len(LIG)))
    ax.set_yticklabels([S.MD_LABEL[s] for s in LIG], fontsize=6.8)
    for i in range(len(LIG)):
        for j in range(len(keep)):
            if mat[i, j] >= 1:
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                        fontsize=5.8, fontweight="bold",
                        color="white" if mat[i, j] > 55 else S.C_INK)
    ax.set_xticks(np.arange(-.5, len(keep), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(LIG), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.026)
    cb.set_label("Occupancy (%)", fontsize=7, fontweight="bold")
    cb.ax.tick_params(labelsize=6.4)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_title("Protein–ligand hydrogen-bond occupancy", pad=6)
    S.panel_label(ax, "a", dx=-0.135, dy=1.16)

    # -- (b) total occupancy ---------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    tot = mat.sum(axis=1); y = np.arange(len(LIG))
    ax.barh(y, tot, color=[S.MD_COLOR[s] for s in LIG], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66)
    for yi, v in enumerate(tot):
        ax.text(v + max(tot) * 0.02, yi, f"{v:.0f}", va="center",
                fontsize=6.4, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([S.MD_LABEL[s] for s in LIG], fontsize=6.2)
    ax.invert_yaxis(); ax.set_xlabel("Summed occupancy (%)", fontsize=8)
    ax.set_xlim(0, max(tot) * 1.22)
    ax.set_title("Total H-bonding", pad=6, fontsize=9)
    S.panel_label(ax, "b", dx=-0.50)

    # -- (c) number of distinct partners ---------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    n = (mat >= 5).sum(axis=1)
    ax.barh(y, n, color=[S.MD_COLOR[s] for s in LIG], edgecolor=S.C_INK,
            linewidth=0.7, height=0.66)
    for yi, v in enumerate(n):
        ax.text(v + 0.06, yi, str(int(v)), va="center", fontsize=6.4, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.invert_yaxis(); ax.set_xlabel("Residues with ≥5% occupancy", fontsize=8)
    ax.set_xlim(0, max(n) * 1.25 if max(n) else 1)
    ax.set_title("Interaction breadth", pad=6, fontsize=9)
    S.panel_label(ax, "c", dx=-0.16)

    # -- (d) key subsite contacts ---------------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    key_res = M.binding_site_residues(LIG, min_occ=0.05, top=6)
    kx = np.arange(len(key_res)); w = 0.8 / len(LIG)
    for i, s in enumerate(LIG):
        m = hb[s].set_index("resid")["occupancy"].to_dict()
        vals = [m.get(r, 0.0) * 100 for r in key_res]
        ax.bar(kx + (i - (len(LIG) - 1) / 2) * w, vals, width=w,
               color=S.MD_COLOR[s], edgecolor=S.C_INK, linewidth=0.4)
    ax.set_xticks(kx)
    ax.set_xticklabels([label.get(r, str(r)) for r in key_res],
                       rotation=45, ha="right", fontsize=6.2)
    ax.set_ylabel("Occupancy (%)", fontsize=8)
    ax.tick_params(labelsize=6.4)
    ax.legend(handles=[Line2D([0], [0], color=S.MD_COLOR[s], linewidth=4,
                              label=S.MD_LABEL[s]) for s in LIG],
              ncol=2, fontsize=5.2, loc="upper right", handlelength=0.8,
              labelspacing=0.25, columnspacing=0.7)
    ax.set_title("Key subsite contacts", pad=6, fontsize=9)
    S.panel_label(ax, "d", dx=-0.34)

    S.save(fig, OUT, "Figure_11_md_hydrogen_bonds")

    # ---- Table 6 -------------------------------------------------------------
    rows = []
    for s in LIG:
        d = hb[s][hb[s]["occupancy"] >= 0.05].sort_values("occupancy", ascending=False)
        for _, r in d.iterrows():
            rows.append({
                "System": S.MD_LABEL[s],
                "Protein residue": r["residue"],
                "Occupancy (%)": f"{r['occupancy'] * 100:.1f}",
                "Mean H···A distance (Å)": f"{r['avg_dist']:.2f}",
                "Mean D–H···A angle (°)": f"{r['avg_ang']:.1f}",
                "Distinct H-bonds": int(r["n_bonds"]),
            })
    write_table(pd.DataFrame(rows), "Table_6_hydrogen_bond_occupancy")


# ============================================================================
# FIGURE 12 + TABLE 7 - MM-GBSA binding free energy
# ============================================================================
COMPONENTS = [("VDWAALS", "ΔE$_{vdW}$"), ("EEL", "ΔE$_{elec}$"),
              ("EGB", "ΔG$_{polar}$"), ("ESURF", "ΔG$_{nonpolar}$")]


def figure12():
    data = {s: M.mmgbsa(s) for s in LIG}

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.66, wspace=0.42,
                          left=0.095, right=0.985, top=0.91, bottom=0.135)

    # -- (a) total binding free energy ----------------------------------------
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(LIG))
    tot = [data[s]["DELTA TOTAL"][0] for s in LIG]
    err = [data[s]["DELTA TOTAL"][1] for s in LIG]
    ax.bar(x, tot, yerr=err, width=0.62, color=[S.MD_COLOR[s] for s in LIG],
           edgecolor=S.C_INK, linewidth=0.9,
           error_kw=dict(elinewidth=1.1, ecolor=S.C_INK, capsize=3, capthick=1.1))
    ref = data[REF]["DELTA TOTAL"][0]
    ax.axhline(ref, color=S.C_INK, linestyle="--", linewidth=1.2, alpha=0.7,
               label=f"{S.MD_LABEL[REF]} = {ref:.1f}")
    ax.legend(loc="lower right", fontsize=7.0, ncol=1)
    for xi, (v, e) in enumerate(zip(tot, err)):
        ax.text(xi, v - e - 1.6, f"{v:.1f}", ha="center", va="top",
                fontsize=7.4, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                          edgecolor="none", alpha=0.85))
    ax.set_xticks(x); ax.set_xticklabels([S.MD_LABEL[s] for s in LIG], fontsize=7.4)
    ax.set_ylabel("ΔG$_{bind}$ (kcal mol$^{-1}$)")
    ax.set_ylim(min(tot) * 1.28, 0)
    ax.set_title(f"MM-GBSA binding free energy (mean ± s.d., final {M.MMGBSA_WINDOW_NS} ns)", pad=6)
    S.panel_label(ax, "a", dx=-0.062)

    # -- (b) energy decomposition ---------------------------------------------
    ax = fig.add_subplot(gs[1, 0:2])
    w = 0.8 / len(COMPONENTS)
    comp_colors = [S.C_TRAIN, S.C_INACTIVE, S.C_ACCENT, S.C_VAL]
    for j, ((key, lab), c) in enumerate(zip(COMPONENTS, comp_colors)):
        vals = [data[s][key][0] for s in LIG]
        errs = [data[s][key][1] for s in LIG]
        ax.bar(x + (j - (len(COMPONENTS) - 1) / 2) * w, vals, width=w, yerr=errs,
               color=c, edgecolor=S.C_INK, linewidth=0.6, label=lab,
               error_kw=dict(elinewidth=0.7, ecolor=S.C_INK, capsize=1.4))
    ax.axhline(0, color=S.C_INK, linewidth=1.0)
    ax.set_xticks(x); ax.set_xticklabels([S.MD_LABEL[s] for s in LIG],
                                         rotation=28, ha="right", fontsize=6.6)
    ax.set_ylabel("Energy (kcal mol$^{-1}$)")
    ax.legend(ncol=4, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    ax.set_title("Contributing energy terms", pad=6)
    S.panel_label(ax, "b", dx=-0.115)

    # -- (c) gas-phase vs solvation trade-off ---------------------------------
    ax = fig.add_subplot(gs[1, 2])
    for s in LIG:
        ax.scatter(data[s]["DELTA G gas"][0], data[s]["DELTA G solv"][0],
                   s=70, color=S.MD_COLOR[s], marker=S.MD_MARKER[s],
                   edgecolor=S.C_INK, linewidth=0.8, zorder=5)
    ax.set_xlabel("ΔG$_{gas}$ (kcal mol$^{-1}$)", fontsize=8)
    ax.set_ylabel("ΔG$_{solv}$ (kcal mol$^{-1}$)", fontsize=8)
    ax.tick_params(labelsize=6.6); ax.margins(0.20)
    ax.set_title("Gas-phase vs solvation", pad=6, fontsize=9)
    S.panel_label(ax, "c", dx=-0.40)

    S.save(fig, OUT, "Figure_12_md_mmgbsa")

    # ---- Table 7 -------------------------------------------------------------
    rows = []
    for s in LIG:
        d = data[s]
        f = lambda k: f"{d[k][0]:.2f} ± {d[k][1]:.2f}"
        rows.append({
            "System": S.MD_LABEL[s],
            "ΔE_vdW": f("VDWAALS"), "ΔE_elec": f("EEL"),
            "ΔG_polar": f("EGB"), "ΔG_nonpolar": f("ESURF"),
            "ΔG_gas": f("DELTA G gas"), "ΔG_solv": f("DELTA G solv"),
            "ΔG_bind": f("DELTA TOTAL"),
        })
    write_table(pd.DataFrame(rows), "Table_7_mmgbsa_binding_energies")


if __name__ == "__main__":
    print("MD Figures 10-12 and Tables 6-7 (11 = H-bonds, 12 = MM-GBSA)")
    figure10(); figure11(); figure12()
