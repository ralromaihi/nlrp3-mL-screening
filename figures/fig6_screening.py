"""Figure 6 - Virtual screening of the natural-product library (HY-L021).

Panels: (a) screening cascade, (b) ensemble-score distribution with the top-200
cut-off, (c) score vs similarity to the training set coloured by applicability
domain with the prioritised hits starred, (d) applicability-domain composition of
the library, (e) chemical space (fingerprint PCA) coloured by predicted score,
(f) the eight prioritised in-domain diverse hits.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
import warnings
import mpl_style as S
import _common as C

S.apply_style()
NPG_CMAP = LinearSegmentedColormap.from_list("npg_seq", S.SEQ)


def _embed_2d(X):
    """2-D embedding of the screening fingerprints.

    UMAP with the screening pipeline's settings (neighbours=25, min_dist=0.1,
    Jaccard/Tanimoto distance, seed=1); falls back to PCA if UMAP is absent.
    Returns (coords, method_label).
    """
    try:
        import umap
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reducer = umap.UMAP(n_neighbors=25, min_dist=0.1, metric="jaccard",
                                random_state=1, n_components=2)
            return reducer.fit_transform(X.astype(bool)), "UMAP"
    except Exception as e:
        print(f"  [fig6] UMAP unavailable ({e}); using PCA")
        return PCA(n_components=2, random_state=0).fit_transform(X.astype(float)), "PC"


def figure6():
    lib = pd.read_csv(C.P("screen", "04_screen_with_ad.csv"))
    dock = pd.read_csv(C.P("manuscript_figures", "docking_final5.csv"))
    score_col = "score_mean"
    sim_col = "ad_max_tanimoto_trainval"

    N_DOCK = 48                              # top-N by consensus score taken to docking
    lib_sorted = lib.sort_values(score_col, ascending=False).reset_index(drop=True)
    dock_ids = set(lib_sorted["public_id"].head(N_DOCK))
    final_ids = list(dock["public_id"])      # 5 selected by docking score + interactions
    dock_thr = lib_sorted[score_col].iloc[N_DOCK - 1]
    n_in = int(lib["in_domain"].sum())

    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 2, hspace=0.52, wspace=0.30,
                          left=0.09, right=0.985, top=0.955, bottom=0.06)

    # -- (a) screening -> docking -> selection cascade ------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    stages = [("Natural-product library\n(salt-stripped, valid)", len(lib)),
              ("Consensus top-ranked\n(3-seed ensemble) → docking", N_DOCK),
              ("Selected by docking score\n& interactions", len(final_ids)),
              ("Advanced to MD & MM-GBSA\n(+ apo & 7ALV reference)", len(final_ids))]
    cols = [S.C_MUTED, S.C_INACTIVE, S.C_VAL, S.C_ACTIVE]
    yv = np.linspace(0.90, 0.08, len(stages))
    for i, ((lab, n), c) in enumerate(zip(stages, cols)):
        w = 0.32 + 0.60 * (np.log10(max(n, 2)) / np.log10(len(lib)))
        ax.add_patch(FancyBboxPatch((0.5 - w / 2, yv[i] - 0.062), w, 0.124,
                                    boxstyle="round,pad=0.008,rounding_size=0.02",
                                    facecolor=c, edgecolor=S.C_INK, linewidth=0.9,
                                    transform=ax.transAxes))
        ax.text(0.5, yv[i], f"{lab}\nn = {n:,}", ha="center", va="center",
                fontsize=6.5, fontweight="bold",
                color="white" if i in (0, 3) else S.C_INK, transform=ax.transAxes)
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((0.5, yv[i] - 0.064), (0.5, yv[i + 1] + 0.064),
                                         arrowstyle="-|>", mutation_scale=9,
                                         color=S.C_INK, linewidth=1.0, transform=ax.transAxes))
    ax.set_title("Screening & prioritisation cascade", pad=6)
    S.panel_label(ax, "a", dx=-0.06, dy=1.04)

    # -- (b) score distribution with docking cut-off --------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(lib[score_col], bins=45, color=S.C_TRAIN, edgecolor="white", linewidth=0.4)
    ax.axvline(dock_thr, color=S.C_ACTIVE, linestyle="--", linewidth=1.5)
    ax.text(dock_thr - 0.02, ax.get_ylim()[1] * 0.92, f"top {N_DOCK}\n(docked)",
            color=S.C_ACTIVE, fontsize=7.0, fontweight="bold", ha="right", va="top")
    ax.set_xlabel("Ensemble activity score"); ax.set_ylabel("Compounds")
    ax.set_yscale("log")
    ax.set_title("Library-wide predictions", pad=6)
    S.panel_label(ax, "b", dx=-0.185)

    # -- (c) score vs similarity, coloured by AD ------------------------------
    ax = fig.add_subplot(gs[1, 0])
    for b, key in [(0, "out_of_domain"), (1, "in_domain")]:
        d = lib[lib["in_domain"] == b]
        ax.scatter(d[sim_col], d[score_col], s=5, color=S.AD_COLORS[key], alpha=0.40,
                   linewidths=0, rasterized=True,
                   label=f"{key.replace('_', ' ').title()} ({len(d):,})")
    dk = lib[lib["public_id"].isin(dock_ids)]
    ax.scatter(dk[sim_col], dk[score_col], s=17, marker="o", facecolor="none",
               edgecolor=S.C_INK, linewidth=0.8, zorder=5, label=f"Docked (top {N_DOCK})")
    fn = lib[lib["public_id"].isin(final_ids)]
    ax.scatter(fn[sim_col], fn[score_col], s=70, marker="*", color=S.C_ACTIVE,
               edgecolor=S.C_INK, linewidth=0.8, zorder=6, label=f"Final selection ({len(final_ids)})")
    ax.axvline(C.AD_THRESHOLD, color=S.C_INK, linestyle="--", linewidth=1.1, alpha=0.6)
    ax.set_xlabel("Max Tanimoto similarity to train+val")
    ax.set_ylabel("Ensemble activity score")
    ax.legend(loc="upper right", fontsize=6.0, markerscale=1.2, labelspacing=0.35,
              frameon=True, framealpha=0.92, facecolor="white", edgecolor="#C9C9C9")
    ax.set_title("Applicability domain of the library", pad=6)
    S.panel_label(ax, "c", dx=-0.185)

    # -- (d) AD composition ----------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    vals = [n_in, len(lib) - n_in]
    b = ax.bar([0, 1], vals, color=[S.AD_COLORS["in_domain"], S.AD_COLORS["out_of_domain"]],
               edgecolor=S.C_INK, linewidth=0.9, width=0.6)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + max(vals) * 0.02,
                f"{v:,}\n({v / len(lib) * 100:.0f}%)", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"In domain\n(≥{C.AD_THRESHOLD})", f"Out of domain\n(<{C.AD_THRESHOLD})"],
                       fontsize=7.4)
    ax.set_ylabel("Compounds"); ax.set_ylim(0, max(vals) * 1.20)
    ax.set_title("Domain coverage of the library", pad=6)
    S.panel_label(ax, "d", dx=-0.185)

    # -- (e) fingerprint UMAP embedding coloured by score ----------------------
    ax = fig.add_subplot(gs[2, 0])
    npz = np.load(C.P("screen", "02_fp_screen.npz"), allow_pickle=True)
    X, ids = npz["X"].astype(np.uint8), np.array([str(i) for i in npz["ids"]])
    emb, method = _embed_2d(X)
    edf = pd.DataFrame({"id": ids, "pc1": emb[:, 0], "pc2": emb[:, 1]})
    edf = edf.merge(lib[["public_id", score_col]], left_on="id", right_on="public_id", how="left")
    sc = ax.scatter(edf["pc1"], edf["pc2"], c=edf[score_col], s=4.5, cmap=NPG_CMAP,
                    alpha=0.85, linewidths=0, rasterized=True)
    fp = edf[edf["id"].isin(final_ids)]
    ax.scatter(fp["pc1"], fp["pc2"], s=95, marker="*", color=S.C_ACTIVE,
               edgecolor=S.C_INK, linewidth=0.9, zorder=6)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.048)
    cb.set_label("Activity score", fontsize=7.6, fontweight="bold")
    cb.ax.tick_params(labelsize=6.8)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_xlabel(f"{method} 1"); ax.set_ylabel(f"{method} 2")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("Chemical space (star = final 5)", pad=6)
    S.panel_label(ax, "e", dx=-0.115)

    # -- (f) final five ranked by docking score -------------------------------
    ax = fig.add_subplot(gs[2, 1])
    d = dock.copy()
    d["docking_score"] = d["docking_score"].astype(float)
    d["score_mean"] = d["score_mean"].astype(float)
    d = d.sort_values("docking_score").reset_index(drop=True)   # most negative first
    y = np.arange(len(d))
    ax.barh(y, d["docking_score"], color=S.C_ACTIVE, edgecolor=S.C_INK,
            linewidth=0.8, height=0.66)
    ax.invert_yaxis()                                           # best (top-ranked) on top
    xmin = d["docking_score"].min() * 1.18
    ax.set_xlim(xmin, 0)
    ax.set_yticks(y)
    ax.set_yticklabels([pid for pid in d["public_id"]], fontsize=6.6)
    ax.set_xlabel("AutoDock Vina score (kcal mol$^{-1}$)")
    for yi, r in d.iterrows():
        nm = str(r["name"]).split(" (")[0]                     # drop salt parenthetical
        # common name + consensus score just inside the bar (right end, near 0)
        ax.text(-0.12, yi, f"{nm}  (score {r['score_mean']:.2f})", va="center",
                ha="right", fontsize=6.0, fontweight="bold", color="white")
        # docking value at the bar tip
        ax.text(r["docking_score"] + xmin * 0.015, yi, f"{r['docking_score']:.1f}",
                va="center", ha="right", fontsize=6.8, fontweight="bold", color=S.C_INK)
    ax.set_title("Final five ranked by docking", pad=6)
    S.panel_label(ax, "f", dx=-0.24)

    S.save(fig, C.OUT, "Figure_6_virtual_screening")


if __name__ == "__main__":
    print("Figure 6")
    figure6()
