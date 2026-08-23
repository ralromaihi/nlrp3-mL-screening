"""Figure 13 - SHAP interpretability of the best classifier (XGBoost).

What the model actually learned, read directly from the per-seed SHAP matrices
in `interpretability/shap/XGB/seed{1,2,3}/shap_values.npz`.

Panels: (a) SHAP value distribution of the most influential Morgan bits, one
point per compound, coloured by whether the bit is present; (b) mean absolute
SHAP across the three scaffold splits; (c) the direction each bit pushes the
prediction when it is present; (d) agreement of the feature ranking between
splits; (e) the chemical substructures the leading bits encode.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import mpl_style as S
import _common as C
import _mol_draw as MD

S.apply_style()
BEST = S.BEST_MODEL
RNG = np.random.default_rng(0)

N_BEESWARM = 10        # bits shown in the beeswarm (a)
N_BAR = 14             # bits shown in the importance bar (b)
N_DIRECTION = 12       # bits shown in the direction panel (c)
N_STRUCT = 6           # substructures depicted (e)


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def _shap_dir(seed):
    return C.P("interpretability", "shap", BEST, f"seed{seed}")


def load_shap(seed):
    """(shap_values, X) for one seed; rows are compounds, columns Morgan bits."""
    d = np.load(os.path.join(_shap_dir(seed), "shap_values.npz"), allow_pickle=True)
    return d["shap_values"].astype(float), d["X_explain"].astype(float)


def pooled_shap():
    """Stack the three seed models' SHAP matrices (same 2048-bit feature space)."""
    sv, xs = [], []
    for s in C.SEEDS:
        v, x = load_shap(s)
        sv.append(v)
        xs.append(x)
    return np.vstack(sv), np.vstack(xs)


def seed_importance():
    """Per-seed mean|SHAP| table indexed by feature name."""
    out = {}
    for s in C.SEEDS:
        df = pd.read_csv(os.path.join(_shap_dir(s), "shap_importance.csv"))
        out[s] = df.set_index("feature")
    return out


def bit_index(feature):
    """'F1391' -> 1391."""
    return int(str(feature).lstrip("F"))


def substructure_table():
    """Example molecule + Morgan environment for each top bit."""
    p = C.P("interpretability", "substructures", "top30_bits_table.csv")
    df = pd.read_csv(p)
    df = df[df["found"] == 1]
    return df.set_index("bit")


# --------------------------------------------------------------------------
def figure13():
    summ = pd.read_csv(C.P("reports", "06_shap_best_model_summary.csv"))
    summ = summ.sort_values("mean_abs_shap_mean", ascending=False)
    sv, X = pooled_shap()
    per_seed = seed_importance()
    subs = substructure_table()

    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 0.95, 0.58],
                          hspace=0.42, wspace=1.05,
                          left=0.105, right=0.985, top=0.955, bottom=0.065)

    # -- (a) SHAP beeswarm of the leading bits --------------------------------
    ax = fig.add_subplot(gs[0, 0:3])
    feats = list(summ["feature"].head(N_BEESWARM))[::-1]
    for i, f in enumerate(feats):
        j = bit_index(f)
        v = sv[:, j]
        present = X[:, j] > 0.5
        # thin the absent class: it is a dense spike at ~0 and hides the signal
        keep = present | (RNG.random(len(present)) < 0.28)
        for mask, col, z in ((keep & ~present, S.C_INACTIVE, 2),
                             (present, S.C_ACTIVE, 4)):
            if not mask.any():
                continue
            y = i + RNG.uniform(-0.24, 0.24, mask.sum())
            ax.scatter(v[mask], y, s=5.0, color=col, alpha=0.55,
                       linewidths=0, zorder=z, rasterized=True)
    ax.axvline(0, color=S.C_INK, linewidth=1.0, alpha=0.8, zorder=1)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=7.4)
    ax.set_ylim(-0.7, len(feats) - 0.3)
    ax.set_xlabel("SHAP value (impact on log-odds of activity)")
    ax.set_ylabel("Morgan bit")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=4.6,
                              color=S.C_ACTIVE, label="Bit present"),
                       Line2D([], [], marker="o", linestyle="", markersize=4.6,
                              color=S.C_INACTIVE, label="Bit absent")],
              loc="lower right", fontsize=7.0)
    ax.set_title("Per-compound feature attribution", pad=6)
    S.panel_label(ax, "a", dx=-0.22)

    # -- (b) mean |SHAP| across the three scaffold splits ---------------------
    ax = fig.add_subplot(gs[0, 3:6])
    top = summ.head(N_BAR)[::-1]
    y = np.arange(len(top))
    ax.barh(y, top["mean_abs_shap_mean"], xerr=top["mean_abs_shap_sd"],
            color=S.C_BEST, edgecolor=S.C_INK, linewidth=0.8, height=0.74,
            error_kw=dict(elinewidth=0.9, capsize=2, ecolor=S.C_INK), zorder=3)
    for yi, (_, r) in zip(y, top.iterrows()):
        ax.text(0.004, yi, f"{int(r['count'])}/3", va="center", ha="left",
                fontsize=6.2, fontweight="bold", color="white", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"], fontsize=7.0)
    ax.set_xlabel("Mean |SHAP| (mean ± s.d. over seeds)")
    ax.set_ylabel("Morgan bit")
    ax.set_xlim(0, (top["mean_abs_shap_mean"] + top["mean_abs_shap_sd"]).max() * 1.14)
    ax.set_title("Global importance and seed recurrence", pad=6)
    S.panel_label(ax, "b", dx=-0.24)

    # -- (c) direction of effect when the bit is present ----------------------
    ax = fig.add_subplot(gs[1, 0:3])
    rows = []
    for f in summ["feature"].head(N_DIRECTION):
        j = bit_index(f)
        present = X[:, j] > 0.5
        if present.sum() < 5:
            continue
        rows.append((f, sv[present, j].mean(), sv[present, j].std(),
                     int(present.sum()), 100 * present.mean()))
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    means = np.array([r[1] for r in rows])
    sds = np.array([r[2] for r in rows])
    freq = np.array([r[4] for r in rows])
    y = np.arange(len(rows))
    cols = [S.C_ACTIVE if m > 0 else S.C_INACTIVE for m in means]
    ax.barh(y, means, xerr=sds, color=cols, edgecolor=S.C_INK, linewidth=0.8,
            height=0.72, error_kw=dict(elinewidth=0.9, capsize=2, ecolor=S.C_INK))
    ax.axvline(0, color=S.C_INK, linewidth=1.0)
    lim = (np.abs(means) + sds).max() * 1.34
    for yi, m, sd, fq in zip(y, means, sds, freq):
        ax.text(m + np.sign(m) * (sd + 0.035 * lim), yi, f"{fq:.0f}%", va="center",
                ha="left" if m > 0 else "right", fontsize=6.3, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xlabel("Mean SHAP when the bit is present")
    ax.set_ylabel("Morgan bit")
    ax.set_xlim(-lim, lim)
    # annotate in the two quadrants the bars leave empty
    ax.text(0.985, 0.045, "favours active", transform=ax.transAxes, ha="right",
            fontsize=7.0, fontweight="bold", color=S.C_ACTIVE)
    ax.text(0.015, 0.955, "favours inactive", transform=ax.transAxes, ha="left",
            va="top", fontsize=7.0, fontweight="bold", color=S.C_INACTIVE)
    ax.set_title("Direction of effect (label = % of compounds carrying the bit)", pad=6)
    S.panel_label(ax, "c", dx=-0.22)

    # -- (d) seed-to-seed agreement of the ranking ----------------------------
    ax = fig.add_subplot(gs[1, 3:6])
    ranks = {}
    for s in C.SEEDS:
        imp = per_seed[s]["mean_abs_shap"]
        ranks[s] = imp.rank(ascending=False)
    common = list(summ["feature"].head(25))
    for s, marker in zip(C.SEEDS, ("o", "s", "^")):
        r = [ranks[s].get(f, np.nan) for f in common]
        ax.plot(np.arange(1, len(common) + 1), r, marker=marker, linestyle="-",
                linewidth=1.1, markersize=4.2, color=S.SEED_COLOR[s],
                markeredgecolor="white", markeredgewidth=0.6,
                label=f"Seed {s}", alpha=0.9)
    ax.plot([1, len(common)], [1, len(common)], color=S.C_INK, linestyle="--",
            linewidth=1.0, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Rank in the cross-seed consensus")
    ax.set_ylabel("Rank within one seed")
    ax.legend(loc="upper left", fontsize=7.0, ncol=3)
    rho = np.mean([
        pd.Series([ranks[s].get(f, np.nan) for f in common]).corr(
            pd.Series(np.arange(1, len(common) + 1)), method="spearman")
        for s in C.SEEDS])
    ax.text(0.97, 0.06, f"mean Spearman ρ = {rho:.2f}", transform=ax.transAxes,
            ha="right", fontsize=7.2, fontweight="bold", color=S.C_INK)
    ax.set_title("Stability of the ranking across scaffold splits", pad=6)
    S.panel_label(ax, "d", dx=-0.22)

    # -- (e) substructures encoded by the leading bits ------------------------
    sub_gs = gs[2, :].subgridspec(1, N_STRUCT, wspace=0.14)
    shown = 0
    for f in summ["feature"]:
        if shown >= N_STRUCT:
            break
        b = bit_index(f)
        if b not in subs.index:
            continue
        r = subs.loc[b]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        img = MD.bit_image(r["example_smiles"], int(r["center_atom"]),
                           int(r["env_radius"]), color=S.C_ACTIVE)
        axm = fig.add_subplot(sub_gs[0, shown])
        val = float(summ.loc[summ["feature"] == f, "mean_abs_shap_mean"].iloc[0])
        MD.show_mol(axm, img, title=f,
                    subtitle=f"r={int(r['env_radius'])} | |SHAP| {val:.2f}",
                    title_size=7.6, sub_size=6.4)
        if shown == 0:
            S.panel_label(axm, "e", dx=-0.16, dy=1.20)
        shown += 1

    fig.text(0.5, 0.012, "Highlighted atoms mark the circular environment that sets each bit "
             "in a representative library molecule.", ha="center", fontsize=7.0,
             fontweight="bold", color=S.C_MUTED)

    S.save(fig, C.OUT, "Figure_13_shap_interpretability")


if __name__ == "__main__":
    print("Figure 13")
    figure13()
