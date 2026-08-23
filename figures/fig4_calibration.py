"""Figure 4 - Probability calibration and operating-threshold policy (XGBoost).

Panels: (a) reliability diagram across seeds with Brier scores, (b) pooled
confusion matrix at the MCC-optimal operating threshold, (c) test metrics at
that threshold (mean +/- s.d. across seeds), (d) replicate-to-replicate spread
of the four headline metrics.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mpl_style as S
import _common as C

S.apply_style()
BEST = S.BEST_MODEL


def figure4():
    thr = pd.read_csv(C.P("reports", "08_thresholds_per_seed.csv"))
    thr = thr[thr["model"] == BEST].set_index("seed")
    csum = pd.read_csv(C.P("reports", "08_calibration_summary_mean_sd.csv"))
    csum = csum[(csum["model"] == BEST) & (csum["criterion"] == "mcc")].iloc[0]
    across = pd.read_csv(C.P("reports", "03_metrics_across_seeds.csv"))
    across = across[across["model"] == BEST]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(hspace=0.52, wspace=0.34, left=0.09, right=0.985,
                        top=0.93, bottom=0.10)

    # -- (a) reliability diagram -----------------------------------------------
    # Equal-count (quintile) bins per seed: the held-out set is small (n=61), so
    # fixed-width 0.1 bins hold only 1-2 compounds and swing between 0 and 1.
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], color=S.C_INK, linestyle="--", linewidth=1.0, alpha=0.7)
    for s in C.SEEDS:
        yt, yp = C.load_predictions(BEST, s, "test")
        q = pd.qcut(yp, 5, labels=False, duplicates="drop")
        d = pd.DataFrame({"yt": yt, "yp": yp, "q": q})
        g = d.groupby("q").agg(mean_pred=("yp", "mean"), frac_pos=("yt", "mean"))
        ax.plot(g["mean_pred"], g["frac_pos"], "-o", color=S.SEED_COLOR[s],
                markersize=5.0, linewidth=1.6, markeredgecolor="white",
                markeredgewidth=0.7, alpha=0.9,
                label=f"Seed {s} (Brier {thr.loc[s, 'brier_test']:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed active fraction")
    ax.text(0.03, 0.97, f"Brier = {csum['brier_test_mean']:.3f} ± {csum['brier_test_sd']:.3f}",
            transform=ax.transAxes, va="top", fontsize=7.2, fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.8)
    ax.set_title("Reliability (test)", pad=6)
    S.panel_label(ax, "a", dx=-0.18)

    # -- (b) pooled confusion matrix at operating threshold --------------------
    ax = axes[0, 1]
    cm = np.zeros((2, 2), dtype=int)
    for s in C.SEEDS:
        yt, yp = C.load_predictions(BEST, s, "test")
        pred = (yp >= thr.loc[s, "threshold"]).astype(int)
        for t, p in zip(yt, pred):
            cm[t, p] += 1
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else S.C_INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred.\ninactive", "Pred.\nactive"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True\ninactive", "True\nactive"], fontsize=8)
    ax.set_title(f"Pooled confusion (thr = {thr['threshold'].mean():.2f})", pad=6)
    ax.grid(False)
    S.panel_label(ax, "b", dx=-0.24)

    # -- (c) metrics at the operating threshold --------------------------------
    ax = axes[1, 0]
    mets = ["test_MCC", "test_BalAcc", "test_F1", "test_Precision", "test_Recall"]
    labs = ["MCC", "Bal.\nacc.", "F1", "Prec.", "Recall"]
    means = [thr[m].mean() for m in mets]
    sds = [thr[m].std(ddof=0) for m in mets]
    x = np.arange(len(mets))
    ax.bar(x, means, yerr=sds, width=0.62, color=S.C_BEST, edgecolor=S.C_INK,
           linewidth=0.9, error_kw=dict(elinewidth=1.0, capsize=3, ecolor=S.C_INK))
    for xi, (m, e) in enumerate(zip(means, sds)):
        ax.text(xi, m + e + 0.02, f"{m:.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.8)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.08)
    ax.set_title("Performance at operating threshold", pad=6)
    S.panel_label(ax, "c", dx=-0.18)

    # -- (d) metric spread across seeds ----------------------------------------
    ax = axes[1, 1]
    cols_src = {"AUROC": "AUC_test", "AP": "AP_test", "MCC": "MCC_test",
                "Bal. acc.": "BalAcc_test"}
    data = [across[c].values for c in cols_src.values()]
    x = np.arange(len(cols_src))
    box_cols = [S.C_BEST, S.C_ACCENT, S.C_VAL, S.C_TRAIN]
    bp = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", linewidth=1.6),
                    boxprops=dict(linewidth=0.9), whiskerprops=dict(linewidth=0.9),
                    capprops=dict(linewidth=0.9))
    for p, c in zip(bp["boxes"], box_cols):
        p.set_facecolor(c); p.set_alpha(0.8); p.set_edgecolor(S.C_INK)
    rng = np.random.RandomState(0)
    for xi, v in zip(x, data):
        ax.scatter(np.full(len(v), xi) + rng.uniform(-0.12, 0.12, len(v)), v,
                   s=16, color=S.C_INK, zorder=5, linewidths=0)
    ax.set_xticks(x); ax.set_xticklabels(list(cols_src.keys()), fontsize=7.6)
    ax.set_ylabel("Test metric value"); ax.set_ylim(0, 1.0)
    ax.set_title("Replicate-to-replicate spread", pad=6)
    S.panel_label(ax, "d", dx=-0.18)

    S.save(fig, C.OUT, "Figure_4_calibration_threshold")


if __name__ == "__main__":
    print("Figure 4")
    figure4()
