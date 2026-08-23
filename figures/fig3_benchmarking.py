"""Figure 3 - Model benchmarking across scaffold splits (binary classification).

Panels: (a) held-out AUROC ranking of the five models (train-OOF vs test,
mean +/- s.d. over three seeds), (b) ROC curves of the best model (XGBoost)
across seeds, (c) precision-recall curves of XGBoost across seeds,
(d) per-seed test AUROC showing replicate-to-replicate consistency.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
import mpl_style as S
import _common as C

S.apply_style()


def figure3():
    mean_sd = pd.read_csv(C.P("reports", "03_metrics_mean_sd.csv")).set_index("model")
    across = pd.read_csv(C.P("reports", "03_metrics_across_seeds.csv"))

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32,
                          left=0.10, right=0.985, top=0.93, bottom=0.11)

    # -- (a) AUROC ranking, train-OOF vs test ----------------------------------
    ax = fig.add_subplot(gs[0, :])
    order = list(mean_sd.sort_values("AUC_test_mean", ascending=False).index)
    x = np.arange(len(order))
    tr = [mean_sd.loc[m, "AUC_train_oof_mean"] for m in order]
    tr_e = [mean_sd.loc[m, "AUC_train_oof_std"] for m in order]
    te = [mean_sd.loc[m, "AUC_test_mean"] for m in order]
    te_e = [mean_sd.loc[m, "AUC_test_std"] for m in order]
    ax.bar(x - 0.19, tr, 0.36, yerr=tr_e, color=S.C_BASE, edgecolor=S.C_INK, linewidth=0.9,
           label="Train (OOF)", error_kw=dict(elinewidth=1.0, capsize=2.5, ecolor=S.C_INK))
    bars = ax.bar(x + 0.19, te, 0.36, yerr=te_e,
                  color=[S.C_BEST if m == S.BEST_MODEL else S.C_TRAIN for m in order],
                  edgecolor=S.C_INK, linewidth=0.9, label="Test",
                  error_kw=dict(elinewidth=1.0, capsize=2.5, ecolor=S.C_INK))
    for xi, (v, e) in enumerate(zip(te, te_e)):
        ax.text(xi + 0.19, v + e + 0.012, f"{v:.3f}", ha="center", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([S.MODEL_LABEL[m] for m in order], fontsize=8)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color=S.C_INK, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.legend(handles=[Patch(facecolor=S.C_BASE, edgecolor=S.C_INK, label="Train (OOF)"),
                       Patch(facecolor=S.C_TRAIN, edgecolor=S.C_INK, label="Test (baselines)"),
                       Patch(facecolor=S.C_BEST, edgecolor=S.C_INK, label="Test (best: XGBoost)")],
              loc="lower left", ncol=3, fontsize=7.4)
    ax.set_title("Discrimination across three scaffold splits (mean ± s.d.)", pad=6)
    S.panel_label(ax, "a", dx=-0.075)

    # -- (b) ROC curves, XGBoost across seeds ----------------------------------
    ax = fig.add_subplot(gs[1, 0])
    mean_fpr = np.linspace(0, 1, 200); tprs = []
    for s in C.SEEDS:
        yt, yp = C.load_predictions(S.BEST_MODEL, s, "test")
        fpr, tpr, _ = roc_curve(yt, yp)
        tprs.append(np.interp(mean_fpr, fpr, tpr)); tprs[-1][0] = 0.0
        ax.plot(fpr, tpr, color=S.SEED_COLOR[s], linewidth=1.2, alpha=0.7,
                label=f"Seed {s} (AUC {auc(fpr, tpr):.3f})")
    mtpr = np.mean(tprs, axis=0)
    ax.plot(mean_fpr, mtpr, color=S.C_BEST, linewidth=2.4,
            label=f"Mean (AUC {auc(mean_fpr, mtpr):.3f})")
    ax.plot([0, 1], [0, 1], color=S.C_INK, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=6.8)
    ax.set_title("XGBoost ROC (test)", pad=6)
    S.panel_label(ax, "b", dx=-0.20)

    # -- (c) precision-recall curves, XGBoost across seeds ---------------------
    ax = fig.add_subplot(gs[1, 1])
    prev = []
    for s in C.SEEDS:
        yt, yp = C.load_predictions(S.BEST_MODEL, s, "test")
        prec, rec, _ = precision_recall_curve(yt, yp)
        prev.append(yt.mean())
        ax.plot(rec, prec, color=S.SEED_COLOR[s], linewidth=1.2, alpha=0.7,
                label=f"Seed {s} (AP {average_precision_score(yt, yp):.3f})")
    base = np.mean(prev)
    ax.axhline(base, color=S.C_INK, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(0.02, base + 0.015, f"prevalence = {base:.2f}", fontsize=6.8,
            fontweight="bold", color=S.C_INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=6.8)
    ax.set_title("XGBoost precision-recall (test)", pad=6)
    S.panel_label(ax, "c", dx=-0.20)

    S.save(fig, C.OUT, "Figure_3_model_benchmarking")


if __name__ == "__main__":
    print("Figure 3")
    figure3()
