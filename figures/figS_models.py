"""Supplementary Figures S1-S9 - every classifier, every scaffold split.

The main text reports the best model (XGBoost) and cross-model summaries. These
figures give the full per-model, per-seed evidence behind those summaries:
discrimination curves, confusion at the fixed threshold, calibration,
applicability-domain behaviour, error slicing by similarity, scaffold frequency
and physicochemical property, and the hyperparameter search.

Layout convention: one column per model in the fixed order XGB, RF, LR, GB, ANN
(best first), one colour per seed, so a reader can scan across a row to compare
models and down a column to judge replicate stability.

Outputs go to `Manuscript/Figures/SI/` as SVG + PNG + PDF.

Run:  python figS_models.py
"""
import ast
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, brier_score_loss)

import mpl_style as S
import _common as C

S.apply_style()

MODELS = S.MODELS                      # XGB, RF, LR, GB, ANN (best first)
SPLITS = [("train_oof", "Train (out-of-fold)"), ("test", "Test")]
N_CAL_BINS = 8


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _title(ax, model, extra=""):
    lab = S.MODEL_LABEL[model]
    ax.set_title(f"{lab}{extra}", pad=5,
                 color=S.C_BEST if model == S.BEST_MODEL else S.C_INK)


def _grid(nrow, ncol, figsize, **kw):
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    fig.subplots_adjust(**kw)
    return fig, axes


def _seed_legend(fig, y=0.058, extra=()):
    handles = [Line2D([], [], color=S.SEED_COLOR[s], linewidth=2.0,
                      label=f"Seed {s}") for s in C.SEEDS]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=8.2, bbox_to_anchor=(0.5, y), frameon=False)


def _bold(fig):
    for ax in fig.get_axes():
        S.bold_all(ax)


def reliability(y, p, n_bins=N_CAL_BINS):
    """Equal-count reliability curve: (mean predicted, observed fraction, n)."""
    order = np.argsort(p)
    p, y = np.asarray(p)[order], np.asarray(y)[order]
    chunks = np.array_split(np.arange(len(p)), n_bins)
    mp, fp, ns = [], [], []
    for idx in chunks:
        if len(idx) == 0:
            continue
        mp.append(p[idx].mean())
        fp.append(y[idx].mean())
        ns.append(len(idx))
    return np.array(mp), np.array(fp), np.array(ns)


def slice_center(text):
    """'sim[0.20,0.35)' or 'LogP=[2.1,2.7)' -> 0.275 (bin midpoint)."""
    import re
    m = re.findall(r"-?\d+\.?\d*(?:e[-+]?\d+)?", str(text).split("[")[-1])
    if len(m) < 2:
        return np.nan
    return (float(m[0]) + float(m[1])) / 2


# ==========================================================================
# S1 / S2 - discrimination curves for every model
# ==========================================================================
def _curve_grid(kind, name, caption):
    fig, axes = _grid(2, 5, (11.6, 5.2), hspace=0.42, wspace=0.30,
                      left=0.062, right=0.99, top=0.92, bottom=0.145)
    for r, (split, split_label) in enumerate(SPLITS):
        for c, model in enumerate(MODELS):
            ax = axes[r][c]
            scores = []
            for s in C.SEEDS:
                yt, yp = C.load_predictions(model, s, split)
                if kind == "roc":
                    x, y, _ = roc_curve(yt, yp)
                    scores.append(auc(x, y))
                else:
                    y, x, _ = precision_recall_curve(yt, yp)
                    scores.append(average_precision_score(yt, yp))
                ax.plot(x, y, color=S.SEED_COLOR[s], linewidth=1.35, alpha=0.9)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color=S.C_INK, linestyle="--",
                        linewidth=0.9, alpha=0.6)
                stat, lo = "AUROC", "lower right"
            else:
                yt, _ = C.load_predictions(model, C.SEEDS[0], split)
                ax.axhline(yt.mean(), color=S.C_INK, linestyle="--",
                           linewidth=0.9, alpha=0.6)
                stat, lo = "AP", "lower left"
            ax.text(0.97 if kind == "roc" else 0.03, 0.06,
                    f"{stat} {np.mean(scores):.3f} ± {np.std(scores):.3f}",
                    transform=ax.transAxes, ha="right" if kind == "roc" else "left",
                    fontsize=7.4, fontweight="bold",
                    color=S.C_BEST if model == S.BEST_MODEL else S.C_INK)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            if r == 0:
                _title(ax, model)
            if r == 1:
                ax.set_xlabel("False positive rate" if kind == "roc" else "Recall")
            if c == 0:
                ax.set_ylabel(("True positive rate" if kind == "roc" else "Precision")
                              + f"\n{split_label}")
    _seed_legend(fig)
    fig.text(0.5, 0.012, caption, ha="center", fontsize=8.0, fontweight="bold",
             color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, name)


def figureS1():
    _curve_grid("roc", "Figure_S1_roc_all_models",
                "Receiver-operating characteristic of all five classifiers on each "
                "scaffold split; the diagonal is chance.")


def figureS2():
    _curve_grid("pr", "Figure_S2_pr_all_models",
                "Precision–recall curves of all five classifiers on each scaffold "
                "split; the dashed line is the positive-class prevalence.")


# ==========================================================================
# S3 - confusion matrices at the fixed 0.5 threshold
# ==========================================================================
def figureS3():
    mx = pd.read_csv(C.P("reports", "03_metrics_across_seeds.csv"))
    fig, axes = _grid(3, 5, (10.0, 6.9), hspace=0.42, wspace=0.30,
                      left=0.085, right=0.985, top=0.92, bottom=0.135)
    for r, seed in enumerate(C.SEEDS):
        for c, model in enumerate(MODELS):
            ax = axes[r][c]
            row = mx[(mx["seed"] == seed) & (mx["model"] == model)].iloc[0]
            cm = C.parse_confusion(row["ConfusionMatrix_test"])
            frac = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(frac, cmap="Reds", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n{100 * frac[i, j]:.0f}%",
                            ha="center", va="center", fontsize=8.2,
                            fontweight="bold",
                            color="white" if frac[i, j] > 0.55 else S.C_INK)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred.\ninactive", "Pred.\nactive"],
                                                     fontsize=7.0)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["True\ninactive", "True\nactive"],
                                                     fontsize=7.0)
            ax.grid(False)
            ax.text(0.5, -0.30, f"MCC {row['MCC_test']:.2f} | bal. acc. "
                    f"{row['BalAcc_test']:.2f}", transform=ax.transAxes,
                    ha="center", fontsize=7.2, fontweight="bold", color=S.C_MUTED)
            if r == 0:
                _title(ax, model)
            if c == 0:
                ax.text(-0.62, 0.5, f"Seed {seed}", transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=10,
                        fontweight="bold", color=S.SEED_COLOR[seed])
    fig.text(0.5, 0.030, "Held-out confusion at the fixed 0.5 decision threshold; cell "
             "colour is the row-normalised fraction.\nThe MCC-optimal operating threshold "
             "used in the main text is reported separately (Table S3).",
             ha="center", va="center", linespacing=1.7, fontsize=8.0,
             fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S3_confusion_all_models")


# ==========================================================================
# S4 - calibration of every model
# ==========================================================================
def figureS4():
    fig, axes = _grid(2, 5, (11.6, 5.4), hspace=0.44, wspace=0.30,
                      left=0.062, right=0.99, top=0.92, bottom=0.155)
    briers = {m: [] for m in MODELS}
    for r, (split, split_label) in enumerate(SPLITS):
        for c, model in enumerate(MODELS):
            ax = axes[r][c]
            bs = []
            for s in C.SEEDS:
                yt, yp = C.load_predictions(model, s, split)
                mp, fp, ns = reliability(yt, yp)
                ax.plot(mp, fp, marker="o", markersize=4.0, linewidth=1.3,
                        color=S.SEED_COLOR[s], markeredgecolor="white",
                        markeredgewidth=0.6, alpha=0.9)
                bs.append(brier_score_loss(yt, yp))
            if split == "test":
                briers[model] = bs
            ax.plot([0, 1], [0, 1], color=S.C_INK, linestyle="--", linewidth=0.9,
                    alpha=0.6)
            ax.text(0.03, 0.93, f"Brier {np.mean(bs):.3f} ± {np.std(bs):.3f}",
                    transform=ax.transAxes, fontsize=7.4, fontweight="bold",
                    va="top", color=S.C_BEST if model == S.BEST_MODEL else S.C_INK)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if r == 0:
                _title(ax, model)
            if r == 1:
                ax.set_xlabel("Mean predicted probability")
            if c == 0:
                ax.set_ylabel(f"Observed active fraction\n{split_label}")
    _seed_legend(fig)
    fig.text(0.5, 0.062, f"Reliability diagrams with {N_CAL_BINS} equal-count bins; "
             "the diagonal is perfect calibration. Brier scores are mean ± s.d. "
             "over the three scaffold splits.",
             ha="center", fontsize=8.0, fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S4_calibration_all_models")


# ==========================================================================
# S5 - applicability domain, every model
# ==========================================================================
def figureS5():
    admean = pd.read_csv(C.P("reports", "04_ad_mean_sd.csv")).set_index("model")
    adx = pd.read_csv(C.P("reports", "04_ad_across_seeds.csv"))

    fig = plt.figure(figsize=(11.6, 5.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 0.85], hspace=0.52,
                          wspace=0.34, left=0.062, right=0.99, top=0.92,
                          bottom=0.135)

    mets = ["AUC", "AP", "MCC", "BalAcc"]
    labs = ["AUROC", "AP", "MCC", "Bal.\nacc."]

    # row 1: in- vs out-of-domain metrics per model
    for c, model in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, c])
        row = admean.loc[model]
        x = np.arange(len(mets))
        for off, key, col, lab in ((-0.19, "in_domain", S.AD_COLORS["in_domain"], "In domain"),
                                   (0.19, "out_domain", S.AD_COLORS["out_of_domain"], "Out of domain")):
            raw = [row[f"{m}_{key}_mean"] for m in mets]
            e = [0 if pd.isna(row[f"{m}_{key}_std"]) else row[f"{m}_{key}_std"] for m in mets]
            # an undefined metric (single-class subset) is marked, never drawn as zero
            v = [0 if pd.isna(u) else u for u in raw]
            ax.bar(x + off, v, 0.36, yerr=e, color=col, edgecolor=S.C_INK,
                   linewidth=0.8, label=lab,
                   error_kw=dict(elinewidth=0.9, capsize=2, ecolor=S.C_INK))
            for xi, u in zip(x, raw):
                if pd.isna(u):
                    ax.text(xi + off, 0.03, "n/a", ha="center", va="bottom",
                            rotation=90, fontsize=6.2, fontweight="bold",
                            color=S.C_MUTED)
        ax.axhline(0, color=S.C_INK, linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.0)
        ax.set_ylim(-0.45, 1.05)
        if c == 0:
            ax.set_ylabel("Test metric value")
            ax.legend(loc="lower left", fontsize=6.8)
        _title(ax, model)

    # row 2 left: domain coverage per model and seed
    ax = fig.add_subplot(gs[1, 0:2])
    w = 0.26
    for k, s in enumerate(C.SEEDS):
        sub = adx[adx["seed"] == s].set_index("model")
        frac = [100 * sub.loc[m, "n_in_domain"] / sub.loc[m, "n_test"] for m in MODELS]
        ax.bar(np.arange(len(MODELS)) + (k - 1) * w, frac, w,
               color=S.SEED_COLOR[s], edgecolor=S.C_INK, linewidth=0.8,
               label=f"Seed {s}")
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels([S.MODEL_SHORT[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("Test set in domain (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", ncol=3, fontsize=7.0)
    ax.set_title(f"Domain coverage (max Tanimoto ≥ {C.AD_THRESHOLD})", pad=5)

    # row 2 middle: similarity distribution of the held-out sets
    ax = fig.add_subplot(gs[1, 2:4])
    for s in C.SEEDS:
        d = pd.read_csv(C.P("eval_pub", f"seed{s}", "ad",
                            f"ad_scores_{S.BEST_MODEL}_test.csv"))
        ax.hist(d["sim_max"], bins=np.linspace(0, 1, 26), histtype="step",
                linewidth=1.7, color=S.SEED_COLOR[s], label=f"Seed {s}")
    ax.axvline(C.AD_THRESHOLD, color=S.C_VAL, linestyle="--", linewidth=1.5)
    ax.text(C.AD_THRESHOLD + 0.012, ax.get_ylim()[1] * 0.88, "AD threshold",
            color=S.C_VAL, fontsize=7.2, fontweight="bold")
    ax.set_xlabel("Max Tanimoto similarity to train + validation")
    ax.set_ylabel("Test compounds")
    ax.legend(loc="upper right", fontsize=7.0)
    ax.set_title("Similarity of held-out compounds to the training set", pad=5)

    # row 2 right: cost of extrapolation, per model
    ax = fig.add_subplot(gs[1, 4])
    drop = [admean.loc[m, "AUC_in_domain_mean"] - admean.loc[m, "AUC_out_domain_mean"]
            for m in MODELS]
    drop = [0 if pd.isna(d) else d for d in drop]
    ax.bar(np.arange(len(MODELS)), drop,
           color=[S.C_BEST if m == S.BEST_MODEL else S.C_BASE for m in MODELS],
           edgecolor=S.C_INK, linewidth=0.8)
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels([S.MODEL_SHORT[m] for m in MODELS], fontsize=7.6,
                       rotation=30, ha="right")
    ax.set_ylabel("ΔAUROC (in − out)")
    ax.set_title("Cost of extrapolation", pad=5)

    fig.text(0.5, 0.036, "Applicability domain defined as maximum Tanimoto similarity "
             f"≥ {C.AD_THRESHOLD} to any training or validation compound; it depends only on "
             "the split, so coverage is identical across models.\nOut-of-domain subsets are "
             "small (5–12 compounds per split), so those metrics carry wide uncertainty and "
             "are marked n/a where the subset was single-class.",
             ha="center", va="center", linespacing=1.7, fontsize=8.0,
             fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S5_applicability_domain_all_models")


# ==========================================================================
# S6 - error slicing by similarity, domain and scaffold frequency
# ==========================================================================
def figureS6():
    sl = pd.read_csv(C.P("reports", "05_error_slices_mean_sd.csv"))

    fig, axes = _grid(3, 5, (11.6, 7.6), hspace=0.50, wspace=0.30,
                      left=0.070, right=0.99, top=0.935, bottom=0.175)

    # row 0: AUROC vs similarity bin
    for c, model in enumerate(MODELS):
        ax = axes[0][c]
        d = sl[(sl["model"] == model) & (sl["slice_type"] == "similarity")].copy()
        d["x"] = d["slice_bin"].map(slice_center)
        d = d.dropna(subset=["x"]).sort_values("x")
        ok = d["AUC_mean"].notna()
        ax.errorbar(d.loc[ok, "x"], d.loc[ok, "AUC_mean"],
                    yerr=d.loc[ok, "AUC_std"].fillna(0), fmt="-o",
                    color=S.C_BEST if model == S.BEST_MODEL else S.C_TRAIN,
                    linewidth=1.6, markersize=4.6, capsize=2.5, elinewidth=0.9,
                    ecolor=S.C_INK, markeredgecolor="white", markeredgewidth=0.6)
        for _, r in d[ok].iterrows():
            ax.text(r["x"], min(r["AUC_mean"] + 0.07, 1.03), f"n≈{r['n_mean']:.0f}",
                    ha="center", fontsize=6.2, fontweight="bold", color=S.C_MUTED)
        ax.axvline(C.AD_THRESHOLD, color=S.C_VAL, linestyle="--", linewidth=1.2)
        ax.axhline(0.5, color=S.C_INK, linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_ylim(0.0, 1.10)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Max Tanimoto similarity", fontsize=8.2)
        _title(ax, model)
        if c == 0:
            ax.set_ylabel("AUROC\nby similarity bin")

    # row 1: metrics in vs out of domain
    for c, model in enumerate(MODELS):
        ax = axes[1][c]
        d = sl[(sl["model"] == model) & (sl["slice_type"] == "domain")]
        mets = ["AUC", "AP", "MCC", "BalAcc"]
        x = np.arange(len(mets))
        for off, key, col in ((-0.19, "in_domain(sim>=0.35)", S.AD_COLORS["in_domain"]),
                              (0.19, "out_domain(sim<0.35)", S.AD_COLORS["out_of_domain"])):
            row = d[d["slice_bin"] == key]
            if row.empty:
                continue
            row = row.iloc[0]
            v = [0 if pd.isna(row[f"{m}_mean"]) else row[f"{m}_mean"] for m in mets]
            e = [0 if pd.isna(row[f"{m}_std"]) else row[f"{m}_std"] for m in mets]
            ax.bar(x + off, v, 0.36, yerr=e, color=col, edgecolor=S.C_INK,
                   linewidth=0.8,
                   error_kw=dict(elinewidth=0.9, capsize=2, ecolor=S.C_INK))
        ax.axhline(0, color=S.C_INK, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["AUROC", "AP", "MCC", "Bal.\nacc."], fontsize=6.8)
        ax.set_ylim(-0.5, 1.05)
        if c == 0:
            ax.set_ylabel("In vs out of domain")

    # row 2: separation of the two classes in the predicted score
    bins = np.linspace(0, 1, 26)
    for c, model in enumerate(MODELS):
        ax = axes[2][c]
        yt = np.concatenate([C.load_predictions(model, s, "test")[0] for s in C.SEEDS])
        yp = np.concatenate([C.load_predictions(model, s, "test")[1] for s in C.SEEDS])
        for cls, col in ((0, S.C_INACTIVE), (1, S.C_ACTIVE)):
            ax.hist(yp[yt == cls], bins=bins, color=col, alpha=0.62,
                    edgecolor="none")
        ax.axvline(0.5, color=S.C_INK, linestyle="--", linewidth=1.1)
        # median score of each class quantifies the separation
        sep = np.median(yp[yt == 1]) - np.median(yp[yt == 0])
        ax.text(0.5, 0.98, f"Δmedian {sep:+.2f}", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.2, fontweight="bold",
                color=S.C_BEST if model == S.BEST_MODEL else S.C_INK)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Predicted probability", fontsize=8.2)
        if c == 0:
            ax.set_ylabel("Score separation\n(test, seeds pooled)")
            n_neg, n_pos = int((yt == 0).sum()), int((yt == 1).sum())

    fig.legend(handles=[Patch(facecolor=S.C_INACTIVE, alpha=0.62,
                              label=f"True inactive (n={n_neg})"),
                        Patch(facecolor=S.C_ACTIVE, alpha=0.62,
                              label=f"True active (n={n_pos})"),
                        Patch(facecolor=S.AD_COLORS["in_domain"], edgecolor=S.C_INK,
                              label="In domain"),
                        Patch(facecolor=S.AD_COLORS["out_of_domain"], edgecolor=S.C_INK,
                              label="Out of domain")],
               loc="lower center", ncol=4, fontsize=8.0,
               bbox_to_anchor=(0.5, 0.088), frameon=False)

    fig.text(0.5, 0.034, "Held-out performance sliced by nearest-neighbour similarity "
             "(top; dashed line = applicability-domain boundary) and by domain membership "
             "(middle), with the predicted-score distribution of each true class "
             "(bottom).\nMean ± s.d. over three scaffold splits. Slicing by scaffold "
             "frequency is not shown: scaffold splitting leaves only 1–3 held-out "
             "compounds per split whose Murcko scaffold occurs in training, too few to "
             "define a metric.",
             ha="center", va="center", linespacing=1.7, fontsize=8.0,
             fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S6_error_slicing_all_models")


# ==========================================================================
# S7 - error slicing by physicochemical property
# ==========================================================================
def figureS7():
    sx = pd.read_csv(C.P("reports", "05_error_slices_across_seeds.csv"))
    props = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotB", "Rings"]
    props = [p for p in props if f"property:{p}" in set(sx["slice_type"])]

    fig, axes = _grid(len(props), 5, (11.6, 1.08 * len(props) + 1.4),
                      hspace=0.42, wspace=0.30, left=0.075, right=0.99,
                      top=0.945, bottom=0.095)
    for r, prop in enumerate(props):
        for c, model in enumerate(MODELS):
            ax = axes[r][c]
            d = sx[(sx["model"] == model) &
                   (sx["slice_type"] == f"property:{prop}")].copy()
            d["x"] = d["slice_bin"].map(slice_center)
            d = d.dropna(subset=["x", "AUC"])
            for s in C.SEEDS:
                sub = d[d["seed_name"] == f"seed{s}"].sort_values("x")
                if sub.empty:
                    continue
                ax.plot(sub["x"], sub["AUC"], marker="o", markersize=3.8,
                        linewidth=1.2, color=S.SEED_COLOR[s], alpha=0.9,
                        markeredgecolor="white", markeredgewidth=0.5)
            ax.axhline(0.5, color=S.C_INK, linestyle=":", linewidth=0.9, alpha=0.6)
            ax.set_ylim(0.0, 1.06)
            if r == 0:
                _title(ax, model)
            if c == 0:
                ax.set_ylabel(f"AUROC\n{prop}", fontsize=8.5)
            ax.tick_params(labelsize=7.0)
    _seed_legend(fig, y=0.040)
    fig.text(0.5, 0.010, "Held-out AUROC within tertile bins of each physicochemical "
             "property, per seed. Bin edges are set per split, so points are plotted at "
             "the bin midpoint and seeds are not expected to align exactly.",
             ha="center", fontsize=8.0, fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S7_property_slicing_all_models")


# ==========================================================================
# S8 - hyperparameter search
# ==========================================================================
def figureS8():
    fig, axes = _grid(2, 5, (11.6, 5.6), hspace=0.40, wspace=0.32,
                      left=0.070, right=0.99, top=0.93, bottom=0.235)
    for c, model in enumerate(MODELS):
        # top: distribution of cross-validated scores over the sampled configs
        ax = axes[0][c]
        for k, s in enumerate(C.SEEDS):
            p = C.P("eval_pub", f"seed{s}", "tuning",
                    f"{model}_random_search_cv_results.csv")
            if not os.path.exists(p):
                continue
            cv = pd.read_csv(p)
            v = cv["mean_test_score"].values
            xj = k + np.random.default_rng(s).uniform(-0.16, 0.16, len(v))
            ax.scatter(xj, v, s=13, color=S.SEED_COLOR[s], alpha=0.55,
                       linewidths=0, zorder=3)
            best = cv.loc[cv["rank_test_score"].idxmin()]
            ax.scatter([k], [best["mean_test_score"]], s=54, marker="*",
                       color=S.C_BEST, edgecolor=S.C_INK, linewidth=0.7, zorder=5)
            ax.text(k + 0.22, best["mean_test_score"],
                    f"{best['mean_test_score']:.3f}", ha="left", va="center",
                    fontsize=6.6, fontweight="bold")
        ax.set_xticks(range(len(C.SEEDS)))
        ax.set_xticklabels([f"Seed {s}" for s in C.SEEDS], fontsize=7.4)
        ax.set_xlim(-0.45, len(C.SEEDS) - 0.15)
        _title(ax, model)
        if c == 0:
            ax.set_ylabel("CV AUROC\n(25 sampled configs)")

        # bottom: generalisation gap of the selected configuration
        ax = axes[1][c]
        tr, va, xs = [], [], []
        for k, s in enumerate(C.SEEDS):
            p = C.P("eval_pub", f"seed{s}", "tuning",
                    f"{model}_random_search_cv_results.csv")
            if not os.path.exists(p):
                continue
            cv = pd.read_csv(p)
            best = cv.loc[cv["rank_test_score"].idxmin()]
            tcols = [c_ for c_ in cv.columns
                     if c_.startswith("split") and c_.endswith("_train_score")]
            xs.append(k)
            tr.append(float(np.mean([best[c_] for c_ in tcols])) if tcols else np.nan)
            va.append(float(best["mean_test_score"]))
        if xs:
            x = np.array(xs, dtype=float)
            ax.bar(x - 0.18, tr, 0.34, color=S.C_BASE, edgecolor=S.C_INK,
                   linewidth=0.8, label="CV train fold")
            ax.bar(x + 0.18, va, 0.34, color=S.C_BEST, edgecolor=S.C_INK,
                   linewidth=0.8, label="CV validation fold")
            for xi, t, v in zip(x, tr, va):
                ax.text(xi, min(t, 1.0) + 0.015, f"gap {t - v:+.3f}", ha="center",
                        fontsize=6.4, fontweight="bold", color=S.C_MUTED)
            ax.set_xticks(x)
            ax.set_xticklabels([f"Seed {C.SEEDS[int(i)]}" for i in x], fontsize=7.4)
        ax.set_ylim(0.5, 1.14)
        if c == 0:
            ax.set_ylabel("AUROC of the\nselected configuration")
    _seed_legend(fig, y=0.125, extra=[
        Line2D([], [], marker="*", linestyle="", markersize=9, color=S.C_BEST,
               label="Selected configuration"),
        Patch(facecolor=S.C_BASE, edgecolor=S.C_INK, label="CV train fold"),
        Patch(facecolor=S.C_BEST, edgecolor=S.C_INK, label="CV validation fold")])
    fig.text(0.5, 0.016, "Randomised hyperparameter search: 25 sampled configurations per "
             "model and split, scored by stratified five-fold cross-validated AUROC on the "
             "training partition (top).\nThe bottom row contrasts the training-fold and "
             "validation-fold score of the selected configuration, so the gap between them "
             "shows how much each model overfits its folds.\nThe test set was never used "
             "for selection.",
             ha="center", va="bottom", linespacing=1.7, fontsize=8.0,
             fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S8_hyperparameter_search")


# ==========================================================================
# S9 - per-seed metric heatmaps and cross-seed spread
# ==========================================================================
def figureS9():
    mx = pd.read_csv(C.P("reports", "03_metrics_across_seeds.csv"))
    ms = pd.read_csv(C.P("reports", "03_metrics_mean_sd.csv")).set_index("model")
    mets = [("AUC_train_oof", "AUROC\n(train OOF)"), ("AUC_test", "AUROC\n(test)"),
            ("AP_train_oof", "AP\n(train OOF)"), ("AP_test", "AP\n(test)"),
            ("MCC_test", "MCC\n(test)"), ("BalAcc_test", "Bal. acc.\n(test)")]

    fig = plt.figure(figsize=(10.4, 6.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.88], hspace=0.16,
                          wspace=0.95, left=0.105, right=0.985,
                          top=0.945, bottom=0.085)

    heat_axes = []
    for c, seed in enumerate(C.SEEDS):
        ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2])
        heat_axes.append(ax)
        sub = mx[mx["seed"] == seed].set_index("model")
        M = np.array([[sub.loc[m, k] for k, _ in mets] for m in MODELS])
        im = ax.imshow(M, cmap="RdYlBu_r", vmin=0.3, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=7.0, fontweight="bold",
                        color="white" if M[i, j] > 0.86 or M[i, j] < 0.45 else S.C_INK)
        ax.set_xticks(range(len(mets)))
        ax.set_xticklabels([l for _, l in mets], fontsize=6.8, rotation=45, ha="right")
        ax.set_yticks(range(len(MODELS)))
        ax.grid(False)
        ax.set_title(f"Seed {seed}", pad=5, color=S.SEED_COLOR[seed])
        # model names once, on the leftmost heatmap only
        if c == 0:
            ax.set_yticklabels([S.MODEL_LABEL[m] for m in MODELS], fontsize=7.6)
            ax.set_ylabel("Model")
        else:
            ax.set_yticklabels([])

    # mean +/- s.d. summary
    ax = fig.add_subplot(gs[1, 0:3])
    keys = [("AUC_test", "AUROC"), ("AP_test", "AP"), ("MCC_test", "MCC"),
            ("BalAcc_test", "Bal. acc.")]
    x = np.arange(len(keys)); w = 0.16
    for k, m in enumerate(MODELS):
        v = [ms.loc[m, f"{a}_mean"] for a, _ in keys]
        e = [ms.loc[m, f"{a}_std"] for a, _ in keys]
        ax.bar(x + (k - 2) * w, v, w, yerr=e,
               color=S.MODEL_COLOR[m], edgecolor=S.C_INK, linewidth=0.7,
               label=S.MODEL_SHORT[m],
               error_kw=dict(elinewidth=0.8, capsize=1.8, ecolor=S.C_INK))
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=7.4,
                                         rotation=25, ha="right")
    ax.set_ylim(0, 1.22); ax.set_ylabel("Test metric (mean ± s.d.)")
    ax.legend(loc="upper center", ncol=5, fontsize=7.0, columnspacing=0.9,
              handlelength=0.9)
    ax.set_title("Cross-seed summary", pad=5)

    # replicate spread: test AUROC per seed
    ax = fig.add_subplot(gs[1, 3:6])
    for k, m in enumerate(MODELS):
        v = [mx[(mx["model"] == m) & (mx["seed"] == s)]["AUC_test"].iloc[0]
             for s in C.SEEDS]
        ax.plot([k] * 3, v, linestyle="-", color=S.C_BASE, linewidth=1.2, zorder=2)
        for s, val in zip(C.SEEDS, v):
            ax.scatter([k], [val], s=42, color=S.SEED_COLOR[s], zorder=4,
                       edgecolor="white", linewidth=0.7)
        ax.scatter([k], [np.mean(v)], s=70, marker="_", color=S.C_INK, zorder=5,
                   linewidth=2.0)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([S.MODEL_SHORT[m] for m in MODELS], fontsize=7.6)
    ax.set_ylabel("Test AUROC")
    ax.set_ylim(0.65, 1.02)
    ax.set_title("Replicate spread", pad=5)
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=6,
                              color=S.SEED_COLOR[s], label=f"Seed {s}")
                       for s in C.SEEDS]
              + [Line2D([], [], marker="_", linestyle="", markersize=10,
                        markeredgewidth=2.0, color=S.C_INK, label="Mean")],
              loc="upper center", ncol=4, fontsize=7.0)

    cb = fig.colorbar(im, ax=heat_axes, orientation="horizontal",
                      fraction=0.055, pad=0.17, aspect=55)
    cb.set_label("Metric value", fontsize=7.6, fontweight="bold")
    cb.ax.tick_params(labelsize=6.8)

    fig.text(0.5, 0.010, "Per-split performance of every model (top) with the "
             "cross-seed summary and replicate spread (bottom). Confusion-derived metrics "
             "use the fixed 0.5 threshold.",
             ha="center", fontsize=8.0, fontweight="bold", color=S.C_MUTED)
    _bold(fig)
    S.save(fig, C.SI_OUT, "Figure_S9_metric_heatmaps_all_models")


ALL = [figureS1, figureS2, figureS3, figureS4, figureS5,
       figureS6, figureS7, figureS8, figureS9]


if __name__ == "__main__":
    print("Supplementary figures S1-S9 ...")
    for fn in ALL:
        print(fn.__name__)
        fn()
