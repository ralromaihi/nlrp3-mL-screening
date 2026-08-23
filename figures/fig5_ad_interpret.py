"""Figure 5 - Applicability domain and model interpretability (XGBoost).

Panels: (a) test performance inside vs outside the applicability domain,
(b) discrimination as a function of Tanimoto similarity to the training set,
(c) applicability-domain coverage of each held-out set, (d) the most
influential Morgan fingerprint bits by mean absolute SHAP value.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import mpl_style as S
import _common as C

S.apply_style()
BEST = S.BEST_MODEL


def figure5():
    ad = pd.read_csv(C.P("reports", "04_ad_mean_sd.csv"))
    ad = ad[ad["model"] == BEST].iloc[0]
    adx = pd.read_csv(C.P("reports", "04_ad_across_seeds.csv"))
    adx = adx[adx["model"] == BEST]
    slc = pd.read_csv(C.P("reports", "05_error_slices_mean_sd.csv"))
    sim = slc[(slc["model"] == BEST) & (slc["slice_type"] == "similarity")].copy()
    shap = pd.read_csv(C.P("reports", "06_shap_best_model_summary.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    fig.subplots_adjust(hspace=0.56, wspace=0.34, left=0.09, right=0.985,
                        top=0.92, bottom=0.11)

    # -- (a) in-domain vs out-of-domain performance ----------------------------
    ax = axes[0, 0]
    mets = ["AUC", "AP", "MCC", "BalAcc"]
    labs = ["AUROC", "AP", "MCC", "Bal.\nacc."]
    ind = [ad[f"{m}_in_domain_mean"] for m in mets]
    ind_e = [ad[f"{m}_in_domain_std"] for m in mets]
    out = [ad[f"{m}_out_domain_mean"] for m in mets]
    out_e = [ad[f"{m}_out_domain_std"] for m in mets]
    x = np.arange(len(mets))
    ax.bar(x - 0.19, ind, 0.36, yerr=ind_e, color=S.AD_COLORS["in_domain"],
           edgecolor=S.C_INK, linewidth=0.9, label="In domain",
           error_kw=dict(elinewidth=1.0, capsize=2.5, ecolor=S.C_INK))
    ax.bar(x + 0.19, out, 0.36, yerr=out_e, color=S.AD_COLORS["out_of_domain"],
           edgecolor=S.C_INK, linewidth=0.9, label="Out of domain",
           error_kw=dict(elinewidth=1.0, capsize=2.5, ecolor=S.C_INK))
    ax.axhline(0, color=S.C_INK, linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.8)
    ax.set_ylabel("Test metric value"); ax.set_ylim(-0.3, 1.05)
    ax.legend(loc="lower left", fontsize=7.2)
    ax.set_title("Reliability inside vs outside the domain", pad=6)
    S.panel_label(ax, "a", dx=-0.18)

    # -- (b) discrimination vs similarity --------------------------------------
    ax = axes[0, 1]
    sim = sim[sim["AUC_mean"].notna()].copy()
    centers, aucs, errs, ns = [], [], [], []
    for _, r in sim.iterrows():
        m = re.findall(r"[\d.]+", r["slice_bin"])
        centers.append((float(m[0]) + float(m[1])) / 2)
        aucs.append(r["AUC_mean"]); errs.append(r["AUC_std"] if pd.notna(r["AUC_std"]) else 0)
        ns.append(r["n_mean"])
    order = np.argsort(centers)
    centers = np.array(centers)[order]; aucs = np.array(aucs)[order]
    errs = np.array(errs)[order]; ns = np.array(ns)[order]
    ax.errorbar(centers, aucs, yerr=errs, fmt="-o", color=S.C_BEST, linewidth=1.9,
                markersize=6, markeredgecolor="white", markeredgewidth=0.9,
                capsize=3, elinewidth=1.0, ecolor=S.C_INK, zorder=5)
    for cx, a, n in zip(centers, aucs, ns):
        ax.text(cx, a + 0.05, f"n≈{int(round(n))}", ha="center", fontsize=6.6, fontweight="bold")
    ax.axvline(C.AD_THRESHOLD, color=S.C_VAL, linestyle="--", linewidth=1.4)
    ax.text(C.AD_THRESHOLD + 0.01, 0.55, "AD\nthreshold", color=S.C_VAL,
            fontsize=7.0, fontweight="bold", va="bottom")
    ax.axhline(0.5, color=S.C_INK, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xlabel("Max Tanimoto similarity to train+val")
    ax.set_ylabel("AUROC"); ax.set_ylim(0.3, 1.05)
    ax.set_title("Discrimination vs similarity to training set", pad=6)
    S.panel_label(ax, "b", dx=-0.18)

    # -- (c) applicability-domain coverage of held-out sets --------------------
    ax = axes[1, 0]
    x = np.arange(len(C.SEEDS))
    n_in = [int(adx[adx["seed"] == s]["n_in_domain"].iloc[0]) for s in C.SEEDS]
    n_out = [int(adx[adx["seed"] == s]["n_out_domain"].iloc[0]) for s in C.SEEDS]
    ax.bar(x, n_in, 0.6, color=S.AD_COLORS["in_domain"], edgecolor=S.C_INK,
           linewidth=0.9, label="In domain")
    ax.bar(x, n_out, 0.6, bottom=n_in, color=S.AD_COLORS["out_of_domain"],
           edgecolor=S.C_INK, linewidth=0.9, label="Out of domain")
    for xi, (a, b) in enumerate(zip(n_in, n_out)):
        ax.text(xi, a / 2, f"{a}", ha="center", va="center", fontsize=7.4,
                fontweight="bold", color="white")
        ax.text(xi, a + b / 2, f"{b}", ha="center", va="center", fontsize=7.4,
                fontweight="bold", color=S.C_INK)
    ax.set_xticks(x); ax.set_xticklabels([f"Seed {s}" for s in C.SEEDS])
    ax.set_ylabel("Test compounds"); ax.set_ylim(0, max(np.add(n_in, n_out)) * 1.18)
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, bbox_to_anchor=(0.5, 1.04))
    ax.set_title(f"Domain coverage (Tanimoto ≥ {C.AD_THRESHOLD})", pad=6)
    S.panel_label(ax, "c", dx=-0.18)

    # -- (d) SHAP top fingerprint bits -----------------------------------------
    ax = axes[1, 1]
    top = shap.sort_values("mean_abs_shap_mean", ascending=False).head(12)[::-1]
    y = np.arange(len(top))
    ax.barh(y, top["mean_abs_shap_mean"], xerr=top["mean_abs_shap_sd"],
            color=S.C_BEST, edgecolor=S.C_INK, linewidth=0.8, height=0.72,
            error_kw=dict(elinewidth=0.9, capsize=2, ecolor=S.C_INK))
    ax.set_yticks(y); ax.set_yticklabels(top["feature"], fontsize=7.0)
    ax.set_xlabel("Mean |SHAP| (impact on log-odds)")
    ax.set_ylabel("Morgan bit")
    ax.set_xlim(0, (top["mean_abs_shap_mean"] + top["mean_abs_shap_sd"]).max() * 1.12)
    ax.set_title("Most influential features (XGBoost)", pad=6)
    S.panel_label(ax, "d", dx=-0.24)

    S.save(fig, C.OUT, "Figure_5_applicability_domain_interpretability")


if __name__ == "__main__":
    print("Figure 5")
    figure5()
