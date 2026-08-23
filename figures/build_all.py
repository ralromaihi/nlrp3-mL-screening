"""Build every manuscript figure into Manuscript/Figures as SVG+PNG+PDF,
plus MD Tables 6-7 into Manuscript/Tables.

Figures 1-6   : QSAR pipeline (curation -> screening).
Figures 7-12  : molecular dynamics (RMSD, RMSF, Rg, PCA, H-bonds, MM-GBSA).
Figures 13-14 : model interpretability (SHAP) and R-group SAR of the hit series.
Figures S1-S9 : supplementary evidence for every model and every scaffold split,
                written to Manuscript/Figures/SI/.

The build numbers figures in pipeline order. The final selection of which
fourteen become the main-text figures and which move to the supplement is made
at manuscript assembly; the file names carry the analysis, not the position.

Run from this directory:  python build_all.py
"""
import fig1_curation, fig2_splitting, fig3_benchmarking
import fig4_calibration, fig5_ad_interpret, fig6_screening
import fig7_9_md_stability, fig10_12_md_dynamics
import fig13_shap, fig14_rgroup
import figS_models

if __name__ == "__main__":
    print("Building NLRP3 QSAR + MD manuscript figures ...")
    fig1_curation.figure1()
    fig2_splitting.figure2()
    fig3_benchmarking.figure3()
    fig4_calibration.figure4()
    fig5_ad_interpret.figure5()
    fig6_screening.figure6()
    fig7_9_md_stability.figure7()
    fig7_9_md_stability.figure8()
    fig7_9_md_stability.figure9()
    fig10_12_md_dynamics.figure10()
    fig10_12_md_dynamics.figure11()
    fig10_12_md_dynamics.figure12()
    fig13_shap.figure13()
    fig14_rgroup.figure14()

    print("Building supplementary figures S1-S9 ...")
    for fn in figS_models.ALL:
        fn()

    print("Done. Figures -> Manuscript/Figures/ (supplement in .../SI/) ; "
          "MD tables -> Manuscript/Tables/")
