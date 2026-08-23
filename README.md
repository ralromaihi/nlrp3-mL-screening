# Consensus machine learning, docking and dynamics for NLRP3 inhibitor discovery

Code and analysis pipeline

> **Consensus machine learning, docking and dynamics prioritise *Morus* natural products as NLRP3 inhibitor candidates in atherosclerosis**


This repository holds every script that produced the results, figures and tables in
the paper: data curation from ChEMBL, scaffold-split QSAR modelling of five
classifiers, applicability-domain analysis, SHAP and R-group interpretation,
consensus virtual screening of a natural-product library, the cpptraj inputs for the
molecular-dynamics analysis, and the tooling that builds the manuscript itself.

---

## What the pipeline does

| Stage | Result |
|---|---|
| Curation | 1,178 ChEMBL records reduced to **610 unique compounds** with pIC50 labels |
| Representation | 2048-bit Morgan fingerprints, radius 2 (ECFP4-equivalent) |
| Splitting | Bemis–Murcko scaffold split, three seeds, **488 / 61 / 61** compounds |
| Modelling | Five classifiers, 25 sampled hyperparameter configurations each, 5-fold CV |
| Best model | XGBoost, held-out **AUROC 0.868 ± 0.052** |
| Applicability domain | Maximum Tanimoto ≥ 0.35 to train + validation |
| Screening | 3,051 catalogue entries reduced to **2,983 unique compounds**, ranked by three-model consensus |
| Structure-based | Top **48** docked with AutoDock Vina, **5** advanced |
| Dynamics | **7 systems × 500 ns** in AMBER26, MM-GBSA over the final 50 ns |

---

## Repository layout

```
src/
  01_curation/        ChEMBL extraction, audit, standardisation, pIC50 and labels
  02_qsar/            scaffold splits, model training and tuning, metrics,
                      applicability domain, error slicing, calibration
  03_interpretability/ SHAP attribution, fingerprint-bit substructures,
                      R-group decomposition and the R1 x R2 map
  04_screening/       library preparation, fingerprints, consensus inference,
                      UMAP embedding and diversity selection
  05_reporting/       assembles the numeric package behind the tables
figures/              publication figure package (see the figure map below)
md/cpptraj/           cpptraj inputs, one folder per simulated system
```

Data, model checkpoints, trajectories and built documents are not tracked here. See
[Data availability](#data-availability).

---

## Reproducing the analysis

Run the stages in order from the project root. Each script writes a JSON manifest
recording input SHA-256 hashes, the resolved parameters and the package versions, so
every reported number traces back to an exact input.

```bash
# 1. curation
python src/01_curation/extract_acc2_chembl36_sqlite.py --db chembl_36.db \
    --target CHEMBL1741208 --outdir NLRP3_QSAR --units nM,uM
python src/01_curation/00_data_audit_and_curation.py --out_root QSAR_ML_Project

# 2. splits, models, evaluation
python src/02_qsar/01_scaffold_split_generation.py --seeds 1 2 3 \
    --train_frac 0.8 --val_frac 0.1 --test_frac 0.1
python src/02_qsar/02_qsar_ml_train_eval_pub.py --out_root QSAR_ML_Project
python src/02_qsar/03_aggregate_seeds_and_make_tables.py --out_root QSAR_ML_Project
python src/02_qsar/04_applicability_domain_tanimoto.py --ad_threshold 0.35
python src/02_qsar/05_error_slicing_by_similarity_and_properties.py
python src/02_qsar/08_calibration_and_threshold_policy.py

# 3. interpretability
python src/03_interpretability/06_interpretability_shap_best_model.py
python src/03_interpretability/11_interpret_top_bits_substructures_svg.py
python src/03_interpretability/12_rgroup_decomposition_score_correlation.py
python src/03_interpretability/13_rgroup_r1xr2_heatmap.py

# 4. virtual screening
python src/04_screening/9a_screen_01_prepare_database.py
python src/04_screening/9b_screen_02_build_fingerprints.py
python src/04_screening/9c_screen_03_ensemble_infer_rank.py
python src/04_screening/10_screen_04_post_analysis_umap_ad_diversity.py

# 5. figures
cd figures && python build_all.py
```

Seeds are fixed at 1, 2 and 3 throughout. Every estimator, hyperparameter search and
cross-validation shuffle takes its seed from the split seed, so a rerun reproduces the
published numbers.

### Molecular dynamics

Trajectories were produced in AMBER26 and are too large to distribute. The analysis is
fully specified by the cpptraj inputs in `md/cpptraj/`, one folder per system, covering
RMSD and RMSF, radius of gyration, ligand RMSD, and the PCA. Simulation settings are in
Methods Section 4.13; analysis settings in Section 4.14.

## Data availability

| Input | Source |
|---|---|
| Bioactivity data | ChEMBL release 36, target CHEMBL1741208, accessed 12 April 2025 |
| Screening library | MedChemExpress Natural Product Library, HY-L021 |
| Receptor | PDB **7ALV**, NLRP3 NACHT domain with a small-molecule inhibitor |

---

## Software environment

Analyses ran under Python 3.11.14. See `requirements.txt` for the pinned set, or
create the environment with:

```bash
conda env create -f environment.yml
conda activate nlrp3-ml
```

External tools not installable from PyPI:

| Tool | Used for |
|---|---|
| AMBER26 | molecular dynamics, MM-GBSA |
| AutoDock Vina | molecular docking |
| Molecular graphics, interaction diagrams |


---

## Citation

If you use this code, please cite the paper. A machine-readable record is in
[`CITATION.cff`](CITATION.cff).

---

## License

Released under the MIT License. See [LICENSE](LICENSE).