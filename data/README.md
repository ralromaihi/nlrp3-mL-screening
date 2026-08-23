# Data

Input data is not tracked in this repository. The pipeline regenerates every
intermediate from the three sources below.

| Input | How to obtain |
|-------|---------------|
| ChEMBL release 36 | Download the SQLite distribution from the ChEMBL FTP site. Accessed for this work on 12 April 2025. Target CHEMBL1741208. |
| MedChemExpress HY-L021 | Natural Product Library catalogue export, supplied as CSV with SMILES. |
| PDB 7ALV | NLRP3 NACHT domain in complex with a small-molecule inhibitor. |

Running `src/01_curation/extract_acc2_chembl36_sqlite.py` against the ChEMBL SQLite
file writes the raw and QSAR-ready tables; everything downstream follows from those.

Trajectories from the molecular-dynamics runs are large and archived separately. The
cpptraj inputs in `md/cpptraj/` fully specify the analysis applied to them.
