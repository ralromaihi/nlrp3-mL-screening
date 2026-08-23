# Molecular dynamics

Seven systems were simulated for 500 ns each in AMBER26: the apo enzyme, the 7ALV
reference complex, and the five prioritised compounds in their top-scoring docked
poses. Coordinates were written every 50 ps, giving 10,000 frames per trajectory.

Simulation settings are given in Methods Section 4.13 and analysis settings in
Section 4.14. In summary:

| Setting | Value |
|---|---|
| Protein force field | ff19SB |
| Water | OPC, truncated octahedral box, 12 Å margin |
| Ligands | GAFF2 with AM1-BCC charges |
| Thermostat | Langevin, 300 K, collision frequency 2.0 ps⁻¹ |
| Barostat | Berendsen, 1 bar |
| Constraints | SHAKE on bonds to hydrogen, 2 fs step |
| Cutoff | 10 Å, particle-mesh Ewald for long-range electrostatics |
| Production | 500 ns per system, single trajectory |
| MM-GBSA | GB-Neck2 (igb = 8), 0.15 M salt, 500 frames from the final 50 ns |

## cpptraj inputs

`cpptraj/<system>/` contains the inputs actually run:

| File | Analysis |
|---|---|
| `rmsd_rmsf/01_rmsd_rmsf.in` | Cα and backbone RMSD, per-residue RMSF |
| `rg/02_rg.in` | mass-weighted radius of gyration, residues 1-550 |
| `pca/03_pca_main.in` | covariance matrix, diagonalisation, projection |
| `pca/04_pca_modes.in` | mode trajectory for visualisation |
| `pca/05_pca_fraction.in` | variance fractions |
| `ligand_rmsd/06_ligand_rmsd.in` | ligand RMSD after fitting on the protein backbone |

Topology and trajectory paths in these files point at the machine where the
simulations were run; change them to your own paths before rerunning.
