# CASMI26 Spec2Mol-NP & DreamsFP Runtime

Self-contained dual-head (10,226-bit FP + 256-d cross-modal contrastive) transformer `Spec2MolNP` trained strictly scaffold-disjoint on 2,099,523 MS/MS spectra (212,265 molecules) across `train.parquet`, MassBank, and MoNA/GNPS.

Includes standalone `dreams_model.py` (MIT, Bushuiev et al. / pluskal-lab DreaMS port) and `spec2mol_runtime.py` for T4/P100 precision-safe integration.
