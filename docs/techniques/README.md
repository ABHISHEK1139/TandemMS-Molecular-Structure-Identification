# Engineering & Modeling Techniques Reference — Index

This section documents the **cross-cutting algorithms, physics calibrations, neural architectures, meta-ranking designs, safety shields, and validation gates** powering our Top 5 CASMI 2026 models (`v153–v164`) and late-stage frontier submissions (`v168–v169`).

---

## Chapters (`~110–150` Lines Each)

1. [**01 — Physics, Retrieval Geometry & Mass Calibration**](01_physics_retrieval_and_mass_calibration.md)
   - Clean 7-adduct precursor neutralization, systematic `-1.4 ppm` Bruker timsTOF bias, frozen multi-tier search windows (`8.5 / 30 / 20 ppm / ±200 Da`), `RDKit 2026.03.3` tautomer canonicalization + InChIKey-14 parity, non-circular `93.94%` coverage proof across `1.15M` spectra, and `47.7M` Virtual NP pool expansion.
2. [**02 — Neural Consensus & Forward MS/MS Physics**](02_neural_consensus_and_forward_physics.md)
   - The `8` published PyTorch spectral architectures (`em_fpformer` .. `fragdiff_bridge`), `4` `jnliang e160` channels, `13th` SSL `DreamsFP D2` (`tan+cos`) channel, conditional `MS2DeepScore` shield, `FPNet` bank, and guarded `ICEBERG 2.1 + GLACIER` forward physics under isolated `RDKit 2025.03.6`.
3. [**03 — Meta-Ranking, Decision Guards & External Rescue**](03_meta_ranking_guards_and_external_rescue.md)
   - Domain-invariant `Ens52MetaRanker` (no `d_max` memorization, `0.35` margin), `Choice79` / `SetT79` first-choice differential fingerprint stacking, `Sovereign Match Shield`, `K >= 10` multi-peak library gating, in-place `C2a` swap bugfix, `STRAT` weak revert, and unanimous `Spec2Mol + Class3` rescue.
4. [**04 — Validation Doctrine & Rejected Ablations**](04_validation_doctrine_and_rejected_ablations.md)
   - Why legacy synthetic/drug-like benchmarks (`v4`, `Enveda-180`, `NP250`) inverted on Kaggle, our corrected `612`-NP `DC/D1/D2` gate, source-transfer audits, and exact postmortems of rejected bets (`v31` residuals, `v33` PubChem dilution, `MIST` ×6, `v141–v155`, `v157`, `extlib2`, `A3`, `E1`).

---

## Primary Code Mapping

- `src/core/`: Adduct tables, spectrum peak normalization, formula utilities, canonical identity helpers.
- `src/search/`: Cosine, spectral entropy, peak matching (`K >= 10`), analog mass-shift search (`±200 Da`).
- `src/models/`: `FPNet`, `MS2DeepScore`, `Spec2Mol-NP`, same-formula isomer rerankers (`RR8`).
- `src/inference/`: `choice79.py`, `isomer_choice.py`, `kaggle_mm_helpers.py`, `mist_channel.py`, `mist_frontier_overlay.py`, `pipeline.py`.
- `scripts/`: Versioned kernel builders (`build_v164_kernel.py`, `build_v163_kernel.py`, `build_iter17_kernel.py`, `build_v165_strict_rescue_kernel.py`, `build_choice79_cpu.py`, `build_cpu_ports_v164_v165_v168.py`, `build_sota_submission_kernel.py`), Swarm meta-ranker/Class-3 trainers, and NP benchmarks (`build_np_holdout_benchmark.py`).
