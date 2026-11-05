# Wiring CrossModalRerankerV2 into `rank_query` (v2.1)

Target file: `src/inference/pipeline.py`, method `rank_query` (the production path).
Read against that file's actual code, not from memory — the insertion points below
use its real variable names.

## What the code already does (and the exact wiring point)

1. `rank_query` builds, per candidate, a 10-D evidence vector (`ev_vectors`) in the
   retrieval loop: `[cos_val, p_norm, p_ratio, ce_agree, multi_n, src_c,
   ppm_norm, tier_w, prec_mz_norm, is_iso]`. This is exactly the evidence layout
   `CrossModalRerankerV2` expects (best_ext_cosine, matched_peaks_norm,
   peak_to_cosine_ratio, ce_agreement, multiplicity_norm, source_corroboration,
   ppm_error_norm, tier_weight, prec_mz_norm, formula_match).
2. **Those vectors are then discarded.** `final_scores` is computed as
   `dot_scores + mass_scores + direct_bonus + lib_bonus` — `ev_vectors` never
   appears again. The reranker inputs are literally computed and thrown away.
3. The spectrum embedding `z_spec` is the **mean over all spectra of the molecule**
   (`torch.mean(torch.cat(z_spec_list))`) — adduct-blind. The contrastive cosine
   `dot_scores = (sub_z_mols * z_spec).sum(-1)` is the deployed neural score.
4. The code itself states why the reranker is unused: *"the available reranker
   checkpoint is not used by this production path because its strict
   clean-benchmark transfer is inferior."* So non-use was a **measured decision**,
   not an oversight. v2.1 must therefore win on the **timsTOF ordering holdout +
   DC/D1** (design spec §2), not merely on the clean benchmark — otherwise the
   original decision stands and the flag stays off.

## Insertion (flag-gated, default OFF)

After `final_scores` is computed and before the `argsort` dedup sort:

1. **Gate**: `if self.reranker is not None and self.use_reranker_v21:` — if the
   checkpoint is missing or the flag is off, scores pass through byte-identical.
   Never let a missing checkpoint change the deployed order.
2. **Inputs**:
   - `z_spec`: reuse the existing mean embedding for step 1 (parity with v2
     training). Adduct-conditioned aggregation is a *separate* gated experiment
     (it changes the deployed `dot_scores` base, so it must not ride along
     silently with the wiring).
   - `z_mol`: **compatibility check required first** — verify that `cand_embs`
     (used for `sub_z_mols`) are the stage03 GNN outputs the reranker was trained
     on (256-D, same encoder). If they are a different embedding (e.g. the
     contrastive partner), do NOT feed them to the reranker; either run the
     MoleculeGNN over candidate graphs or retrain the reranker on the deployed
     embedding. Feeding a mismatched representation is a silent-corruption bug.
   - Morgan sim (1-D): Tanimoto to the top reference match — `top_ref_smi` is
     already computed by `search_reference_spectra`; compute the Morgan
     fingerprint similarity against it (0.0 when there is no reference hit).
   - Evidence: the existing `ev_vectors` (already computed, currently discarded).
3. **Scoring**: batch the top-N candidates by `final_scores` (N = 60, matching the
   ICEBERG contract's `top_n` that retains ~97% of full-group gain) through the
   reranker under `torch.no_grad()`. Candidates outside top-N keep their ranker
   score untouched (budget cap).
4. **Same-formula-group re-score (slot-preserving)**: group the top-N candidates
   by formula (`cand_formulas`); within each group, `score = z(final) + lam *
   z(rerank)` where `z` is per-group standardisation (mean 0 / std 1, with a
   constant-vector guard — note the repo's `_rank_norm` returns 1.0, not 0.0, for
   a constant vector; do not reuse that behaviour here, use std with a floor).
   Re-sort the top-N by the adjusted scores; slots beyond top-N unchanged.
   `lam` is tuned on the holdout **only**, never on Kaggle.
5. **Null safety**: any reranker failure (missing checkpoint, shape mismatch,
   NaN scores) must fall back to the unadjusted order for that query and be
   logged — never raise inside the submission path, and never silently emit
   all-null scores (the ICEBERG runners' failure mode: null + exit 0 looks like
   "no effect"). Assert in tests that a forced reranker failure leaves the
   ranking byte-identical.

## What must be verified before this ships

- [ ] `cand_embs` provenance = stage03 GNN outputs (or retrain on the deployed embedding).
- [ ] Trained v2.1 checkpoint exists (listwise-MRR retrain per `listwise_mrr_loss.py`)
      and its holdout listwise MRR beats the v2 checkpoint on the timsTOF ordering
      holdout, not just on the clean benchmark.
- [ ] Discrimination ceiling (§2.4b of the design spec) measured first: truth +
      actual top confusions. If the ceiling is small, do not wire.
- [ ] Promotion rule passes: DC improves, D1 does not regress, timsTOF ordering
      improves, historical-sign gate (v55 > v64, v67) passes, rescues vs damage
      reported separately.
- [ ] Flag-off run is byte-identical to the current production ranking (regression test).
- [ ] Forced-failure run is byte-identical (null-safety test).
- [ ] `lam` recorded in the experiment JSON, tuned on holdout only.

## Out of scope for this wiring (separate gated experiments)

- Adduct-conditioned spectrum aggregation (changes `z_spec` mean → changes the
  deployed neural base; needs its own gate).
- ICEBERG/GLACIER features (see design spec §5: RDKit 2025.03.6 vs 2026.03.3
  coexistence, [M+H]+/[M+Na]+ coverage only, meta.json null checks).
- Coverage re-enable (§4), edit search (§6), de-novo (§6) — never bundled into
  the same submission as this wiring.
