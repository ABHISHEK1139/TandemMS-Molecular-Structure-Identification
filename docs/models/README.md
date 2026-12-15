# Top 5 Best Models & Frontier Releases — Index

This directory documents each of our **Top 5 Best Scored Models** on the Kaggle CASMI 2026 Private Leaderboard (`enveda-CASMI26-molecule-id-mass-spectra`), plus our two **pre-deadline CPU frontier submissions** (`v168` and `v169`), in full ~120–160 line standalone technical guides so every architecture choice, hyperparameter, local validation gate, Kaggle submission receipt, and reproduction command can be explained directly.

---

## Ranked Summary Table

| Rank | Guide | Version & Name | Private LB | Public LB | Kaggle Ref | Builder Script |
|---:|---|---|---:|---:|---|---|
| **#1** | [01_v164_iter17_swap_d2_ens52.md](01_v164_iter17_swap_d2_ens52.md) | **`v164`** Iter17 Swap D2 + Ens52 Meta-Ranker | **`0.391`** | `0.521` | `59887635` | [`scripts/build_v164_kernel.py`](../../scripts/build_v164_kernel.py) |
| **#2** | [02_v163_iter17_swap_d2_cal.md](02_v163_iter17_swap_d2_cal.md) | **`v163`** Iter17 Swap D2 Calibrated | **`0.371`** | **`0.532`** | `59886566` | [`scripts/build_v163_kernel.py`](../../scripts/build_v163_kernel.py) |
| **#3** | [03_v162_iter17_control.md](03_v162_iter17_control.md) | **`v162`** Iter17 Control (12-Arch Ensemble) | **`0.370`** | **`0.532`** | `59848555` | [`scripts/build_iter17_kernel.py`](../../scripts/build_iter17_kernel.py) |
| **#4** | [04_v156_frontier_replay.md](04_v156_frontier_replay.md) | **`v156`** Frontier Replay Champion (`V66AG+AN2+ICE/GL+STRAT`) | **`0.364`** | `0.524` | `59421298` / `59421303` | [`scripts/build_sota_submission_kernel.py`](../../scripts/build_sota_submission_kernel.py) |
| **#5** | [05_v153_v154_virtual_np_anchor.md](05_v153_v154_virtual_np_anchor.md) | **`v153` / `v154`** 47.7M Virtual NP + `TrainRet` / `RR8` | **`0.358`** | `0.509` / `0.508` | `59316032` / `59316475` | [`scripts/build_v151_to_v155_suite.py`](../../scripts/build_v151_to_v155_suite.py) |
| **Frontier** | [06_v168_v169_pending_cpu_frontier.md](06_v168_v169_pending_cpu_frontier.md) | **`v168`** SetT79 (`PENDING`) & **`v169`** Choice79 (`COMPLETE`) | `PENDING` / `0.346` | `PENDING` / `0.466` | `59890162` / `59885817` | [`scripts/build_v165_strict_rescue_kernel.py`](../../scripts/build_v165_strict_rescue_kernel.py), [`scripts/build_choice79_cpu.py`](../../scripts/build_choice79_cpu.py) |
| **All `v1–v169`** | [07_complete_v1_to_v169_campaign_catalog.md](07_complete_v1_to_v169_campaign_catalog.md) | **Complete Catalog:** all `158` history kernels, `v160–v161` MIST, `v165–v167` Swarm & `245` receipts | `0.119 -> 0.391` | `0.119 -> 0.532` | `169` versions | [`kernels/history/`](../../kernels/history/) & [`docs/validation/`](../validation/) |

---

## Key Progression Narrative Across the Top 5

1. **`v153` / `v154` (#5, `0.358` Private / `0.509` Public):** Established the clean physics + 47.7M 1-step Virtual NP + `E180X 1.1` synthetic demotion backbone and proved via isolated ablations (`v151`–`v155`) that the old additive stack had saturated.
2. **`v156` (#4, `0.364` Private / `0.524` Public):** Switched lineage cleanly to `V66AG` + formula consensus + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` weak-group revert (`+0.015` Public, `+0.006` Private over `v153`).
3. **`v162` (#3, `0.370` Private / `0.532` Public):** Added the pinned 12-model ranks 2–25 ensemble (`8` neural architectures + `4` `e160` scorers) with `KEEP1=True` (`+0.008` Public, `+0.006` Private over `v156`).
4. **`v163` (#2, `0.371` Private / `0.532` Public):** Fixed the `C2a` move-to-front displacement bug to true in-place swap and added `DreamsFP D2` (`tan+cos`, `w_d2=0.15`) + recalibrated `alpha_jn=0.65, w_log=0.45`.
5. **`v164` (#1, `0.391` Private / `0.521` Public):** Replaced the manual rank 2–25 linear/RRF formula with `Ens52MetaRanker` trained without `d_max` memorization and with a `0.35` rank-1 safety margin, turning Public `0.521` into our highest unseen **Private LB jump (`+0.021` over control)**.

For deep technical explanations of the shared cross-model components (adduct calibration, 8 neural scorers, `ICEBERG/GLACIER`, validation gates, and rejected experiments), see [`docs/techniques/`](../techniques/README.md).
