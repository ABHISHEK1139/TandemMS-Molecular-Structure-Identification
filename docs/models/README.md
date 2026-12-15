# Top Models Ranked Strictly by Private & Public LB Scores — Index

This directory documents our **Top 5 Private Leaderboard Models**, key **Public Leaderboard Frontier & Virtual-NP Milestones**, the two **pre-deadline CPU frontier submissions** (`v168` and `v169`), and all `169` iterations organized strictly by verified **Private LB (primary) and Public LB (secondary)** scores ([`all_kaggle_submissions_scored_20261215.json`](../validation/all_kaggle_submissions_scored_20261215.json)).

---

## Ranked Summary Table (Sorted by Private LB -> Public LB)

| Rank | Model Version (Full Guide) | Score-Sorted Kernel Path | Private LB | Public LB | Kaggle Ref | Builder Script |
|---:|---|---|---:|---:|---|---|
| **#1** | [**`v164` Iter17 Swap D2 + `Ens52`**](01_v164_iter17_swap_d2_ens52.md) | [`01_.../kaggle_v164_kernel`](../../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v164_kernel/casmi26-v164-iter17-swap-d2-ens52.ipynb) | **`0.391`** | `0.521` | `59887635` | [`build_v164_kernel.py`](../../scripts/build_v164_kernel.py) |
| **#2** | [**`v163` Iter17 Swap D2 Cal**](02_v163_iter17_swap_d2_cal.md) | [`01_.../kaggle_v163_kernel`](../../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v163_kernel/casmi26-v163-iter17-swap-d2-cal.ipynb) | **`0.371`** | **`0.532`** | `59886566` | [`build_v163_kernel.py`](../../scripts/build_v163_kernel.py) |
| **#3** | [**`v162` Iter17 Control (12-Arch)**](03_v162_iter17_control.md) | [`01_.../kaggle_v162_kernel`](../../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v162_kernel/casmi26-v162-iter17-control.ipynb) | **`0.370`** | **`0.532`** | `59848555` | [`build_iter17_kernel.py`](../../scripts/build_iter17_kernel.py) |
| **#4** | [**`v126–v134` `APRIOR + UNIQ 1.1 + E270` Zenith**](08_v126_to_v134_aprior_uniq_zenith.md) | [`02_.../kaggle_v134_kernel` (`9` kernels)](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel/casmi26-apex-sota-v134-aprior-uniq-smax040.ipynb) | **`0.368`** | `0.499`/`0.498` | `58775134` | [`build_v131_to_v135_suite.py`](../../scripts/build_v131_to_v135_suite.py) |
| **#5** | [**`v123–v125` `FR 3–25` + `20 Anchors` + `UNIQ`**](09_v123_to_v125_fr325_anchors.md) | [`02_.../kaggle_v125_kernel` (`3` kernels)](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel/casmi26-apex-sota-v125-grand-sota-zenith.ipynb) | **`0.367`** | `0.492` | `58591145` | [`build_v122_to_v125_suite.py`](../../scripts/build_v122_to_v125_suite.py) |
| **#6 (Pub #2)** | [**`v156` / `v158` Frontier Replay (`V66AG+AN2+STRAT`)**](04_v156_frontier_replay.md) | [`03_.../kaggle_v156_kernel`](../../kernels/03_frontier_private_0.360_to_0.364/kaggle_v156_kernel/casmi26-v156-frontier-524-replay.ipynb) | **`0.364`** | `0.524` | `59421298`/`59604345` | [`build_sota_submission_kernel.py`](../../scripts/build_sota_submission_kernel.py) |
| **Pub Milestone** | [**`v153` / `v154` 47.7M Virtual NP + `TrainRet`/`RR8`**](05_v153_v154_virtual_np_anchor.md) | [`04_.../kaggle_v153`](../../kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel/casmi26-sota-v153-trainret-mp4-monotonic.ipynb) / [`v154`](../../kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel/casmi26-sota-v154-rr8-lock1-alpha050.ipynb) | **`0.358`** | `0.509`/`0.508` | `59316032`/`59316475` | [`build_v151_to_v155_suite.py`](../../scripts/build_v151_to_v155_suite.py) |
| **CPU Frontier** | [**`v169` (`0.346`/`0.466`) & `v168` (`PENDING`)**](06_v168_v169_pending_cpu_frontier.md) | [`05_.../v169`](../../kernels/05_baseline_private_0.290_to_0.354/kaggle_v169_cpu_bounded_kernel/casmi26-v169-choice79-cpu.ipynb) / [`07_.../v168`](../../kernels/07_pending_and_unsubmitted/kaggle_v168_strict_cpu_kernel/casmi26-v168-sett79-strict-cpu.ipynb) | `0.346` / `PENDING` | `0.466` / `PENDING` | `59885817`/`59890162` | [`build_choice79_cpu.py`](../../scripts/build_choice79_cpu.py), [`build_v165_strict_rescue_kernel.py`](../../scripts/build_v165_strict_rescue_kernel.py) |
| **All `165` Kernels** | [**Complete `v1–v169` Catalog & Score Tiers**](07_complete_v1_to_v169_campaign_catalog.md) | [**`kernels/README.md` (`7` Score Tiers)**](../../kernels/README.md) | `0.083 -> 0.391` | `0.099 -> 0.532` | `189` submissions | [`docs/validation/`](../validation/) |

---

## Key Progression Narrative Across the Top Private Leaderboard

1. **`v123–v125` (#5, `0.367` Private / `0.492` Public):** Unified `20 Train Anchors`, `FR 3-25` fragment re-ranking, `UNIQ` dispute resolution, and `Calibrated MEGx` while strictly locking ranks `1..2`.
2. **`v126–v134` (#4, `0.368` Private / `0.499` Public):** Added tuned `APRIOR (lambda=0.70)`, `UNIQ 1.1`, and `E270 s_max` Rank-2 timsTOF promotion across `9` consistently high-generalizing submissions.
3. **`v156` / `v158` (#6 Private / #2 Distinct Public, `0.364` Private / `0.524` Public):** Forked `V66AG` + formula consensus + `AN2` + `STRAT` weak revert (`+0.015` Public over `v153`).
4. **`v162` (#3, `0.370` Private / Tied #1 Public `0.532`):** Unified `12` neural + `e160` scorers on ranks `2..25` with `KEEP1=True`.
5. **`v163` (#2, `0.371` Private / Tied #1 Public `0.532`):** Fixed `C2a` in-place swap bug and integrated `DreamsFP D2` (`w=0.15`, `alpha_jn=0.65`).
6. **`v164` (#1, `0.391` Private / `0.521` Public):** Replaced manual linear/RRF weights with the zero-`d_max` `Ens52MetaRanker` (`0.35` Rank-1 margin), achieving **`+0.021` Private LB jump** over control.

For full score-sorted listings of all `165` kernel folders and `189` Kaggle submissions, see [`kernels/README.md`](../../kernels/README.md).
