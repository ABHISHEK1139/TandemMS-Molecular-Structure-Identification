# Late CPU Frontier Candidates — `v168` SetT79 Strict Rescue (`TIMEOUT`) & `v169` Choice79 CPU (`0.346` / `0.466`)

- **`v168` SetT79 Strict Rescue CPU:** `abhishek6545/casmi26-v168-sett79-strict-cpu` (`version 4`, CPU, `ref 59890162`, submitted `2026-12-14 22:48:06 UTC` — **`COMPLETE / TIMEOUT`**: exceeded Kaggle hidden-dataset CPU runtime limit; kept in [`07_pending_and_unsubmitted/`](../../kernels/07_pending_and_unsubmitted/kaggle_v168_strict_cpu_kernel/))
- **`v169` Choice79 CPU:** `abhishek6545/casmi26-v169-choice79-cpu` (`version 2`, CPU, `ref 59885817`, submitted `2026-12-14 20:07:49 UTC` — **`COMPLETE`: `0.346` Private / `0.466` Public**, validating documented CPU-budget / source-transfer risks relative to **`v164`'s `0.391` Private**)
- **Builder & Port Scripts:** [`scripts/build_v165_strict_rescue_kernel.py`](../../scripts/build_v165_strict_rescue_kernel.py), [`scripts/build_choice79_cpu.py`](../../scripts/build_choice79_cpu.py), [`scripts/build_cpu_ports_v164_v165_v168.py`](../../scripts/build_cpu_ports_v164_v165_v168.py)
- **Verification & Offline Receipts:** [`docs/validation/v168_strict_rescue_20261214T192734Z.json`](../validation/v168_strict_rescue_20261214T192734Z.json), [`docs/validation/v168_submission_20261214.json`](../validation/v168_submission_20261214.json), [`docs/validation/v169_offline_lock_20261214.json`](../validation/v169_offline_lock_20261214.json), [`docs/validation/v169_cpu_verified_20261214T201102Z.json`](../validation/v169_cpu_verified_20261214T201102Z.json)

---

## 1. Executive Context & CPU Deployment Engineering

Both `v168` and `v169` target the deepest unsolved bottleneck after `v164` (`0.391` Private): **Rank-1 first-choice swaps across differential isomer spectra (`Choice79` / `SetT79`)** and **unanimous external-pool rescue for Class-3 molecules absent from base retrieval (`v168_strict`)**.

When Kaggle weekly GPU quota reached `19,269 / 21,600s` (`~38.8 min` left vs `~47.6 min` per full GPU commit), both notebooks were cleanly ported to **verified CPU-bounded kernels**:
- Patched exact CPU Cells `[0, 5, 6, 8, 35]` (thread pools, PyTorch device fallback `map_location='cpu'`, nested preflight checks, and bounded `ICEBERG/GLACIER` schedules) while locking every learned checkpoint weight and scoring equation identically to GPU.
- Both commits completed cleanly on visible smoke well before `23:59:00 UTC` (`v169` at `20:07:49 UTC`; `v168` at `22:48:06 UTC`) and entered Kaggle evaluation (`v169` finished at `0.346` Private / `0.466` Public, while `v168` finished in Kaggle's Dec 15 sweep as **`SubmissionStatus.COMPLETE` with runtime timeout**: `"Your submission notebook exceeded the allowed runtime"` on the larger hidden CPU test set).

---

## 2. Candidate A — `v168` SetT79 Strict Rescue (`ref 59890162`)

### Problem Solved: External Coverage Gaps Without Pool Dilution
All rankers in `#1–#5` fail (`MRR = 0`) if the true structure is missing from retrieved pools. Prior naive expansions (`v33`, `v167 broad`) diluted isomer lists with decoys. `v168` adds **a strictly isolated unanimous external rescue channel** atop `SetT79 / D2-E1` + `Ens52`.

### Architecture (`scripts/build_v165_strict_rescue_kernel.py` + `build_cpu_ports_v164_v165_v168.py`)
1. **Parent Multi-Tier Ordering Model (`SetT79` + `Ens52`):** Combines `abhishek6545/casmi26-meta-ranker-v165` and `abhishek6545/casmi26-meta-ranker-v167` identity-held-out rankers with `DreamsFP D2`.
2. **External Candidate Generators:** Queries **`Spec2Mol-NP`** (`abhishek6545/casmi26-spec2mol-np`) and curated external natural product structures (`abhishek6545/casmi26-coverage-pubchemlite`) independently of the base ranker.
3. **Unanimous 3-Channel Strict Policy (`strict_only = True`):**
   - **`max_add = 1`:** Inserts at most ONE external candidate per molecule.
   - **Unanimous Agreement:** Requires simultaneous agreement across `Spec2Mol` (`s2m_ok`), `Class3` (`c3_ok`), and external rescue verification (`ext_rescue_ok`).
   - **High Confidence Margin (`margin >= 0.30`):** Promotes ONLY when unanimous external evidence beats the strongest existing base candidate by `>= 0.30`.
   - **C2a & Library Protection:** `locked_leaders_preserved = True`; `C2a` locked leaders remain completely shielded.

### Local Verification (`docs/validation/v168_strict_rescue_20261214T192734Z.json`)
- **612-Identity Frozen OOF Replay (`1,836` rows across DC/D1/D2):**
  - **DC (`612`):** MRR@25 **`0.415840 -> 0.482833`** (**`+0.066993`**, `95% CI [+0.04739, +0.08824]`), candidate coverage **`0.4902 -> 0.5572`**, **`41` Rank-1 rescues / `0` Rank-1 damage**.
  - **D1 (`612`) & D2 (`612`):** `0.904812 -> 0.904812` and `0.850128 -> 0.850128` (`0` regressions, `0` damage).
- **Independent Spec2Mol-Unexposed Catalogue Slice (`n = 386`):** `+0.009931` MRR (`0.670397 -> 0.680328`, `4` rescues / `0` damage); identity-stable (`n = 361`) `+0.007849` (`3` rescues / `0` damage).
- **Remote Commit Verification (`v4`, `casmi26-v168-sett79-strict-cpu.log`):**
  - Elapsed `6,949.28s` (`~115.8 min`); `submission.csv` `400` rows (`388` singleton + `12` × 25, `0` nulls, `sha256=ba1e192c...`).
  - Self-test JSON flags: `all_eight_self_ok=True`, `d2_ok=True`, `meta_ranker_ok=True`, `s2m_ok=True`, `c3_ok=True`, `ext_rescue_ok=True`, `c2a_fired_shielded=0`.

---

## 3. Candidate B — `v169` Choice79 CPU (`ref 59885817`)

### Architecture (`src/inference/choice79.py`, `scripts/build_choice79_cpu.py`)
1. **D2-Disjoint Training Protocol (`285` Queries):** Excludes all `125` `DreamsFP` reserved molecules plus Murcko-scaffold, molecular formula, and candidate-identity overlaps across all three tiers (`max_abs_diff <= 4.18e-7` vs frozen export).
2. **Differential First-Choice Ensemble (`2× LightGBM + LogReg + MLP + 5× SetTransformers`):**
   - Operates symmetrically across the entire competing set (`SetTransformer` self-attention) rather than pointwise, using energy-grouped spectra (`763/1413` measured CE values restored), differential fingerprints relative to rank 1, 8 upstream models, 4 `e160` scorers, and polarity-merged `DreamsFP`.
   - Can promote Rank-1 swaps **both within and across formulas** whenever `cosine < 0.80`, leaving all `12` `C2a` decisions untouched.
3. **Deterministic CPU Forward Planner (`6,876.94s` Commit Log):**
   - Caps retrieval forward calls (`ICEBERG 5,400s / 2,600` calls; `GLACIER 4,000s / 13,000` calls) and late same-formula fusion (`1,500s` per model), preserving ≥1–16 scored candidates on every covered molecule.

### Local Verification (`docs/validation/v169_offline_lock_20261214.json` & `CASMI_20261214.md`)
- **612-Identity 5-Fold Scaffold CV:** `DC +0.02984` (`[.01715, .04435]`), `D1 +0.04100`, `D2 +0.05047` (`39/14/3/0/4` D2 rescues / `11` losses).
- **125 Reserved NP Identities (`CPU Replay`):** `DC .41498 -> .47099 (+0.05601)`, `D1 .91218 -> .93746 (+0.02528)`, `D2 .68494 -> .79009 (+0.10515)`.
- **Source Transfer Caution:** Masaryk -> Enveda NP gained `+0.06050 D2`, while Enveda -> Masaryk measured `-0.00270 D2` (`[-0.0209, +0.0145]`).

---

## 4. Exact Reproduction & Known Limitations

```powershell
# 1. Build v168 Strict Rescue & CPU-bounded ports (v164/v165/v168)
python scripts/build_v165_strict_rescue_kernel.py
python scripts/build_cpu_ports_v164_v165_v168.py

# 2. Build v169 Choice79 CPU bounded bundle
python scripts/build_choice79_cpu.py

# 3. Verify Choice79, Strict Rescue, and live CPU port execution
python -m pytest -q -p no:cacheprovider tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_choice79.py
```

- **Queue/CPU Runtime Risk:** Confirmed by Dec 15 final evaluation: because full hidden-test evaluation runs far more non-placeholder molecules than the `12` visible smoke rows, **`v168` CPU rerun timed out (`ref 59890162`)** whereas GPU-hosted **`v164` (`0.391` Private)** and CPU-bounded `v169` (`0.346` Private / `0.466` Public) completed cleanly.
- **Synthetic DC Deletion Caveat:** `v168`'s `+0.067` `DC` jump measures truth recovery on synthetically deleted pool rows (`312 -> 271` absent) rather than guaranteed unseen hidden pool missingness.

---

## 5. Detailed CPU Port Verification & Safety Engineering (`build_cpu_ports_v164_v165_v168.py`)

Deploying GPU-designed multi-model notebooks onto Kaggle CPU sessions without silent quick-saves or OOM crashes required explicit verification protocols:
1. **Targeted Minimal Cell Patching (`CPU_PATCH_CELLS = (0, 5, 6, 8, 35)`):**
   - Instead of rewriting inference code globally, `build_cpu_ports_v164_v165_v168.py` transplants the five verified runtime/device setup cells from `v169` CPU onto `v164`, `v165`, and `v168_strict`, preserving Cells `38` (`C2a`) and `39` (`meta-ranker / strict rescue`) bit-for-bit identically (`is_private=True`, `enable_gpu=False`, `enable_internet=False`).
2. **Pre-Submission Anti-Quick-Save Gate (`tests/test_cpu_ports_v164_v165_v168.py`):**
   - Earlier CPU push `v165 v2` and `v164_cpu v2` exited in `11–13s` with `available_count = 0` (`outputs_per_cell = [0..0]`), proving Kaggle `status == COMPLETE` alone cannot be trusted.
   - Both `v169 v2` and `v168_strict_cpu v4` passed strict artifact & log verification **before** submission:
     - Verified `submission.csv` (`400` rows: `388` singleton + `12` × 25, zero nulls)
     - Verified `casmi26-v168-sett79-strict-cpu.log` (`6,949.28s`, `device='cpu'`, `all_eight_self_ok=True`, `d2_ok=True`, `meta_ranker_ok=True`, `s2m_ok=True`, `c3_ok=True`, `ext_rescue_ok=True`, zero tracebacks)
     - Verified `v169` CPU commit log (`6,876.94s`, `dream_spectra=15`, `merged=6`, `all_eight_self_ok=True`).
3. **Why Both Remain Valuable Future Assets:** Even with **`v168` hitting Kaggle's hidden-test CPU timeout** and `v169` scoring `0.346` Private / `0.466` Public under tight CPU budgets, their builder scripts, SetTransformer/strict-rescue weights, unanimous `margin >= 0.30` gate, and CPU-bounded forward planners represent our strongest ready blueprints (when run on GPU) for **Class-3 de-novo rescue** (`v168`) and **differential first-choice isomer stacking** (`v169`).

