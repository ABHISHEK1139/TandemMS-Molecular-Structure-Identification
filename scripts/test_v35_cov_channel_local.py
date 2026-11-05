"""Local end-to-end check of the V35 coverage channel against the packaged kernel.

The remote run exposed a NameError that only appeared at execution time, which
cost a full kernel cycle. This exercises coverage_channel_lists() directly with a
real FPNet logit vector and a real curated pool, and asserts that it returns
structures -- so a silently-null channel is caught in seconds locally.

Uses a real molecule from the holdout whose truth is absent from the base pool
but present in the curated source: exactly the case the channel exists to serve.
"""
import collections
import json
import types

import numpy as np
import pandas as pd

path = 'kaggle_submission_kernel/submission_script.py'
mod = types.ModuleType('k')
exec(compile(open(path, encoding='utf-8').read(), path, 'exec'), mod.__dict__)
CFG = mod.CFG
cov_fn = mod.coverage_channel_lists
merge_fn = mod.merge_reserved_slots
CandidatePool = mod.CandidatePool

print('COV_CHANNEL:', CFG.COV_CHANNEL, '| COV_PPM:', CFG.COV_PPM,
      '| USE_COVERAGE_EXPANSION:', CFG.USE_COVERAGE_EXPANSION)

recs = [json.loads(l) for l in
        open('artifacts/np_holdout/np_holdout_records_BASELINE.jsonl')]
d4 = [r for r in recs if r['tier'] == 'D4'][:25]

cur = pd.read_parquet('artifacts/coverage/pubchemlite_curated.parquet')
pool_keys = set(pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                                columns=['inchikey14'])['inchikey14'].astype(str))

PROTON = 1.00727646677
SODIUM = 22.989218

mass_by_formula = collections.defaultdict(list)
smi_by_formula = collections.defaultdict(list)
key_by_formula = collections.defaultdict(list)
for k, f, s, m in zip(cur['inchikey14'].astype(str),
                      cur['molecular_formula'].astype(str),
                      cur['canonical_smiles'].astype(str),
                      cur['exact_mass'].astype(np.float64)):
    if k in pool_keys:
        continue
    mass_by_formula[f].append(m)
    smi_by_formula[f].append(s)
    key_by_formula[f].append(k)

# Synthetic FPNet logits: a random but FIXED direction, so scores are
# deterministic. This test verifies plumbing and candidate supply, not ranking
# quality -- ranking quality needs the trained model and is what the kernel run
# measures.
rng = np.random.default_rng(7)

served = 0
hit = 0
empty = 0
fail = 0
supply = []
group_sizes = []
for r in d4:
    f = r.get('formula')
    k = r['key14']
    if not f or f not in mass_by_formula:
        continue
    mm = np.asarray(mass_by_formula[f], np.float64)
    ss = list(smi_by_formula[f])
    kk = list(key_by_formula[f])
    cp = CandidatePool.__new__(CandidatePool)
    cp.mass = np.sort(mm)
    cp.keys = np.asarray(kk, dtype=object)
    cp.smiles = np.asarray(ss, dtype=object)
    # CandidatePool.fps() unpacks packed bytes to nbits, so the packed array
    # width must be nbits/8. Use the kernel's real nbits so the logits
    # dimension matches exactly, as it does in the deployed run.
    nbits = CFG.NBITS if hasattr(CFG, 'NBITS') else 2048
    cp.nbits = nbits
    cp._fp = np.zeros((len(ss), nbits // 8), dtype=np.uint8)
    cp.fps = lambda idx: np.unpackbits(np.asarray(cp._fp[idx]), axis=1)[:, :nbits]

    logits = rng.standard_normal(nbits).astype(np.float32)
    try:
        smis, keys, top = cov_fn(cp, float(np.median(mm)), logits, base_keys=set())
    except Exception as exc:
        fail += 1
        print('  FAIL %s: %r' % (k, exc))
        continue
    if not smis:
        empty += 1
        continue
    served += 1
    if any(x == k for x in keys):
        hit += 1
    base = ['B%d' % i for i in range(25)]
    merged, used = merge_fn(list(base), smis, keys, CFG.COV_SLOTS_GENTLE, CFG.TOPN)
    assert len(merged) == CFG.TOPN, len(merged)
    assert used == min(len(smis), len(CFG.COV_SLOTS_GENTLE)), (used, len(smis))
    supply.append(len(smis))
    group_sizes.append(len(mass_by_formula[f]))

print('\n=== LOCAL COVERAGE-CHANNEL PLUMBING CHECK ===')
print('molecules attempted : %d' % len(d4))
print('exceptions          : %d' % fail)
print('served with output  : %d' % served)
print('empty (no window)   : %d' % empty)
print('truth among served  : %d  (random logits: ranking not tested)' % hit)
assert fail == 0, 'coverage_channel_lists raised'
assert served > 0, 'channel returned nothing -- it would no-op silently'
if supply:
    print('\ncandidate supply per molecule (curated group EXCLUDING base pool):')
    print('  median %d  mean %.1f  max %d'
          % (np.median(supply), np.mean(supply), max(supply)))
    solo = sum(1 for x in supply if x == 1)
    print('  molecules with exactly 1 candidate: %d/%d' % (solo, len(supply)))
    print('  -> when supply is 1 the channel is a coin flip unless that single')
    print('     candidate is the truth; this LOWERS the earlier 17.4%% break-even')
    print('     assumption and must be reflected in the expected value.')
print('\nPASS: channel returns candidates and merge is well-formed.')
print('NOTE: ranking quality is NOT tested here (random logits, no torch models).')
print('      The kernel run measures that.')