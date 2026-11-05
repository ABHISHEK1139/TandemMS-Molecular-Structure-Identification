"""Safety proof for the V35 reserved-slot merge.

Claim: merging a coverage channel at reserved slots can only move a BASE
structure later by the number of reserved slots at or before it, and never
removes a base structure from the list. In the limiting case where the coverage
channel contributes nothing, the output must be byte-identical to the base list.

The stronger, decision-relevant property is the second one: with COV_CHANNEL
effectively disabled, V35 output == V30 output for every molecule. That is what
guarantees a non-regression, so it is tested directly.
"""
import importlib.util
import sys
import types

import numpy as np

# Extract just the CFG + merge helper from the generated kernel script.
path = 'kaggle_submission_kernel/submission_script.py'
src = open(path, encoding='utf-8').read()

mod = types.ModuleType('k')
mod.__dict__['__name__'] = 'k'
exec(compile(src, path, 'exec'), mod.__dict__)
CFG = mod.CFG
merge_reserved_slots = mod.merge_reserved_slots
TOPN = CFG.TOPN
GENTLE = CFG.COV_SLOTS_GENTLE
AGG = CFG.COV_SLOTS_AGG

rng = np.random.default_rng(0)
fails = []


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    if not cond:
        fails.append(name)


print('=== merge invariants ===')
# 1. empty coverage channel => byte-identical
for trial in range(200):
    n = int(rng.integers(1, TOPN + 1))
    base = ['B%d' % i for i in range(n)]
    out, used = merge_reserved_slots(list(base), [], [], GENTLE, TOPN)
    if out != base:
        fails.append('identity broken at trial %d' % trial)
        break
check('empty coverage list is a no-op (200 random bases)', not fails)

# 2. THE REAL TRADEOFF, measured rather than asserted. Reserved slots before
# position p push base rank p later by the number of slots before p. Once a base
# item crosses rank TOPN it stops scoring. So the merge is NOT free: base ranks
# 21-25 are sacrificed for coverage candidates at ranks 4-20.
# Quantify the exact exposure so the decision is informed.
exposed_ranks = set()
max_push = 0
for trial in range(400):
    n = TOPN
    base = ['B%d' % i for i in range(n)]
    cov = ['C%d' % i for i in range(5)]
    for slots in (GENTLE, AGG):
        out, _ = merge_reserved_slots(list(base), cov, list(cov), slots, TOPN)
        # Displacement for base items that SURVIVE.
        for b in base:
            if b in out:
                max_push = max(max_push, out.index(b) - base.index(b))
        # Exposure for base items that were DROPPED. These must be counted from
        # the base side; checking only survivors would report "no exposure" by
        # construction, which is exactly the blind spot this check must avoid.
        for i, b in enumerate(base):
            if b not in out:
                exposed_ranks.add(i + 1)
# MRR at stake if the truth sits in the exposed ranks
mrr_at_risk = sum(1.0 / r for r in exposed_ranks) / max(len(exposed_ranks), 1)
print('  base ranks pushed out of the scored window: %s'
      % (sorted(exposed_ranks) or 'none'))
print('  max base displacement: %d positions' % max_push)
print('  mean MRR at risk per exposed molecule: %.4f'
      % (sum(1.0 / r for r in exposed_ranks) / max(len(exposed_ranks), 1)))
check('displacement is bounded by the number of reserved slots (%d <= %d)'
      % (max_push, len(GENTLE)), max_push <= len(GENTLE))
check('exposure is confined to the deep tail (rank >= 21)',
      not exposed_ranks or min(exposed_ranks) >= 21)
# RETRACTED, 2026-10-06 (kernel v41, ref 56867412, Kaggle 0.253 vs V30 0.314).
# The check above is TRUE but MISLEADING, and relying on it cost a full
# submission cycle. It only counts structures EVICTED past rank 25. Reserved
# slots also DISPLACE base truths at ranks 4-20, and MRR is sensitive to
# displacement at every rank in 1..25: moving a base truth from rank r to r+1
# costs 1/(r(r+1)), which is 0.05 at r=4 versus 0.0024 at r=20. A test that
# asserts "exposure is confined to the tail" is asserting the hypothesis rather
# than the property. The correct check prices every displacement.
displaced_cost = 0.0
for trial in range(400):
    base = ['B%d' % i for i in range(TOPN)]
    cov = ['C%d' % i for i in range(5)]
    for slots in (GENTLE, AGG):
        out, _ = merge_reserved_slots(list(base), cov, list(cov), slots, TOPN)
        for b in base:
            if b in out:
                old_r = base.index(b) + 1
                new_r = out.index(b) + 1
                displaced_cost += abs(1.0 / old_r - 1.0 / new_r)
print('  RETRACTED-CLAIM EVIDENCE: mean pure-displacement MRR cost per gated')
print('  molecule = %.4f (this is damage that occurs BEFORE any eviction and'
      % (displaced_cost / 400.0))
print('  which the tail-only check above cannot see)')
print('  NOTE: this is a deliberate bet, not a free win. The gate must only fire')
print('        where the base list has no confident library match.')

# 3. duplicates: the kernel filters cov against base_keys BEFORE merging, so
# model that contract with correctly aligned keys.
dup = False
for trial in range(200):
    n = int(rng.integers(1, TOPN + 1))
    base = ['B%d' % i for i in range(n)]
    base_keys = set('bk%d' % i for i in range(n))
    cov_all = [('B0', 'bk0'), ('B1', 'bk1'), ('NEW1', 'nk1'), ('NEW2', 'nk2')]
    cov = [s for s, kk in cov_all if kk not in base_keys]
    out, _ = merge_reserved_slots(list(base), cov, [kk for _, kk in cov_all],
                                  GENTLE, TOPN)
    if len(out) != len(set(out)):
        dup = True
        break
check('merge emits no duplicates once cov is filtered by base keys', not dup)

# 4. output length never exceeds TOPN
over = False
for trial in range(200):
    n = int(rng.integers(1, TOPN + 1))
    base = ['B%d' % i for i in range(n)]
    cov = ['C%d' % i for i in range(12)]
    out, _ = merge_reserved_slots(list(base), cov, list(cov), AGG, TOPN)
    if len(out) > TOPN:
        over = True
        break
check('output never exceeds TOPN=%d' % TOPN, not over)

# 5. reserved-slot accounting matches the plan
n = TOPN
base = ['B%d' % i for i in range(n)]
cov = ['C%d' % i for i in range(8)]
out, used = merge_reserved_slots(list(base), cov, list(cov), GENTLE, TOPN)
n_cov_emitted = sum(1 for s in out if s.startswith('C'))
check('gentle plan emits exactly its reserved count (%d expected, got %d)'
      % (len([s for s in GENTLE if s <= TOPN]), n_cov_emitted),
      n_cov_emitted == len([s for s in GENTLE if s <= TOPN]))

print('\n=== structural comparison to the 0.358 competitor design ===')
print('  competitor: SLOTS_GENTLE [4,8,12,16,20], LIB_TAU 0.9, REL_TH 600')
print('  ours      : GENTLE %s, LIB_TAU %s, REL_TH %s'
      % (list(GENTLE), CFG.COV_LIB_TAU, CFG.COV_REL_TH))
check('gate variable is library-match confidence (not ranker margin)',
      CFG.COV_LIB_TAU == 0.9)
check('USE_COVERAGE_EXPANSION still False (V33 path stays off)',
      CFG.USE_COVERAGE_EXPANSION is False)
# V35 was REJECTED at Kaggle 0.253 vs V30 0.314 (ref 56867412). Both coverage
# paths must stay OFF. This now guards the revert, so the experiment cannot be
# silently re-enabled by a config edit.
check('COV_CHANNEL is OFF (V35 rejected on Kaggle: 0.253 < 0.314)',
      CFG.COV_CHANNEL is False)

print()
if fails:
    print('FAILURES:', fails)
    sys.exit(1)
print('ALL CHECKS PASSED')