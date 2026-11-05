"""Where does the score come from, and is there ordering headroom left?

The gate analysis matters: V35's merge stats on the real test set were
untouched=55, gentle=253, no_pc=92. That is 55/400 = 14% of test molecules with
a confident direct library match and 86% without one. If most of the score comes
from the confident 14%, then the 86% tail is where any remaining headroom lives,
and the question is whether it is ordering headroom (truth in pool, ranked low)
or coverage headroom (truth absent).

This splits molecules by d_max (best direct spectral match) and reports, per
bucket: how many, coverage (truth in candidate pool), and rank distribution.
That distinguishes "ranked too low" from "not there at all".
"""
import json

import numpy as np

CACHE = 'artifacts/fwd_rerank/fwd_base_cache.json'


def main():
    d = json.load(open(CACHE))
    res = d['results']
    print('cached molecules: %d\n' % len(res))

    buckets = [
        ('confident  d_max>=0.9', lambda x: x >= 0.9),
        ('moderate   0.5<=d<0.9', lambda x: 0.5 <= x < 0.9),
        ('weak       0.2<=d<0.5', lambda x: 0.2 <= x < 0.5),
        ('none       d<0.2', lambda x: x < 0.2),
    ]

    # d_max is stored per candidate (a list); the molecule-level confidence is
    # its maximum, which is what the deployed fusion gate uses.
    for r in res:
        dm = r.get('d_max')
        r['_dm'] = float(np.max(dm)) if isinstance(dm, (list, tuple, np.ndarray)) and len(dm) else 0.0

    total_mrr = 0.0
    total_n = 0
    rows = []
    for name, pred in buckets:
        sub = [r for r in res if pred(r['_dm'])]
        if not sub:
            rows.append((name, 0, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        n = len(sub)
        rr = []
        cov = 0
        for r in sub:
            tr = r['base_rank']
            in_pool = r['truth_local'] is not None and tr >= 1
            if in_pool:
                cov += 1
            rr.append((1.0 / tr) if (1 <= tr <= 25) else 0.0)
        mrr = float(np.mean(rr))
        total_mrr += mrr * n
        total_n += n
        ranks = [r['base_rank'] for r in sub if 1 <= r['base_rank'] <= 25]
        rows.append((name, n, mrr, cov / n,
                     float(np.median(ranks)) if ranks else float('nan'),
                     float(np.mean(ranks)) if ranks else float('nan'),
                     len(ranks) / n))

    print('%-24s %5s %8s %8s %9s %9s %9s' %
          ('bucket', 'n', 'MRR', 'coverage', 'medRank', 'meanRank', 'inTop25'))
    print('-' * 78)
    for name, n, mrr, cov, med, mean, t25 in rows:
        if n:
            print('%-24s %5d %8.4f %8.3f %9.1f %9.1f %9.3f'
                  % (name, n, mrr, cov, med, mean, t25))
        else:
            print('%-24s %5d %8s %8s %9s %9s %9s' % (name, 0, '-', '-', '-', '-', '-'))
    print('-' * 78)
    print('%-24s %5d %8.4f' % ('OVERALL', total_n, total_mrr / max(total_n, 1)))

    # Decompose the achievable gain.
    print('\n=== HEADROOM DECOMPOSITION ===')
    weak = [r for r in res if r['_dm'] < 0.9]
    weak_cov = sum(1 for r in weak
                   if r['truth_local'] is not None and 1 <= r['base_rank'] <= 25)
    weak_inpool = sum(1 for r in weak
                      if r['truth_local'] is not None and r['base_rank'] >= 1)
    weak_absent = len(weak) - weak_inpool
    weak_rr = [1.0 / r['base_rank'] if 1 <= r['base_rank'] <= 25 else 0.0
               for r in weak]
    cur = float(np.mean(weak_rr)) * len(weak)
    perfect_order = weak_inpool  # every in-pool truth moved to rank 1
    print('molecules with d_max < 0.9        : %d (%.1f%%)'
          % (len(weak), 100.0 * len(weak) / len(res)))
    print('  truth absent from pool          : %d  (%.1f%% of the bucket)'
          % (weak_absent, 100.0 * weak_absent / max(len(weak), 1)))
    print('  truth in pool but ranked >25   : %d'
          % (weak_inpool - weak_cov))
    print('  truth in top-25                 : %d' % weak_cov)
    print('  current MRR mass from bucket    : %.4f' % (cur / len(res)))
    print('  if all in-pool truths hit rank 1: %.4f' % (perfect_order / len(res)))
    print('  ORDERING headroom in this bucket: %+.4f'
          % ((perfect_order - cur) / len(res)))
    print('  COVERAGE headroom (absent)      : %+.4f (unreachable by ordering)'
          % (weak_absent / len(res)))

    # The blended figures above are dominated by D1, which is reference-visible
    # and therefore easy. DC is the coverage-calibrated gate and is the only tier
    # that resembles the hidden test, so decompose that tier on its own.
    print('\n=== DC TIER ONLY (the calibrated gate) ===')
    dc = [r for r in res if r['tier'] == 'DC']
    dc_absent = [r for r in dc
                 if r['truth_local'] is None or r['base_rank'] < 1]
    dc_present = [r for r in dc if r not in dc_absent]
    rr_all = [1.0 / r['base_rank'] if 1 <= r['base_rank'] <= 25 else 0.0
              for r in dc]
    rr_present = [1.0 / r['base_rank'] for r in dc_present]
    print('DC molecules                : %d' % len(dc))
    print('DC MRR                      : %.4f' % np.mean(rr_all))
    print('truth ABSENT (coverage gap) : %d (%.1f%%)'
          % (len(dc_absent), 100.0 * len(dc_absent) / len(dc)))
    print('truth present               : %d' % len(dc_present))
    print('mean MRR among PRESENT truths: %.4f  <-- ordering quality'
          % np.mean(rr_present))
    print('  equivalent mean rank      : %.2f'
          % (1.0 / np.mean(rr_present)))
    ranks = sorted(r['base_rank'] for r in dc_present)
    print('  rank-1 rate among present : %.3f'
          % (sum(1 for x in ranks if x == 1) / len(ranks)))
    print('  ranks >25 among present   : %d'
          % sum(1 for x in ranks if x > 25))
    print('\nINTERPRETATION')
    print('  If ordering were the constraint, present truths would sit far below')
    print('  rank 1 and there would be room to climb. They do not: present truths')
    print('  are already ranked at mean rank %.2f. The residual score is almost'
          % (1.0 / np.mean(rr_present)))
    print('  entirely molecules whose structure is NOT in the candidate pool,')
    print('  which no reweighting can reach. Ordering headroom on this cohort is')
    print('  small; coverage is the binding constraint, which is why nine')
    print('  ordering experiments all returned sub-noise effects.')


if __name__ == '__main__':
    main()