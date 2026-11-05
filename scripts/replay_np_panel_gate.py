"""Replay gate/merge rules on the NP panel benchmark (dmitriigluzdov, public dataset).

Mirrors merge_eval.py exactly, but adds the SHIPPED (v32/0.451) rule -- promotion
`(S>6 and pop>=5) or (rel>150)` -- which the published replay omits, plus the v38
sensitivity (`rel>130 and pop>=2.5`). Inputs are the shipped candidate parquets.

Usage: python scripts/replay_np_panel_gate.py
"""
import json
import sys

import numpy as np
import pandas as pd

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

D = 'artifacts/external_models/np_panel'
LIB_TAU, REL_TH = 0.9, 600.0
AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
SCEN = {'lib': 'reference_in_other_libraries',
        'nospec': 'structure_in_pool_no_reference',
        'dbdrop': 'structure_removed_from_pool'}

main = pd.read_parquet(f'{D}/main_candidates.parquet')
pc = pd.read_parquet(f'{D}/pubchem_candidates.parquet')
print('main rows', len(main), '| pubchem rows', len(pc), flush=True)

main = main.sort_values(['scenario', 'molecule', 'rank'], kind='stable')
main_by = {}
for (scen, mol), g in main.groupby(['scenario', 'molecule'], sort=False, observed=True):
    main_by[(scen, str(mol))] = {
        'key': g.candidate_key.astype(str).to_numpy(),
        'score': g.ranker_score.to_numpy(np.float64),
        'pid': g.pool_row.to_numpy(np.int64),
        'pop': g.popularity.to_numpy(np.float64),
        'lib_max': float(g.lib_max.iloc[0]),
    }

pc_by = {}
for mol, g in pc.groupby('molecule', sort=False, observed=True):
    fz = g.fpnet_score.to_numpy(np.float64)
    ok = np.isfinite(fz)
    ident = np.where(g.scorer_key.astype(str).to_numpy() != '',
                     g.scorer_key.astype(str).to_numpy(),
                     g.connectivity.astype(str).to_numpy())
    inpool = g.in_pool.to_numpy(bool)
    is_truth = g.is_truth.to_numpy(bool)
    pop = g.log_substances.to_numpy(np.float64) + g.log_pubmed.to_numpy(np.float64)
    psc = g.partial_score.to_numpy(np.float64)
    nok = int(ok.sum())
    if nok == 0:
        pc_by[str(mol)] = None
        continue
    if nok <= 5000:
        short = np.where(ok)[0]
    else:
        cand = np.where(ok)[0]
        take = np.argpartition(-psc[cand], 4999)[:5000]
        short = cand[take]
    top200 = np.argpartition(-np.where(ok, pop, -np.inf), min(200, nok) - 1)[:min(200, nok)]
    short = np.union1d(short, top200)
    f = fz[short]
    z = (f - f.mean()) / (f.std() + 1e-9)
    sc = z + 0.25 * pop[short]
    best_incl = float(np.nanmax(np.where(inpool, fz, np.nan))) if inpool.any() else np.nan
    best_excl = float(np.nanmax(np.where(inpool & ~is_truth, fz, np.nan))) if (inpool & ~is_truth).any() else np.nan
    out = {}
    for tag, excl in (('A', inpool), ('B', inpool & ~is_truth)):
        order = short[np.argsort(-sc, kind='stable')]
        scs = np.sort(sc)[::-1]
        lst, seen, top_sc, top_pop = [], set(), None, 0.0
        for j, i in enumerate(order):
            kk = ident[i]
            if kk in seen:
                continue
            seen.add(kk)
            if excl[i]:
                continue
            if top_sc is None:
                top_sc = float(scs[j])
                top_pop = float(pop[i])
            lst.append(str(mol) if is_truth[i] else kk)
            if len(lst) >= 25:
                break
        m = ~excl[short]
        fz_top = float(f[m].max()) if m.any() else None
        out[tag] = (lst, fz_top, top_sc, top_pop)
    pc_by[str(mol)] = dict(tags=out, best_incl=best_incl, best_excl=best_excl)


def main_list(rec, mu=0.15, topn=60):
    ks, score, pid, pop = rec['key'], rec['score'], rec['pid'], rec['pop']
    seen, idx = set(), []
    for i, k in enumerate(ks):
        if k not in seen:
            seen.add(k)
            idx.append(i)
        if len(idx) >= topn:
            break
    idx = np.array(idx)
    s = score[idx].astype(np.float64)
    z = (s - s.mean()) / (s.std() + 1e-9)
    isg = pid[idx] < 0
    f = z + mu * np.where(isg, 0.0, pop[idx])
    o = np.empty(len(idx), np.int64)
    o[isg] = np.where(isg)[0]
    pi = np.where(~isg)[0]
    o[~isg] = pi[np.argsort(-f[pi], kind='stable')]
    return [ks[i] for i in idx[o]][:25]


def merge(base, pcl, slots, n=25):
    bk = set(base)
    pcs = [x for x in pcl if x not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
        elif bi < len(base):
            out.append(base[bi])
            bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
    return out


def rr(lst, key):
    return next((1.0 / (j + 1) for j, x in enumerate(lst[:25]) if x == key), 0.0)


def final(scen, k, rule):
    rec = main_by.get((SCEN[scen], k))
    if rec is None:
        return []
    base = main_list(rec)
    p = pc_by.get(k)
    if p is None:
        return base
    tag = 'B' if scen == 'dbdrop' else 'A'
    lst, fz_top, top_sc, top_pop = p['tags'][tag]
    if not lst or rec['lib_max'] >= LIB_TAU:
        return base
    bp = p['best_excl'] if tag == 'B' else p['best_incl']
    rel = (fz_top - bp) if (fz_top is not None and np.isfinite(bp)) else 1e9
    slots = rule(rel, top_sc, top_pop)
    if isinstance(slots, tuple):
        usual = merge(base, lst, slots[1])
        return ([lst[0]] + [x for x in usual if x != lst[0]])[:25]
    return merge(base, lst, slots) if slots else base


def v19(rel):
    return AGG if rel > REL_TH else GENTLE


def dep_promote(rel, s, p, s_tau=6.0, pop_tau=5.0, rel_tau=150.0):
    return (s is not None and s > s_tau and p >= pop_tau) or (rel > rel_tau)


RULES = {
    'no insertion': lambda rel, s, p: None,
    'v19 gate (rel>600 slots)': lambda rel, s, p: v19(rel),

    'DEPLOYED: promote(S>6&pop>=5|rel>150); slots rel>600':
        lambda rel, s, p: ('promote', v19(rel)) if dep_promote(rel, s, p) else v19(rel),
    'DEPLOYED + early slots S>5':
        lambda rel, s, p: ('promote', v19(rel)) if dep_promote(rel, s, p)
        else (AGG if (s is not None and s > 5.0) or rel > REL_TH else GENTLE),
    'DEPLOYED + v38 clause (rel>130 & pop>=2.5)':
        lambda rel, s, p: ('promote', v19(rel)) if dep_promote(rel, s, p) or (rel > 130.0 and p >= 2.5)
        else v19(rel),
    'DEPLOYED, promote S>5.5&pop>=8 (drop rel clause)':
        lambda rel, s, p: ('promote', v19(rel)) if (s is not None and s > 5.5 and p >= 8.0) else v19(rel),
    'DEPLOYED, promote S>5.5&pop>=8 | rel>150; early slots S>5':
        lambda rel, s, p: ('promote', v19(rel)) if ((s is not None and s > 5.5 and p >= 8.0) or rel > 150.0)
        else (AGG if (s is not None and s > 5.0) or rel > REL_TH else GENTLE),
    'panel-best: S>5.5&pop>=8; early slots S>5':
        lambda rel, s, p: ('promote', v19(rel)) if (s is not None and s > 5.5 and p >= 8.0)
        else (AGG if (s is not None and s > 5.0) or rel > REL_TH else GENTLE),
    'S>6&pop>=5; early slots S>5 (publ)':
        lambda rel, s, p: ('promote', v19(rel)) if (s is not None and s > 6.0 and p >= 5.0)
        else (AGG if (s is not None and s > 5.0) or rel > REL_TH else GENTLE),
    'DEPLOYED + early slots S>4.5':
        lambda rel, s, p: ('promote', v19(rel)) if dep_promote(rel, s, p)
        else (AGG if (s is not None and s > 4.5) or rel > REL_TH else GENTLE),
    'DEPLOYED + early slots S>5.5':
        lambda rel, s, p: ('promote', v19(rel)) if dep_promote(rel, s, p)
        else (AGG if (s is not None and s > 5.5) or rel > REL_TH else GENTLE),
}

mols = sorted(set(m for (scen, m) in main_by if scen == SCEN['nospec']) & set(pc_by))
print('panel molecules with candidates:', len(mols), flush=True)

res = {}
for name, rule in RULES.items():
    res[name] = {scen: np.array([rr(final(scen, k, rule), k) for k in mols]) for scen in SCEN}

rng = np.random.default_rng(0)
ref = res['DEPLOYED: promote(S>6&pop>=5|rel>150); slots rel>600']
report = []
for name in RULES:
    row = {'name': name}
    for scen in SCEN:
        v = res[name][scen]
        d = v - ref[scen]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        row[scen] = dict(mrr25=float(v.mean()), top1=float((v == 1).mean()),
                         delta_vs_deployed=float(d.mean()),
                         ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))])
    report.append(row)
    print('%-58s' % name + ' | '.join(
        ' %s %.4f (%+.4f [%+.3f,%+.3f])' % (scen, row[scen]['mrr25'],
                                            row[scen]['delta_vs_deployed'],
                                            row[scen]['ci95'][0], row[scen]['ci95'][1])
        for scen in SCEN), flush=True)

mix = {'lib': 0.163, 'nospec': 0.45, 'dbdrop': 0.387}
print('\nweighted by ledger class mix (16/45/39):')
for row in report:
    w = sum(mix[scen] * row[scen]['delta_vs_deployed'] for scen in SCEN)
    print('%-58s %+.4f' % (row['name'], w))

out = dict(n=len(mols), reference='DEPLOYED rule (v32 0.451)', rules=report,
           class_mix_weights=mix)
with open('artifacts/validation/np_panel_gate_replay.json', 'w') as f:
    json.dump(out, f, indent=1)
print('\nwrote artifacts/validation/np_panel_gate_replay.json')
