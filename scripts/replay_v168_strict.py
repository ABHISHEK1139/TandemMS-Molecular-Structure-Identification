"""Replay the packaged SetT79 strict rescue against matched measured-energy controls."""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replay_v165_energy as replay
from scripts.build_v165_strict_rescue_kernel import OUTPUT, KERNEL
from scripts.evaluate_v165_public_transfer import REPLAY, REPLAY_SHA
from scripts.report_v165_v167 import paired, SPLIT, SPLIT_SHA
from scripts.report_v168_strict_rescue import strict_order
from src.inference.kaggle_mm_helpers import _canonical_key14


def full_rank(keys, truth, slate):
    # Keep the unsubmitted tail for coverage accounting. Move a newly promoted
    # candidate out of its old position and retain a displaced 25th candidate.
    seen = set(slate)
    full = slate + [key for key in keys if key not in seen]
    return full.index(truth) + 1 if truth in full else -1


class StrictReplay:
    output = OUTPUT
    notebook_sha = '75256a25bb400cffb6849a4b709611505e2b7a35438abdf8361d34b1418b0bbd'

    def __init__(self):
        self.parent = replay.checked(REPLAY, REPLAY_SHA)['orders']
        self.records = []
        self.hashes = {}

    def stage(self, assets, evidence):
        parent = assets / 'casmi26-meta-ranker-v165'
        parent.mkdir()
        for src in assets.glob('meta_*'):
            src.rename(parent / src.name)
        other = assets / 'casmi26-meta-ranker-v167'
        other.mkdir()
        paths = [replay.A / 'coverage/pubchemlite_curated.parquet',
                 replay.A / 'ref_datasets/lotus_np/natural_products.parquet',
                 replay.A / 'spec2mol_np_dataset/spec2mol_np_best.pt',
                 replay.A / 'spec2mol_np_dataset/spec2mol_np.py']
        paths.extend(p for p in replay.BUNDLES[167].iterdir() if p.is_file() and p.name != 'dataset-metadata.json')
        for src in paths:
            name = str(src.relative_to(ROOT))
            expected = ('4512bc187b5bdb74d6f037e690dc6f587bfc15f08b347cc01b70f35b6a35cd39'
                        if src.name == 'spec2mol_np.py' else evidence['hashes'][name])
            assert replay.sha(src) == expected, name
            self.hashes[name] = expected
            dest = (other if src.parent == replay.BUNDLES[167] else assets) / src.name
            try:
                dest.hardlink_to(src)
            except OSError:
                shutil.copyfile(src, dest)

    def check_tier(self, batch, answers, parents, held_out, locked, old, audit):
        assert parents.keys() == held_out.keys() and audit['ext_rescue_ok']
        assert audit['ranker_version'].startswith('v165_')
        assert audit['s2m_info']['scored'] == audit['c3_info']['scored'] == len(held_out)
        count = 0
        for i, row in enumerate(batch):
            uid, mid = f'case{i}', row['mid']
            ref, prev = self.parent[mid], old[mid]
            assert ref['pick'] == locked.get(mid) and ref['fold'] == held_out.get(uid)
            keys, smiles = row['ordered_official_keys'], row['ordered_smiles']
            base = [keys[j] for j in ref['v165']]
            assert parents.get(uid, smiles[:25]) == [smiles[j] for j in ref['v165']], mid
            prediction = dict(prev['predictions'], v165=base)
            expected, inserted, _ = strict_order(dict(prev, predictions=prediction, locked=mid in locked), 'v165')
            mapping = dict(zip(smiles[:25], keys[:25], strict=True))
            after = [mapping[s] if s in mapping else _canonical_key14(s)
                     for s in answers[uid].split(';')] if uid in answers else []
            assert after == expected and len(after) == len(set(after)) <= 25, (mid, after, expected)
            assert mid not in locked or after[0] == base[0]
            count += inserted
            truth = row['truth_official_key14']
            control = [keys[j] for j in ref['base']]
            self.records.append(dict(mid=mid, tier=row['tier'], truth=truth, exposed=prev['exposed'],
                stable=prev['stable'], locked=mid in locked, parent_changed=control != base,
                changed=after != base, combined_changed=after != control,
                added=list(set(after) - set(base)), evicted=list(set(base) - set(after)),
                v162=full_rank(keys, truth, control), v165=full_rank(keys, truth, base),
                strict=full_rank(keys, truth, after)))
        assert audit['ext_rescue_info']['inserted_cands'] == count
        print(batch[0]['tier'], 'verified lists', len(batch), 'insertions', count, flush=True)

    def save(self, results, audits, code_sha):
        assert results == self.parent and len(self.records) == 1836
        assert replay.sha(SPLIT) == SPLIT_SHA
        split = replay.pd.read_parquet(SPLIT)
        reserved = set(split.loc[split.split == 'lock', 'key'])
        assert len(reserved) == 125
        comparisons = {}
        for label, predicate in [('all', lambda r: True), ('reserved', lambda r: r['truth'] in reserved),
                                 ('stable_spec2mol_unexposed', lambda r: r['stable'] and not r['exposed'])]:
            comparisons[label] = {}
            for tier in replay.TIERS:
                rows = [r for r in self.records if r['tier'] == tier and predicate(r)]
                assert len(rows) == len({r['truth'] for r in rows})
                comparisons[label][tier] = {base: paired([r[base] for r in rows], [r['strict'] for r in rows],
                                                         [r[change] for r in rows])
                    for base, change in [('v165', 'changed'), ('v162', 'combined_changed')]}
        now = datetime.now(timezone.utc)
        payload = dict(utc=now.isoformat(), kernel=KERNEL, kernel_version=None, submission_ref=None, kaggle_score=None,
                       notebook_sha256=self.notebook_sha, runtime_sha256=code_sha, code_sha256=replay.sha(Path(__file__)),
                       runner_sha256=replay.sha(Path(replay.__file__)), assets=self.hashes, oof_sha256=replay.OOF_SHA,
                       energy_sha256=replay.ENERGY_SHA, parent_sha256=REPLAY_SHA, split_sha256=SPLIT_SHA,
                       baseline='Measured-energy v165 and matched local v162', change='Strict single external rescue',
                       controls=['Frozen fold per official identity. No fits. Reserved slice previously evaluated.',
                                 'Recomputed C2a locks and verified each parent and inserted order against frozen evidence.',
                                 'Local smaller GPU batches. Beyond 25, retain displaced entries then original unique tail.',
                                 'DC removes truths by design. Upstream training overlap may remain.'],
                       device=replay.torch.cuda.get_device_name(), audits=audits, comparisons=comparisons,
                       rows=self.records, decision='KEEP for local diagnostics only',
                       conclusion='Parity with matched local controls does not establish hidden-test transfer.')
        out = replay.A / 'validation' / f'v168_strict_energy_{now:%Y%m%dT%H%M%SZ}.json'
        with out.open('x', encoding='utf8') as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)
        print(out, replay.sha(out))
        for tier, pairs in comparisons['all'].items():
            for parent, p in pairs.items():
                print(tier, parent, p['delta'], p['rank1_rescues'], p['rank1_damage'], p['loss'])


if __name__ == '__main__':
    replay.run(StrictReplay())
