"""Compose a follow-up kernel from the verified single-mechanism decomposition kernels.

Each mechanism is taken cell-for-cell from a kernel that was already pushed and its
cell-level diff vs the 0.451 base (v32) verified:
  --gate     : cell 23 from kaggle_v38_kernel  (dual-gate promotion rel>130 & pop>=2.5)
  --hedge    : cell 35 from kaggle_v37_kernel  (enhanced E2R2 dual-mode runner-up hedge)
  --no-e2r2  : cell 35 from kaggle_v40_kernel  (E2R2 disabled entirely) - not with --hedge
  --shield   : cell 36 from kaggle_v36_kernel  (standalone sovereign match shield, appended)

Examples:
  python scripts/build_variant.py --name v39 --slug casmi26-apex-sota-v39-shield \
      --title "CASMI26 Apex SOTA v39 Shield" --shield
  python scripts/build_variant.py --name v41 --slug casmi26-apex-sota-v41-noe2r2-shield \
      --title "CASMI26 Apex SOTA v41 NoE2R2 Shield" --no-e2r2 --shield
"""
import argparse
import copy
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cells(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        return json.load(f)['cells']


def text(cell):
    return ''.join(cell.get('source', []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, help='kernel short name, e.g. v39')
    ap.add_argument('--slug', required=True, help='kernel id suffix, e.g. casmi26-apex-sota-v39-shield')
    ap.add_argument('--title', required=True, help='kernel title (must slug-match --slug)')
    ap.add_argument('--shield', action='store_true')
    ap.add_argument('--hedge', action='store_true')
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--no-e2r2', action='store_true', dest='no_e2r2')
    args = ap.parse_args()

    assert not (args.hedge and args.no_e2r2), 'hedge and no-e2r2 are exclusive'
    assert any([args.shield, args.hedge, args.gate, args.no_e2r2]), 'no mechanism selected'

    c32 = load_cells(os.path.join('kernels/03_frontier_private_0.360_to_0.364/kaggle_v32_kernel', 'casmi26-v32.ipynb'))
    with open(os.path.join(ROOT, 'kernels/03_frontier_private_0.360_to_0.364/kaggle_v32_kernel', 'kernel-metadata.json'), encoding='utf-8') as f:
        meta = json.load(f)

    cells = copy.deepcopy(c32)
    applied = []

    if args.gate:
        cells[23] = copy.deepcopy(load_cells(os.path.join('kernels/04_strong_private_0.355_to_0.359/kaggle_v38_kernel', 'casmi26-v38.ipynb'))[23])
        assert 'rel > 130.0 and pop_top >= 2.5' in text(cells[23])
        applied.append('dual-gate-rel130-pop2.5')
    if args.hedge:
        cells[35] = copy.deepcopy(load_cells(os.path.join('kernels/04_strong_private_0.355_to_0.359/kaggle_v37_kernel', 'casmi26-v37.ipynb'))[35])
        assert 'runner_up_inserted' in text(cells[35]) and 'shield_count' not in text(cells[35])
        applied.append('enhanced-e2r2-runner-up-hedge')
    if args.no_e2r2:
        cells[35] = copy.deepcopy(load_cells(os.path.join('kernels/04_strong_private_0.355_to_0.359/kaggle_v40_kernel', 'casmi26-v40.ipynb'))[35])
        assert 'E2R2_DISABLED' in text(cells[35])
        applied.append('e2r2-disabled')
    if args.shield:
        cells.append(copy.deepcopy(load_cells(os.path.join('kernels/05_baseline_private_0.290_to_0.354/kaggle_v36_kernel', 'casmi26-v36.ipynb'))[36]))
        assert 'SOVEREIGN_SHIELD_APPLIED' in text(cells[-1])
        applied.append('sovereign-shield')

    # integrity: report diffs vs v32
    diffs = []
    for i in range(max(len(cells), len(c32))):
        sa = text(c32[i]) if i < len(c32) else None
        sb = text(cells[i]) if i < len(cells) else None
        if sa != sb:
            diffs.append(i)
    print('applied:', applied)
    print('cells differing from v32:', diffs)

    nb = json.load(open(os.path.join(ROOT, 'kernels/03_frontier_private_0.360_to_0.364/kaggle_v32_kernel', 'casmi26-v32.ipynb'), encoding='utf-8'))
    nb['cells'] = cells

    outdir = os.path.join(ROOT, 'kaggle_%s_kernel' % args.name)
    os.makedirs(outdir, exist_ok=True)
    nbname = 'casmi26-%s.ipynb' % args.name
    with open(os.path.join(outdir, nbname), 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    meta = dict(meta, id='abhishek6545/%s' % args.slug, title=args.title, code_file=nbname)
    with open(os.path.join(outdir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print('wrote', outdir, '(%d cells)' % len(cells))


if __name__ == '__main__':
    main()
