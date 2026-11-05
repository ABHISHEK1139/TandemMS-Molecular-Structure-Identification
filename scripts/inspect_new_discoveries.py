import json
import glob
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

for nb_path in glob.glob('artifacts/ref_kernels/new_discoveries/*/*.ipynb'):
    print('='*70)
    print('KERNEL:', nb_path)
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    print('Total cells:', len(nb['cells']))
    
    # Check attached datasets / input paths referenced in code
    inputs_found = set()
    e2r2_found = False
    promo_threshold = None
    chebi_found = False
    
    for i, cell in enumerate(nb['cells']):
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            for line in text.split('\n'):
                if any(w in line.lower() for w in ['0.4', 'lb', 'score', 'chebi', 'e2r2', 'rank', 'sota', 'rel', 'baseline']):
                    if len(line.strip()) > 3:
                        print(f'  [Cell {i} MD]: {line.strip()[:100]}')
        elif cell['cell_type'] == 'code':
            if 'kaggle/input' in text:
                for line in text.split('\n'):
                    if '/kaggle/input' in line:
                        inputs_found.add(line.strip()[:100])
            if 'engine_2' in text or 'e2_r2' in text or 'rank_2' in text or 'E2R2' in text:
                if 'insert' in text or 'rank' in text:
                    e2r2_found = True
            if 'rel >' in text:
                for line in text.split('\n'):
                    if 'rel >' in line:
                        promo_threshold = line.strip()
            if 'chebi' in text.lower() or 'lmsd' in text.lower():
                chebi_found = True

    print(f'  E2R2 Present: {e2r2_found}')
    print(f'  Promo Threshold: {promo_threshold}')
    print(f'  ChEBI / LMSD Mention: {chebi_found}')
    print('  Sample Kaggle Inputs:')
    for inp in list(inputs_found)[:8]:
        print(f'    - {inp}')
