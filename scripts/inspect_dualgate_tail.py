import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/saddamaditya_dualgate/forensics-lab-dual-gate-evidence-margin.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for idx in [19, 28, 30]:
    c = nb['cells'][idx]
    src = ''.join(c['source'])
    print(f"=== Cell {idx} ({c['cell_type']}) ===")
    for line in src.splitlines():
        if 'base_tail' in line.lower() or 'candidates' in line.lower() or 'overflow' in line.lower() or 'backfill' in line.lower():
            print('  ', line)
