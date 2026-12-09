import json
import difflib
from pathlib import Path

p_gold = Path('artifacts/ref_kernels/ozertuu_0-509-casmi26-gold-baseline-analog-ranker/0-509-casmi26-gold-baseline-analog-ranker.ipynb')
p_dual = Path('artifacts/ref_kernels/ozertuu_0-509-casmi26-dual-neural-physical-isomer/0-509-casmi26-dual-neural-physical-isomer.ipynb')

nb_gold = json.load(open(p_gold, encoding='utf-8'))
nb_dual = json.load(open(p_dual, encoding='utf-8'))

print(f"Gold cells: {len(nb_gold['cells'])}, Dual cells: {len(nb_dual['cells'])}")
m_gold = json.load(open(p_gold.parent / 'kernel-metadata.json'))
m_dual = json.load(open(p_dual.parent / 'kernel-metadata.json'))
print("Gold datasets == Dual datasets:", m_gold['dataset_sources'] == m_dual['dataset_sources'])
if m_gold['dataset_sources'] != m_dual['dataset_sources']:
    print("Extra in gold:", set(m_gold['dataset_sources']) - set(m_dual['dataset_sources']))

for i in range(max(len(nb_gold['cells']), len(nb_dual['cells']))):
    sg = "".join(nb_gold['cells'][i].get('source', [])) if i < len(nb_gold['cells']) else ""
    sd = "".join(nb_dual['cells'][i].get('source', [])) if i < len(nb_dual['cells']) else ""
    if sg != sd:
        print(f"\n=== CELL {i} DIFFERS (Gold len={len(sg)}, Dual len={len(sd)}) ===")
        diff = list(difflib.unified_diff(sd.splitlines(), sg.splitlines(), lineterm='', n=2))
        for line in diff[:80]:
            print("  ", line)
        if len(diff) > 80:
            print(f"  ... ({len(diff) - 80} more diff lines)")
