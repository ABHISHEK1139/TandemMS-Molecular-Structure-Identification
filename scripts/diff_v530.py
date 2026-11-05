import json
import difflib
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('temp_meta/saddamaditya_dualgate/forensics-lab-dual-gate-evidence-margin.ipynb', encoding='utf-8') as f:
    nb1 = json.load(f)

with open('temp_meta/rajrajak_v530/casmi26-apex-v530-sovereign-grand-consensus.ipynb', encoding='utf-8') as f:
    nb2 = json.load(f)

print(f"nb1 (dualgate) cells: {len(nb1['cells'])}, nb2 (rajrajak_v530) cells: {len(nb2['cells'])}")

for i in range(min(len(nb1['cells']), len(nb2['cells']))):
    c1 = nb1['cells'][i]
    c2 = nb2['cells'][i]
    s1 = ''.join(c1['source'])
    s2 = ''.join(c2['source'])
    if s1 != s2:
        print(f"\n--- Difference in Cell {i} ({c1['cell_type']}) ---")
        diff = list(difflib.unified_diff(s1.splitlines(), s2.splitlines(), lineterm=''))
        for d in diff[:25]:
            print(d)
        if len(diff) > 25:
            print(f"... and {len(diff)-25} more lines")
