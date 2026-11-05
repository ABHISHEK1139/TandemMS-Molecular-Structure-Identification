import sys, json
sys.stdout.reconfigure(encoding='utf-8')
with open('artifacts/ref_kernels/rajrajak_516/casmi26-apex-v1440-grand-sovereign-516.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print('Total cells in rajrajak:', len(nb['cells']))
for i in range(min(10, len(nb['cells']))):
    c = nb['cells'][i]
    src = ''.join(c.get('source', []))
    print(f"\n{'='*25} Cell {i} ({c.get('cell_type')}) {'='*25}")
    print(src[:500])
