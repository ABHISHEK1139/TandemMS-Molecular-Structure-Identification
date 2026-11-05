import sys, json
sys.stdout.reconfigure(encoding='utf-8')
with open('artifacts/ref_kernels/guhongbin_538/casmi26-v538-frag-wmid050.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print('Total cells in guhongbin:', len(nb['cells']))
for i in range(min(5, len(nb['cells']))):
    c = nb['cells'][i]
    src = ''.join(c.get('source', []))
    print(f"\n=== Cell {i} ({c.get('cell_type')}) ===")
    print(src[:400])
