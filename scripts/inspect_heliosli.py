import sys, json
sys.stdout.reconfigure(encoding='utf-8')
with open('artifacts/ref_kernels/heliosli_blend/blend-mine-in-private-lb-luck-to-all-upvoters.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

print('Total cells in Heliosli notebook:', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    ctype = c.get('cell_type', '')
    src = ''.join(c.get('source', []))
    print(f"\n{'='*30} Cell {i} ({ctype}) {'='*30}")
    print(src)
