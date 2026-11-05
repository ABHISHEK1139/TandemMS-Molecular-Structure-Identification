import sys, json
sys.stdout.reconfigure(encoding='utf-8')

nb_h = json.load(open('artifacts/ref_kernels/heliosli_0481/casmi26-0-481.ipynb', encoding='utf-8'))
nb_b = json.load(open('artifacts/ref_kernels/bgunshui_0480/casmi26-480-neural-ensemble.ipynb', encoding='utf-8'))

for i, ch in enumerate(nb_h['cells']):
    sh = ''.join(ch['source'])
    print(f"Heliosli Cell {i} ({ch['cell_type']}, len {len(sh)}): {sh[:70].strip().replace('\n', ' ')}")
