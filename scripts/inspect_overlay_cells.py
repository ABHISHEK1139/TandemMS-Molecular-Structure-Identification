import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
for idx in [18, 19, 20, 21, 22, 23, 24]:
    c = nb['cells'][idx]
    src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
    print(f"==================== CELL {idx} ({c['cell_type']}) ====================")
    print(src)
    print()
