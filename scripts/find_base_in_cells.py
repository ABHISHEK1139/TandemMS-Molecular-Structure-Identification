import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
for idx in [10, 11, 12]:
    src = "".join(nb['cells'][idx]['source']) if isinstance(nb['cells'][idx]['source'], list) else str(nb['cells'][idx]['source'])
    for line in src.splitlines():
        if 'BASE' in line:
            print(f"Cell {idx}: {line.strip()}")
