import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
for idx, c in enumerate(nb['cells']):
    src = "".join(c['source']) if isinstance(c['source'], list) else str(c['source'])
    first_few_lines = "\n".join([line.strip() for line in src.split('\n') if line.strip()][:3])
    print(f"=== Cell {idx} ({c['cell_type']}) ===")
    print(first_few_lines)
    print()
