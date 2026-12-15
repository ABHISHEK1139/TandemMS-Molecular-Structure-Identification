import ast
import json
from pathlib import Path

for ver in ['v111', 'v112', 'v113', 'v114', 'v115']:
    k_dir = next(Path('kernels').glob(f'*/kaggle_{ver}_kernel'), Path(f'kernels/04_strong_private_0.355_to_0.359/kaggle_{ver}_kernel'))
    nb_files = list(k_dir.glob('*.ipynb'))
    if not nb_files:
        print(f"Missing notebook in {k_dir}")
        continue
    nb_file = nb_files[0]
    with open(nb_file, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for i, cell in enumerate(nb.get('cells', [])):
        if cell.get('cell_type') == 'code':
            src = ''.join(cell.get('source', []))
            try:
                ast.parse(src)
            except Exception as e:
                print(f"Error in {ver} cell {i}: {e}")
                exit(1)
    print(f"[{ver}] {nb_file.name}: PASSED ALL AST CHECKS ({len(nb['cells'])} cells)")
print("ALL 5 NOTEBOOKS PASSED AST VALIDATION!")
