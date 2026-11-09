import ast
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print(f'Validating AST across all {len(nb["cells"])} cells...')
for idx, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        src = ''.join(c['source'])
        try:
            ast.parse(src)
        except SyntaxError as e:
            print(f'AST SYNTAX ERROR in cell {idx}: {e}')
            sys.exit(1)

print('All code cells passed Python AST syntax validation cleanly!')
