import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][2]['source'])
for line in src.split('\n'):
    if any(k in line.lower() for k in ['python', 'version', 'image', 'sys.version']):
        print('LINE:', line)
