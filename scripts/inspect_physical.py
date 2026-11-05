import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][10]['source'])
print('Cell 10 length:', len(src))
print(src[:2000])
