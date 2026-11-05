import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][15]['source'])
idx = src.find('def pxm_merge')
print(src[idx:idx+2500])
