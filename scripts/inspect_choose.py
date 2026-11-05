import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][12]['source'])
idx = src.find('def choose_and_submit')
print(src[idx:idx+1800])
