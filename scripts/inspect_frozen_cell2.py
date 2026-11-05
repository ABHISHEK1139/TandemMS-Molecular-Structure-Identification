import json
import sys
import base64

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][11]['source'])
idx = src.find('FROZEN_B64 =')
start = src.find("'", idx) + 1
end = src.find("'", start)
b64_str = src[start:end]
decoded = base64.b64decode(b64_str).decode('utf-8')
f_nb = json.loads(decoded)
print('FROZEN Cell 2:')
print(''.join(f_nb['cells'][2]['source']))
