import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/flexonafft_gap/casmi26-closing-the-evidence-gap.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][3]['source'])
print('Length of Cell 3:', len(src))
print(src[:2500])
