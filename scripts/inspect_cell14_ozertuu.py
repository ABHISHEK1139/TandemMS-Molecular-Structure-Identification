import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/ozertuu_0-485-sota-casmi26-from-peaks-to-structures/0-485-sota-casmi26-from-peaks-to-structures.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

print('='*70)
print('CELL 14 OF ozertuu_0485:')
print(''.join(nb['cells'][14]['source']))
