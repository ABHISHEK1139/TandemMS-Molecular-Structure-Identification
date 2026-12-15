import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v42_kernel/casmi26-v42-peaks-0468.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][11]['source'])
idx = src.find('changed_top1', 22200)
print('idx:', idx)
print(repr(src[idx-100:idx+150]))
