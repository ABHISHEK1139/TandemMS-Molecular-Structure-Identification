import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('kernels/history/kaggle_v42_kernel/casmi26-v42-peaks-0468.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][11]['source'])
idx = src.find('changed_top1', 22200)
print('idx:', idx)
print(repr(src[idx-100:idx+150]))
