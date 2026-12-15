import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('kernels/history/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
src = "".join(nb['cells'][23]['source'])
print(src)
