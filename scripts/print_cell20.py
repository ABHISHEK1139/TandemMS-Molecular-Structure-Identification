import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel/casmi26-apex-sota-v85-frontier-sota.ipynb', encoding='utf-8'))
print(nb['cells'][20]['source'] if isinstance(nb['cells'][20]['source'], str) else "".join(nb['cells'][20]['source']))
