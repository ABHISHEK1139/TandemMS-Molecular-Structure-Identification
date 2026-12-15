import json

nb = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb', encoding='utf-8'))
c6 = ''.join(nb['cells'][6]['source'])

idx = c6.find("open(os.path.join(ENG_DIR, 'eng_runner.py')")
print(c6[idx:])
