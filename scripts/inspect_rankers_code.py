import json

nb = json.load(open('kernels/history/kaggle_v22_kernel/casmi26-v22.ipynb', encoding='utf-8'))
c6 = ''.join(nb['cells'][6]['source'])

idx = c6.find("open(os.path.join(ENG_DIR, 'eng_runner.py')")
print(c6[idx:])
