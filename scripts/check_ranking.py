import json, sys
sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('kernels/history/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb', encoding='utf-8'))
src8 = ''.join(nb['cells'][8]['source'])
idx = src8.find("MODULES['ranking.py']")
if idx != -1:
    print(src8[idx:idx+1500])
