import re, sys

sys.stdout.reconfigure(encoding='utf-8')
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb', encoding='utf-8') as f:
    text = f.read()
print(set(re.findall(r"MODULES\['([^']+)'\]", text)))
