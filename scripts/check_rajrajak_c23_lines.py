import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb = json.load(open('artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487/casmi26-apex-v2240-deep-extlib-v5-487.ipynb', encoding='utf-8'))
c23 = "".join(nb['cells'][23]['source'])
for i, line in enumerate(c23.splitlines()):
    if 150 <= i <= 235:
        print(f"{i}: {line}")
