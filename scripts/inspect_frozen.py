import json, base64, sys

sys.stdout.reconfigure(encoding='utf-8')
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

src = ''.join(nb['cells'][9]['source'])
idx = src.find('FROZEN_B64')
if idx != -1:
    idx2 = src.find("'''", idx)
    end = src.find("'''", idx2 + 3)
    b64_str = src[idx2+3:end].strip()
    data = base64.b64decode(b64_str)
    frozen_nb = json.loads(data.decode('utf-8'))
    print('Loaded frozen_0465.ipynb cells:', len(frozen_nb['cells']))
    for i in [48, 49]:
        print(f'=== Cell {i} ===')
        print(''.join(frozen_nb['cells'][i]['source'])[:600])
