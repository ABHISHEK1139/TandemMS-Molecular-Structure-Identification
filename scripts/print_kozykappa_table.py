import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

nb_path = 'artifacts/ref_kernels/kozykappa_gold-apex-v22-mass-prior-domain-evidence-layer/gold-apex-v22-mass-prior-domain-evidence-layer.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

src = ''.join(nb['cells'][0]['source'])
for line in src.split('\n')[10:50]:
    print(line)
