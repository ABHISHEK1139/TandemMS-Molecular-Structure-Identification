from kaggle.api.kaggle_api_extended import KaggleApi
from pathlib import Path
import json

api = KaggleApi()
api.authenticate()

targets = [
    'kozykappa/casmi26-lb-0-505',
    'ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products'
]

for ref in targets:
    try:
        dest = Path('artifacts/ref_kernels') / ref.replace('/', '_')
        dest.mkdir(parents=True, exist_ok=True)
        api.kernels_pull(ref, str(dest))
        print(f'Pulled {ref} -> {dest}')
    except Exception as e:
        print(f'Error pulling {ref}: {e}')

# Inspect markdown cells of voidhydra and pulled kernels
for p in Path('artifacts/ref_kernels').glob('*'):
    if any(k in p.name.lower() for k in ['voidhydra', 'kozykappa', 'ishankarnick', 'xinghe']):
        ipynbs = list(p.glob('*.ipynb'))
        if ipynbs:
            nb = json.load(open(ipynbs[0], encoding='utf-8'))
            print(f"\n=================== {ipynbs[0].name} ===================")
            for c in nb.get('cells', []):
                if c.get('cell_type') == 'markdown':
                    text = "".join(c.get('source', []))
                    if any(w in text.lower() for w in ['lb', '0.5', 'mrr', 'summary', 'what this is', 'table', 'method']):
                        lines = [l for l in text.splitlines() if l.strip()]
                        print("\n".join(lines[:10]))
                        print("---")
