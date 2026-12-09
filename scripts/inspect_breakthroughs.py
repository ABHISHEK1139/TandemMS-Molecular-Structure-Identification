import json
from pathlib import Path

def print_summary(slug, nb_file):
    p = Path('artifacts/ref_kernels') / slug / nb_file
    if not p.exists():
        print(slug, 'not found at', p)
        return
    with open(p, encoding='utf-8') as f:
        nb = json.load(f)
    print(f'=== {slug} ({len(nb.get("cells", []))} cells) ===')
    for i, c in enumerate(nb['cells']):
        src = ''.join(c.get('source', []))
        if any(w in src.lower() for w in ['uniq', 'probe', 'anchor', 'train_anchor', '0.495', '0.496', '0.498']):
            lines = [l.strip() for l in src.split('\n') if l.strip()]
            for l in lines[:2]:
                print(f'  [{c["cell_type"]} {i}]: {l[:110]}')

if __name__ == '__main__':
    print_summary('goodpjw2008_enveda-casmi-stack-uniq-probes-lb-0-495', 'enveda-casmi-stack-uniq-probes-lb-0-495.ipynb')
    print_summary('mathleteutd_anchors', 'casmi26-0-495-network-20-train-anchors.ipynb')
    print_summary('arsen123_casmi26-base495-public', 'casmi26-base495-public.ipynb')
