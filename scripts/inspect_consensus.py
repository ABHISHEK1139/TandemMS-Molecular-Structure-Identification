import sys, json
sys.stdout.reconfigure(encoding='utf-8')
with open('artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for c in nb['cells']:
    src = ''.join(c.get('source', []))
    if 'def build_variants' in src or 'consensus.py' in src:
        print('=== Found Cell with consensus ===')
        for line in src.splitlines():
            if any(k in line.lower() for k in ['rescue', 'build_variants', 'outsider', 'w_mid', 'presets']):
                print('  ', line)
