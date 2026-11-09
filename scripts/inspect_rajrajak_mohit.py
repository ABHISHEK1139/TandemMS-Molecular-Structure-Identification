import json, os, sys, glob
sys.stdout.reconfigure(encoding='utf-8')

for name in ['rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487', 'mohitnehete2005_casmi26-apex-500-sota-dual-neural-dual-mode']:
    path = os.path.join('artifacts/ref_kernels', name)
    nb_file = glob.glob(os.path.join(path, '*.ipynb'))[0]
    print(f"\n==========================================")
    print(f"FILE: {name}")
    with open(nb_file, encoding='utf-8') as f:
        nb = json.load(f)
    print("CELL 0:")
    print(''.join(nb['cells'][0]['source'])[:500])
    print("\nCELL 22 or 23 or 24 (ExtLib overlay):")
    for i, c in enumerate(nb['cells']):
        src = ''.join(c['source'])
        if 'extlib' in src.lower() or 'tau' in src.lower() or 'cosine' in src.lower():
            if 'def calc_cosine' in src or 'TAU' in src or 'extlib' in src:
                print(f"--- Cell {i} ---")
                print(src[:600])
