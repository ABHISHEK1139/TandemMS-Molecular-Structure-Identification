import json, os, sys, glob
sys.stdout.reconfigure(encoding='utf-8')

ref_dirs = [
    'artifacts/ref_kernels/ozertuu_0-485-sota-casmi26-from-peaks-to-structures',
    'artifacts/ref_kernels/rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487',
    'artifacts/ref_kernels/mohitnehete2005_casmi26-apex-500-sota-dual-neural-dual-mode',
    'artifacts/ref_kernels/zz3t3rn41_casmi26-peaks-to-structures-v2'
]

for rd in ref_dirs:
    print(f"\n=======================================================")
    print(f"ANALYZING: {rd}")
    print(f"=======================================================")
    nb_files = glob.glob(os.path.join(rd, '*.ipynb'))
    if not nb_files:
        print("No .ipynb found!")
        continue
    nb_path = nb_files[0]
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    print(f"File: {os.path.basename(nb_path)}, Cells: {len(nb['cells'])}")
    
    # Check Cell 0 title/description
    c0 = ''.join(nb['cells'][0]['source'])
    print("Header preview:\n", c0[:350].strip())
    
    # Search for extlib, mass prior, adducts, weights, tau
    print("\nKey code markers:")
    for idx, cell in enumerate(nb['cells']):
        src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        markers = []
        for kw in ['TAU', '0.8', '0.7', 'extlib', 'MASS_PEN', 'w_top', 'w_mid', 'dual', 'entropy', 'rerank']:
            if kw in src:
                markers.append(kw)
        if markers and cell['cell_type'] == 'code':
            lines = [l.strip() for l in src.split('\n') if any(m in l for m in ['TAU', 'w_top', 'w_mid', 'MASS_PEN', 'extlib', 'score', 'promo'])]
            if lines:
                print(f"  Cell {idx:02d} ({', '.join(set(markers))}): {lines[:3]}")
