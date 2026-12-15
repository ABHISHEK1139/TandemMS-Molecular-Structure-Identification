import json, sys
sys.stdout.reconfigure(encoding='utf-8')

def main():
    nb = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v10_kernel/casmi26-v10.ipynb', encoding='utf-8'))
    print(f"Total cells: {len(nb['cells'])}")
    for i, c in enumerate(nb['cells']):
        lines = [l.strip() for l in c['source'] if l.strip()]
        hdr = lines[0] if lines else "EMPTY"
        ctype = c['cell_type']
        print(f"Cell {i:2d} ({ctype:8s}): {hdr[:75]}")

if __name__ == '__main__':
    main()
