import sys, json
sys.stdout.reconfigure(encoding='utf-8')

nb1 = json.load(open('artifacts/ref_kernels/bgunshui_0480/casmi26-480-neural-ensemble.ipynb', encoding='utf-8'))
nb2 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb', encoding='utf-8'))

print(f"bgunshui cells: {len(nb1['cells'])}, v68 cells: {len(nb2['cells'])}")

for i in range(min(len(nb1['cells']), len(nb2['cells']))):
    c1 = nb1['cells'][i]
    c2 = nb2['cells'][i]
    s1 = ''.join(c1['source'])
    s2 = ''.join(c2['source'])
    if s1 != s2:
        print(f"Cell {i} ({c1['cell_type']}): len1={len(s1)}, len2={len(s2)}")
        # print first different line
        l1 = s1.splitlines()
        l2 = s2.splitlines()
        for j in range(min(len(l1), len(l2))):
            if l1[j] != l2[j]:
                print(f"   First diff at line {j}:")
                print(f"   bgunshui: {l1[j][:80]}")
                print(f"   v68:      {l2[j][:80]}")
                break

