import sys, json, difflib
sys.stdout.reconfigure(encoding='utf-8')

nb_b = json.load(open('artifacts/ref_kernels/bgunshui_0480/casmi26-480-neural-ensemble.ipynb', encoding='utf-8'))
nb_68 = json.load(open('kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel/casmi26-v68-neural-ensemble-sovereign.ipynb', encoding='utf-8'))

print("=== Comparing bgunshui vs v68 ===")
# Look at Cell 10 of bgunshui vs Cell 10 of v68
src_b10 = ''.join(nb_b['cells'][10]['source'])
src_68_10 = ''.join(nb_68['cells'][10]['source'])
print(f"Cell 10 diff: len_b={len(src_b10)}, len_68={len(src_68_10)}")
if src_b10 != src_68_10:
    for line in difflib.unified_diff(src_b10.splitlines()[:50], src_68_10.splitlines()[:50], fromfile='bgunshui', tofile='v68'):
        print(line)

# Look at Cell 11 of bgunshui vs Cell 11 of v68
src_b11 = ''.join(nb_b['cells'][11]['source'])
src_68_11 = ''.join(nb_68['cells'][11]['source'])
print(f"\nCell 11 diff: len_b={len(src_b11)}, len_68={len(src_68_11)}")
if src_b11 != src_68_11:
    for line in difflib.unified_diff(src_b11.splitlines(), src_68_11.splitlines(), fromfile='bgunshui', tofile='v68'):
        print(line)

# Look at Cell 16 of bgunshui vs Cell 15 of v68
src_b16 = ''.join(nb_b['cells'][16]['source'])
src_68_15 = ''.join(nb_68['cells'][15]['source'])
print(f"\nFinal Layer diff (bgunshui 16 vs v68 15): len_b={len(src_b16)}, len_68={len(src_68_15)}")
