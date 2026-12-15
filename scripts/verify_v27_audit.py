import json

v22 = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb', 'r', encoding='utf-8'))
v27 = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v27_kernel/casmi26-v27.ipynb', 'r', encoding='utf-8'))

c6_22 = ''.join(v22['cells'][6]['source'])
c6_27 = ''.join(v27['cells'][6]['source'])

old_str = 'r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1)'
new_str = 'r["frag"] = np.maximum(F1, F2).max(1); r["frag_ad"] = F2.max(1)'

assert old_str in c6_22, "old_str not in v22"
assert new_str in c6_27, "new_str not in v27"
assert old_str not in c6_27, "old_str still in v27"

# Verify all other cells are 100% identical
for i in range(1, len(v22['cells'])):
    if i == 6:
        continue
    assert ''.join(v22['cells'][i]['source']) == ''.join(v27['cells'][i]['source']), f"Cell {i} mismatch!"

print("VERIFICATION SUCCESS: v27 is 100% identical to v22 except for the adduct-aware fragmentation fix in Cell 6.")
