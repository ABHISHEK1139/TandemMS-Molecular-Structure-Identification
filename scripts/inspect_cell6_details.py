import json

nb = json.load(open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb', encoding='utf-8'))
c6 = ''.join(nb['cells'][6]['source'])

idx = c6.find("'casmi_engine.py':")
idx_end = c6.find("open(os.path.join(ENG_DIR, 'eng_runner.py')", idx)

casmi_engine_str = c6[idx:idx_end]
print("Found casmi_engine.py length:", len(casmi_engine_str))

# Search for GBDT, model loading, rank_train in casmi_engine
for line in casmi_engine_str.split('\\n'):
    if any(k in line for k in ['HistGradientBoosting', 'rank_', 'model', 'load', 'npz', 'pkl', 'train']):
        print("  Line:", line[:120])
