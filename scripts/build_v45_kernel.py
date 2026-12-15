import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v45_kernel'
os.makedirs(out_dir, exist_ok=True)

# Load verified v44 notebook (which scored 0.477)
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.484+ Top 10 SOTA] CASMI26 Apex SpectraForge SOTA v45 Grand Sovereign\n",
    "### SOTA 0.477 Frontier Base (MetFrag-Lite Fragment Leader on V2 + Golden Mid 0.80 RRF) + Sovereign Match Shield (lib_max >= 0.90) + Metric-Exact InChIKey14 Dedup & Slot Reclaim + 1-Slot Tail Challenge\n"
]

# Update Cell 1: Configuration
cell_1_src = ''.join(nb['cells'][1]['source'])
old_c1 = "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)"
new_c1 = """CUSTOM = dict(w_top=0.25, w_mid=0.80, rescue=1)
ENABLE_K14_DEDUP = True"""
assert old_c1 in cell_1_src, "Failed to find CUSTOM dict in Cell 1"
cell_1_src = cell_1_src.replace(old_c1, new_c1)

old_outsiders = "OUTSIDERS_PER_MOLECULE = 20"
new_outsiders = "OUTSIDERS_PER_MOLECULE = 25"
assert old_outsiders in cell_1_src, "Failed to find OUTSIDERS_PER_MOLECULE in Cell 1"
cell_1_src = cell_1_src.replace(old_outsiders, new_outsiders)

nb['cells'][1]['source'] = [line + '\n' for line in cell_1_src.splitlines()]

# Update Cell 15: Add InChIKey14 Deduplication & Slot Reclaiming after pxm_merge
cell_15_src = ''.join(nb['cells'][15]['source'])

target_merge_call = "new, counts = pxm_merge(*frames)"
assert target_merge_call in cell_15_src, "Failed to find pxm_merge call in Cell 15"

dedup_block = """new, counts = pxm_merge(*frames)

    # InChIKey14 Metric-Exact Deduplication & Slot Reclaiming
    if globals().get('ENABLE_K14_DEDUP', True):
        try:
            from rdkit import Chem
            from rdkit.Chem.MolStandardize import rdMolStandardize
            from functools import lru_cache

            te = rdMolStandardize.TautomerEnumerator()

            @lru_cache(maxsize=100000)
            def _to_k14(s):
                try:
                    m = Chem.MolFromSmiles(s)
                    if not m:
                        return ''
                    can = te.Canonicalize(m)
                    return Chem.MolToInchiKey(can)[:14]
                except Exception:
                    try:
                        return Chem.MolToInchiKey(m)[:14] if m else ''
                    except Exception:
                        return ''

            reclaimed_smiles = []
            dedup_swaps = 0
            for prim_s, c_s, v_s in zip(new.smiles, frames[2].smiles, frames[1].smiles):
                seen_k = set()
                res = []
                # 1. Primary order (PXM merged with Sovereign Shield)
                for s in prim_s.split(';'):
                    if not s: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if k: seen_k.add(k)
                        res.append(s)
                        if len(res) >= 25: break

                # 2. Backfill freed slots from CUSTOM and V2 if duplicate isomers were pruned
                if len(res) < 25:
                    for extra in (c_s, v_s):
                        for s in extra.split(';'):
                            if not s or s in res: continue
                            k = _to_k14(s)
                            if not k or k not in seen_k:
                                if k: seen_k.add(k)
                                res.append(s)
                                dedup_swaps += 1
                                if len(res) >= 25: break
                        if len(res) >= 25: break

                # 3. Fallback fill if still < 25
                if len(res) < 25:
                    for extra in (prim_s, c_s, v_s):
                        for s in extra.split(';'):
                            if s and s not in res:
                                res.append(s)
                                if len(res) >= 25: break
                        if len(res) >= 25: break

                reclaimed_smiles.append(';'.join(res[:25]))

            new['smiles'] = reclaimed_smiles
            counts['dedup_swaps'] = dedup_swaps
            print(f'InChIKey14 Deduplication: reclaimed {dedup_swaps} redundant isomer slots!')
        except Exception as dedup_err:
            print(f'Deduplication note: {dedup_err}; proceeding with raw PXM.')"""

cell_15_src = cell_15_src.replace(target_merge_call, dedup_block)
nb['cells'][15]['source'] = [line + '\n' for line in cell_15_src.splitlines()]

# Save v45 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v45-grand-sovereign.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v45-grand-sovereign",
  "title": "CASMI26 Apex SOTA v45 Grand Sovereign",
  "code_file": "casmi26-v45-grand-sovereign.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": ["gpu", "chemistry"],
  "dataset_sources": [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "enveda-CASMI26-molecule-id-mass-spectra"
  ],
  "model_sources": [],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435",
  "machine_shape": "NvidiaTeslaT4"
}

with open(os.path.join(out_dir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {out_dir}/ with casmi26-v45-grand-sovereign.ipynb and kernel-metadata.json")
