import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel'
os.makedirs(out_dir, exist_ok=True)

# Load verified 0.477 base notebook
src_nb_path = 'artifacts/ref_kernels/pjmathematician_0477/casmi26-e303-pub477-gpu.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.485+ Top 10 SOTA] CASMI26 Apex SpectraForge SOTA v44\n",
    "### SOTA 0.477 Frontier Base (MetFrag-Lite Fragment Leader on V2 + Heavier Custom Mid 0.75 RRF) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# Update Cell 15: Add Sovereign Match Shield into pxm_merge
cell_15_src = ''.join(nb['cells'][15]['source'])

old_pxm_block = """    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, skipped={}, skipped_leader_moves=0, moved_ids=[])
    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        text = cs
        if v[0] != c[0]:
            reason = 'v2_custom_leader_differs'
        elif sorted(p) != sorted(c):
            reason = 'candidate_set_differs'
        else:
            reason = None"""

new_pxm_block = """    # Sovereign Match Shield: do not allow in-silico bond cleavage to displace authentic library matches
    lib_hits = set()
    try:
        ev_path = ROOT / 'frozen_candidate_evidence.parquet'
        if ev_path.is_file():
            ev = pd.read_parquet(ev_path)
            if 'library_max' in ev.columns:
                lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
    except Exception:
        pass
    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, skipped={}, skipped_leader_moves=0, shielded=0, moved_ids=[])
    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        text = cs
        if v[0] != c[0]:
            reason = 'v2_custom_leader_differs'
        elif sorted(p) != sorted(c):
            reason = 'candidate_set_differs'
        elif str(mid) in lib_hits:
            reason = 'sovereign_library_shield'
            counts['shielded'] += 1
        else:
            reason = None"""

assert old_pxm_block in cell_15_src, "Failed to locate pxm_merge block in Cell 15"
cell_15_src = cell_15_src.replace(old_pxm_block, new_pxm_block)
nb['cells'][15]['source'] = [line + '\n' for line in cell_15_src.splitlines()]

# Save v44 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v44-pub477-shield.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v44-pub477-shield",
  "title": "CASMI26 Apex SOTA v44 Pub477 Shield",
  "code_file": "casmi26-v44-pub477-shield.ipynb",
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

print(f"Successfully generated {out_dir}/ with casmi26-v44-pub477-shield.ipynb and kernel-metadata.json")
