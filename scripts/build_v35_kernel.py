import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

os.makedirs('kaggle_v35_kernel', exist_ok=True)

# Load verified v34 base notebook
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v34_kernel/casmi26-v34.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.470+ SOTA / Top 5] CASMI26 Apex SpectraForge SOTA v35\n",
    "### Single-Pass Proton-Frame [M+Na]+ GLACIER Normalization + Consensus Tail Backfill + Partial-GL Hybrid Co-Rerank + Dual-Gate PubChem Margin + Enhanced E2R2 Runner-Up + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# Update Cell 21: Add Single-Pass Proton-Frame [M+Na]+ GLACIER Normalization
cell_21_source = ''.join(nb['cells'][21]['source'])

old_gl_block = """    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))"""

new_gl_block = """    # v35 SOTA: GLACIER on [M+H]+ AND proton-frame normalized [M+Na]+ for molecules lacking [M+H]+
    SHIFT = -21.98194  # mass(H+) - mass(Na+)
    gl_items = []
    n_na_mols = 0
    for it in items:
        h_specs = [s for s in it['spectra'] if s.get('adduct') == '[M+H]+']
        if h_specs:
            gl_items.append(dict(it, spectra=h_specs))
        else:
            na_specs = []
            for sp in it['spectra']:
                if sp.get('adduct') == '[M+Na]+':
                    pairs = [(m + SHIFT, y) for m, y in zip(sp['mz'], sp['it']) if m + SHIFT >= 40.0]
                    if len(pairs) >= 8:
                        na_specs.append(dict(sp, mz=[p[0] for p in pairs], it=[p[1] for p in pairs],
                                             prec=float(sp['prec']) + SHIFT, adduct='[M+H]+'))
            if na_specs:
                gl_items.append(dict(it, spectra=na_specs))
                n_na_mols += 1
    print(f'v35 GLACIER [M+H]+ and Na-normalized: {len(gl_items)} of {len(items)} molecules ({n_na_mols} rescued via [M+Na]+)')"""

assert old_gl_block in cell_21_source, "Failed to locate GLACIER block in Cell 21"
cell_21_source = cell_21_source.replace(old_gl_block, new_gl_block)
nb['cells'][21]['source'] = [line + '\n' for line in cell_21_source.splitlines()]

# Save v35 notebook
nb_path = 'kaggle_v35_kernel/casmi26-v35.ipynb'
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v35",
  "title": "CASMI26 Apex SOTA v35",
  "code_file": "casmi26-v35.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": ["gpu", "chemistry"],
  "dataset_sources": [
    "prvsiyan/casmi26-ranker-features",
    "prvsiyan/casmi26-fp-models-v2",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "megayak/casmi26-simulated-ranker-rows",
    "ahmedberatozer/casmi26-fpnet-full1",
    "ahmedberatozer/casmi26-glacier",
    "ahmedberatozer/casmi26-iceberg",
    "ahmedberatozer/casmi26-pubchem-tier",
    "ahmedberatozer/casmi26-v2-pool",
    "ahmedberatozer/casmi26-v3-models",
    "ahmedberatozer/casmi26-v4b-models",
    "sergiomalv/casmi-chebi-lmsd-structures",
    "prvsiyan/coconut-casmi26-candidates",
    "hengck23/hengck23-dreams-enveda-casmi26",
    "metric/rdkit-2026-3-3-wheel",
    "eveliaveldrine/rdkit-wheels"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "enveda-CASMI26-molecule-id-mass-spectra"
  ],
  "model_sources": [],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
  "machine_shape": "NvidiaTeslaT4"
}

with open('kaggle_v35_kernel/kernel-metadata.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print('v35 kernel generated successfully in kaggle_v35_kernel/')
