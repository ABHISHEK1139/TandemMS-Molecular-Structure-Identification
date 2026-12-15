import json
from pathlib import Path

# 1. raunakdey07 tail cells
nb_r = json.loads(Path("artifacts/scratch/kaggle_pulls/raunakdey07/casmi-26-multi-stage-retrieval.ipynb").read_text(encoding="utf-8"))
print("=== raunakdey07 cells 72..84 ===")
for i in range(72, len(nb_r["cells"])):
    c = nb_r["cells"][i]
    src = "".join(c.get("source", []))
    print(f"[{i:02d}] ({c['cell_type']}, {len(src.splitlines())}L): {src.splitlines()[0][:100] if src else ''}")
    if i == 84 or (c["cell_type"] == "markdown" and len(src) < 1000):
        print(src[:400])

# 2. Check banany338_0532 cells vs cosmorin 0.532
nb_b = json.loads(Path("artifacts/scratch/kaggle_pulls/banany338_0532/casmi26-0-532-explained-small-experiments.ipynb").read_text(encoding="utf-8"))
print("\n=== banany338_0532 markdown 00 and tail ===")
print("".join(nb_b["cells"][0]["source"])[:1500])
print("--- cell 42 ---")
print("".join(nb_b["cells"][42]["source"])[:1000])

# 3. Check all 26 sources across frozen_notebook + cells 0..42
fnb = json.loads(Path("artifacts/scratch/nb_0532_cells/cell_07_files/frozen_notebook.ipynb").read_text(encoding="utf-8"))
all_docs = {}
for p in sorted(Path("artifacts/scratch/nb_0532_cells").rglob("*")):
    if p.is_file() and p.name not in ("cell_07.py", "frozen_notebook.ipynb"):
        all_docs[str(p.relative_to("artifacts/scratch/nb_0532_cells"))] = p.read_text(encoding="utf-8", errors="ignore")
for i, c in enumerate(fnb["cells"]):
    all_docs[f"frozen_{i:02d}"] = "".join(c.get("source", []))

meta = json.loads(Path("artifacts/kaggle_v163_kernel/kernel-metadata.json").read_text(encoding="utf-8"))
# Map each dataset to likely search terms (slug + key files/patterns)
ds_terms = {
    "samartalwar/casmi-2026-spectral-library-massbankharmonized": ["massbankharmonized", "massbank", "harmonized"],
    "sanpier/casmi-spectrum-model-v1": ["casmi-spectrum-model-v1", "casmi_spectrum_model_v1"],
    "sanpier/catalogue-experiment-saner": ["catalogue-experiment-saner", "catalogue"],
    "taeyangg4/casmi26-extlib-gnps-full": ["extlib-gnps-full", "extlib", "gnps_full"],
    "dmitriigluzdov/casmi26-fold-safe-fpnet": ["fold-safe-fpnet", "fpnet_fold0"],
    "taeyangg4/casmi26-fr3to25-clean": ["fr3to25-clean", "fr_model.pt", "fragfeat.py"],
    "dmitriigluzdov/casmi26-natural-product-knowledge-table": ["natural-product-knowledge-table", "natural_products.parquet", "lotus_structure_genus"],
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark": ["natural-product-panel-benchmark", "panel_logits.npz"],
    "cosmorin/casmi26-neon-3neural-scorers": ["neon-3neural-scorers", "em_fpformer", "molgraph_2d_v2", "fragdiff_v2"],
    "dmitriigluzdov/casmi26-pubchem-popularity-prior": ["pubchem-popularity-prior", "pubchemlite_annotations.parquet", "pool_lsid.npy", "pc_lotus_refs.npy"],
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets": ["attributed-v4g", "casmi26-v2-pool", "casmi26-v3-models", "casmi26-v4b-models", "fpnet_full1", "dreams_np_mass"],
    "jnliang/casmi26-scorer-v10-fwdfrag": ["scorer-v10-fwdfrag", "v10_fwdfrag"],
    "jnliang/casmi26-scorer-v11-isomercross": ["scorer-v11-isomercross", "v11_isomercross"],
    "bgunshui/casmi26-scorer-v2-model": ["scorer-v2-model", "casmi26-scorer-v2-model"],
    "jnliang/casmi26-scorer-v7-crossphys": ["scorer-v7-crossphys", "final_crossphys.pt"],
    "jnliang/casmi26-scorer-v7-xinst": ["scorer-v7-xinst", "v7_g_xinst_final"],
    "ishankarnick/casmi-scorer-x1full": ["casmi-scorer-x1full", "x1full"],
    "ishankarnick/casmi26-vt0": ["casmi26-vt0", "vt_tfmask.npy", "vt_mass.npy"],
    "ishankarnick/casmi26-vtlp": ["casmi26-vtlp", "vt_lp_e1.npy", "vt_lp.npy"],
    "ishankarnick/casmi26-vtpid": ["casmi26-vtpid", "vt_pid.npy"],
    "ahmedberatozer/casmi26-glacier": ["casmi26-glacier", "gl_runner.py"],
    "ahmedberatozer/casmi26-iceberg": ["casmi26-iceberg", "ice_runner.py"],
    "jnliang/casmi26-scorer-v9-fwdfrag": ["scorer-v9-fwdfrag", "final_v9_fwdfrag.pt"],
    "metric/rdkit-2026-3-3-wheel": ["rdkit-2026-3-3-wheel", "rdkit-2026.3.3"],
    "ahmedberatozer/casmi26-dreamsfp-d2": ["dreamsfp-d2", "dreamsfp", "d2_tancos"],
    "popwenman/casmi26-scorer-train-v80": ["casmi26-scorer-train-v80"],
}

print("\n=== DETAILED SOURCE USAGE ===")
for ds, terms in ds_terms.items():
    found = {}
    for doc, txt in all_docs.items():
        matched = [t for t in terms if t in txt]
        if matched:
            found[doc] = matched
    print(f"{ds}:")
    if not found:
        print("  -> NOT REFERENCED ANYWHERE in 0.532 notebook!")
    else:
        for d, m in found.items():
            print(f"  -> {d}: {m}")
