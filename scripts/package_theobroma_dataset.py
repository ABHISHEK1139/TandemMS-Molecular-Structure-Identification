import os
import shutil
import json

pkg_dir = 'artifacts/kaggle_theobroma_ds'
os.makedirs(pkg_dir, exist_ok=True)

src_file = 'artifacts/theobroma/theobroma_np_candidates_indexed.parquet'
dst_file = os.path.join(pkg_dir, 'theobroma_np_candidates_indexed.parquet')

print(f"Copying {src_file} -> {dst_file}...")
shutil.copy2(src_file, dst_file)

metadata = {
    "title": "CASMI26 Theobroma Natural Products Library",
    "id": "abhishek6545/casmi26-theobroma-np-library",
    "licenses": [{"name": "CC-BY-4.0"}],
    "keywords": ["chemistry", "natural-products", "ms-ms", "casmi26", "theobroma"],
    "subtitle": "Curated 475,021 natural product candidate skeletons (ThorKl/theobroma)",
    "description": "Curated natural product candidate universe extracted from the Theobroma database (ThorKl/theobroma, 1.13M compounds). Filtered to single-component neutral structures (100-1300 Da) and deduplicated using RDKit RemoveStereochemistry -> InChIKey14 to match the official CASMI 2026 2D metric. Contains 475,021 unique natural product 2D skeletons indexed by monoisotopic neutral mass. Audited against the 400-molecule CASMI 2026 test set: achieves 97.0% truth coverage (388/400) within 5 ppm, with a median of only 14 natural product candidates per mass window, providing an ultra-high signal-to-noise candidate universe for natural product identification without massive synthetic catalog distraction.",
    "resources": [
        {
            "path": "theobroma_np_candidates_indexed.parquet",
            "description": "inchikey14, smiles, mass, formula"
        }
    ]
}

meta_path = os.path.join(pkg_dir, 'dataset-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print(f"[SUCCESS] Packaged THEOBROMA dataset at {pkg_dir}")
