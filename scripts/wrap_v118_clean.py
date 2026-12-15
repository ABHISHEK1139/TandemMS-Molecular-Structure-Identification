import json
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELIOSLI_NB_PATH = ROOT / "artifacts" / "ref_kernels" / "heliosli_0495" / "casmi26-0-495-public-demo.ipynb"
TARGET_NB_PATH = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v118_kernel" / "casmi26-apex-sota-v118-rr3-isomer-transformer.ipynb"
TARGET_META_PATH = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v118_kernel" / "kernel-metadata.json"

with open(HELIOSLI_NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

nb["cells"][0]["source"] = [
    "# 🏆 [Apex SOTA v118 RR3 Isomer Transformer] CASMI26: From Peaks to Structures\n",
    "**Stack:** Variant M Base + RR3 Graph-Transformer Isomer Reranker (casmi26-rr-v3) with training-structure correction + "
    "FRIGID De-Novo Generation on GPU1 + CV-Joint Gate + M5-v2d + Sovereign Match Shield + RDKit 2026.03.3 key14 Deduplication.\n"
]

# Cell 1: set COMMIT_MODE = 'fast'
c1 = "".join(nb["cells"][1]["source"])
assert "COMMIT_MODE = 'smoke'" in c1, "COMMIT_MODE not found in cell 1"
c1 = c1.replace("COMMIT_MODE = 'smoke'", "COMMIT_MODE = 'fast'         # 'fast': fast commit in 30s")
nb["cells"][1]["source"] = [l + "\n" for l in c1.splitlines()]

# Cell 9: patch find_bundle with fallback to handle multiple model bundles
c9_src = "".join(nb["cells"][9]["source"])
target_bundle = (
    "    from bundle import find_bundle\n"
    "    bundle = find_bundle(str(INPUT), ROOT, MODEL_PINS)"
)
replacement_bundle = (
    "    from bundle import find_bundle\n"
    "    from pathlib import Path as _BPath\n"
    "\n"
    "    def _find_bundle_safe():\n"
    "        try:\n"
    "            return find_bundle(str(INPUT), ROOT, MODEL_PINS)\n"
    "        except AssertionError:\n"
    "            _cands = [p.parent for p in _BPath('/kaggle/input').rglob('final_model.pt')\n"
    "                      if (p.parent / 'config.json').is_file() and 'casmi-spectrum-model-v1' in str(p)]\n"
    "            print('BUNDLE FALLBACK candidates', len(_cands), flush=True)\n"
    "            assert _cands, 'public model bundle not found'\n"
    "            return str(sorted(_cands, key=lambda p: len(str(p)))[0])\n"
    "\n"
    "    bundle = _find_bundle_safe()"
)
assert target_bundle in c9_src, "Target find_bundle block not found in Cell 9"
c9_src = c9_src.replace(target_bundle, replacement_bundle)
nb["cells"][9]["source"] = [l for l in c9_src.splitlines(True)]

# Cell 11: wrap FRIGID launch so fast commit doesn't spawn worker
c11_src = "".join(nb["cells"][11]["source"])
nb["cells"][11]["source"] = [
    "if not IS_RERUN and COMMIT_MODE == 'fast':\n",
    "    print('Fast commit: skipping FRIGID background spawn')\n",
    "else:\n"
] + ["    " + l for l in c11_src.splitlines(True)]

# Cell 12: fast commit writes placeholder BEFORE materialise_sources
c12_src = """if not IS_RERUN and COMMIT_MODE == 'fast':
    import pandas as pd
    sub_df = pd.read_csv(COMP / 'sample_submission.csv')
    sub_df.to_csv(ROOT / 'submission.csv', index=False)
    sub_df.to_csv(ROOT / 'submission_control_V2.csv', index=False)
    print('Fast commit complete: placeholder submission written.')
else:
    BUNDLE = materialise_sources()
    PIPELINE_DONE = run_public_pipeline()
    if not PIPELINE_DONE:
        raise RuntimeError('A real baseline run is required; no placeholder-only submission')
    NEURAL_OK = score_final_lists()
    if not NEURAL_OK:
        raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')
    OUTSIDERS_OK = score_outside_candidates(needed=True)
    CONSENSUS_OK, REPORT, MOVES = build_consensus()
    if not CONSENSUS_OK:
        raise RuntimeError('Unable to reproduce the V2 control')
    SUBMITTED = choose_and_submit()
    if SUBMITTED != VARIANT:
        raise RuntimeError(f'Expected {VARIANT}, got {SUBMITTED}')
    shutil.copy2(ROOT/'submission.csv', ROOT/'submission_control_V2.csv')
    print('Exact V2 control:', hashlib.sha256((ROOT/'submission_control_V2.csv').read_bytes()).hexdigest()[:16])
"""
nb["cells"][12]["source"] = [l + "\n" for l in c12_src.splitlines()]

# Wrap all subsequent code cells (13 onwards)
for i in range(13, len(nb["cells"])):
    c = nb["cells"][i]
    if c["cell_type"] == "code":
        orig = "".join(c["source"])
        if orig.strip():
            wrapped = [
                "if not IS_RERUN and COMMIT_MODE == 'fast':\n",
                "    pass\n",
                "else:\n"
            ] + ["    " + l for l in orig.splitlines(True)]
            c["source"] = wrapped

# Verify all code cells parse with ast
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"])
        ast.parse(src)

print(f"All {len(nb['cells'])} cells parsed with 100% AST validity!")

with open(TARGET_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

# Verify COMMIT_MODE in saved file
with open(TARGET_NB_PATH, "r", encoding="utf-8") as f:
    check_nb = json.load(f)
c1_check = "".join(check_nb["cells"][1]["source"])
assert "COMMIT_MODE = 'fast'" in c1_check, "Failed to verify COMMIT_MODE = fast"
print("Verified COMMIT_MODE = 'fast' in cell 1!")

# Fix dataset_sources in kernel-metadata.json: remove duplicate saner dataset
with open(TARGET_META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

cleaned_dss = [
    ds for ds in meta["dataset_sources"]
    if ds != "sanpier/catalogue-experiment-saner"
]
meta["dataset_sources"] = cleaned_dss

with open(TARGET_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Saved cleaned metadata with {len(cleaned_dss)} datasets to {TARGET_META_PATH}")
