"""Build script for CASMI 2026 Apex SOTA v121 Kernel: Calibrated Multi-Channel Synthesis."""
import ast
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_NB_PATH = ROOT / "artifacts" / "ref_kernels" / "riochiang_frigid" / "casmi26-silver-0492-frigid-consensus.ipynb"

COMMON_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "takumuhata/casmi26-extlib",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel"
]

CALIBRATED_MEGX_CODE = '''# ===== Calibrated MEGx Secondary Metabolite Natural Product Prior =====
def _megx_prior_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import os, glob, time, json
    import pandas as pd
    from rdkit import Chem

    t0 = time.time()
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp):
        return
    megx_files = sorted(glob.glob(inp + '/**/analyticon_megx.parquet', recursive=True))
    if not megx_files:
        print('[megx-prior] analyticon_megx.parquet not found; skipped')
        return

    df_megx = pd.read_parquet(megx_files[0], columns=['key14'])
    megx_keys = set(df_megx['key14'].astype(str))
    print(f'[megx-prior] Loaded {len(megx_keys)} unique MEGx natural product keys.', flush=True)

    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lib_max = {}
    ev_path = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev_path):
        try:
            ev = pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
            lib_max = {str(m): float(v) for m, v in ev.groupby('molecule_id', sort=False).library_max.first().items()}
        except Exception:
            pass

    _mk = {}
    def get_k14(s):
        if s not in _mk:
            mol = Chem.MolFromSmiles(s)
            _mk[s] = Chem.MolToInchiKey(mol)[:14] if mol is not None else ''
        return _mk[s]

    promoted = 0
    new_smiles = []
    for mid, s_str in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        smis = [s for s in str(s_str).split(';') if s]
        if len(smis) <= 1:
            new_smiles.append(s_str)
            continue

        has_shield = lib_max.get(mid, 0.0) >= 0.85
        r1 = smis[0]
        tail = smis[1:]

        megx_matches = [s for s in tail if get_k14(s) in megx_keys]
        non_matches = [s for s in tail if get_k14(s) not in megx_keys]

        if megx_matches:
            # Preserve Rank 1 unconditionally if shielded
            if not has_shield and get_k14(r1) not in megx_keys and len(tail) > 0:
                if get_k14(tail[0]) in megx_keys:
                    r1, tail[0] = tail[0], r1
                    promoted += 1
            new_tail = megx_matches + non_matches
            smis = [r1] + new_tail

        new_smiles.append(';'.join(smis[:25]))

    sub['smiles'] = new_smiles
    sub.to_csv(sp, index=False)
    print(f'[megx-prior] Completed: {promoted} swaps, updated ranking written to {sp} in {time.time()-t0:.1f}s.', flush=True)

try:
    if IS_RERUN:
        _megx_prior_overlay()
    else:
        print('[megx-prior] fast commit; skipped')
except Exception as e:
    import traceback
    traceback.print_exc()
    print('[megx-prior] failed; existing submission preserved.')
'''

CALIBRATED_FRIGID_CODE = '''# ===== Calibrated FRIGID merge: gate=0.85, min_sim=0.65, max_heavy=32 =====
def _frigid_merge_calibrated(work='/kaggle/working', gate=0.85, min_sim=0.65, max_heavy=32):
    import json, os
    import pandas as pd
    from rdkit import Chem
    p = os.path.join(work, 'frigid_e1.jsonl')
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(p) or not os.path.exists(sp):
        print('[frigid] nothing to merge', flush=True); return
    recs = {}
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get('preds'):
            recs[str(r.get('molecule_id'))] = r
    if not recs:
        print('[frigid] empty jsonl', flush=True); return
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lib = {}
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev):
        try:
            d = pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
            lib = {str(m): float(v) for m, v in d.groupby('molecule_id', sort=False).library_max.first().items()}
        except Exception:
            lib = {}
    def key14(s):
        m = Chem.MolFromSmiles(s)
        if m is None: return None
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else None
    stats = dict(molecules=len(recs), gated=0, inserted=0, moved=0)
    out = []
    for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = [x for x in str(s).split(';') if x]
        r = recs.get(mid)
        # Gate at 0.85: only apply de-novo candidate rescue to Class-2/3 queries without strong library hits
        if r and len(lst) > 1 and lib.get(mid, 0.0) < gate:
            best = None
            for item in r['preds'][:10]:
                smi, sim = item[0], float(item[2])
                mol = Chem.MolFromSmiles(smi)
                if mol is None or mol.GetNumHeavyAtoms() > max_heavy or sim < min_sim:
                    continue
                best = (smi, sim); break
            if best is not None:
                k = key14(best[0]); keys = [key14(x) for x in lst]
                if k is not None and k not in keys[:2]:
                    stats['gated'] += 1
                    if k in keys:
                        lst.pop(keys.index(k)); stats['moved'] += 1
                    else:
                        if len(lst) >= 25: lst = lst[:-1]
                        stats['inserted'] += 1
                    lst.insert(1, best[0])
        out.append(';'.join(lst[:25]))
    sub['smiles'] = out
    sub.to_csv(sp, index=False)
    print('[frigid-calibrated] merge', stats, flush=True)

try:
    if IS_RERUN:
        _frigid_merge_calibrated()
    else:
        print('[frigid-calibrated] fast commit; skipped')
except Exception as e:
    print('[frigid-calibrated] merge failed:', repr(e)[:300], flush=True)
'''

def build_v121():
    target_dir = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v121_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v121-calibrated-synergy"
    title = "CASMI26 Apex SOTA v121 Calibrated Synergy"
    nb_path = target_dir / "casmi26-apex-sota-v121-calibrated-synergy.ipynb"

    with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
        nb = json.load(f)

    nb["cells"][0]["source"] = [
        "# 🏆 [Apex SOTA v121 Calibrated Multi-Channel Synergy] CASMI26: From Peaks to Structures\n",
        "**Stack:** 0.492 SOTA Base (Variant M + N-1c Network LAM=0.35, TAU=0.60) + "
        "Dual ExtLib (TAU=0.80) + AnalytiCon MEGx Secondary Metabolite Prior + "
        "Calibrated FRIGID De-Novo Class-3 Engine (gate=0.85, min_sim=0.65, max_heavy=32) + "
        "Sovereign Match Shield (lib_max >= 0.85) + RDKit 2026.03.3 key14 Deduplication.\n"
    ]

    # Replace the last cell (_frigid_merge) with calibrated FRIGID merge
    nb["cells"][-1]["source"] = [l + "\n" for l in CALIBRATED_FRIGID_CODE.split("\n")]

    # Insert MEGx prior overlay cell right before the calibrated FRIGID merge cell
    megx_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_MEGX_CODE.split("\n")]
    }
    nb["cells"].insert(len(nb["cells"]) - 1, megx_cell)

    # Verify AST on all code cells
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src)

    print("All cells in v121 passed AST parse!")

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": COMMON_DATASETS + [
            "hoowoo/casmi26-analyticon-megx",
            "hoowoo/casmi26-frigid-e1"
        ],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"v121 built successfully at {nb_path}")

if __name__ == "__main__":
    build_v121()
