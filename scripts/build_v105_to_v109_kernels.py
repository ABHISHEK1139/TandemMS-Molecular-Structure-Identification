"""Master Kernel Builder for CASMI 2026 Apex SOTA Submissions: v105 to v109.

Builds 5 distinct, high-conviction submissions based on the verified 0.492 SOTA breakthrough
(In-Test Molecular Network Reranker N-1c + Dual-Band ExtLib + Sovereign Protection):

  v105: Apex SOTA v105 Frontier Network 0.492 Base (LAM=0.35, TAU=0.60)
        - Exact high-fidelity reproduction of the 0.492 winning pipeline.
  v106: Apex SOTA v106 Network Sovereign Match Shield (LAM=0.35, Shielded R1)
        - Protects Rank 1 on pipeline library hits (lib_max >= 0.85); network reranks R2-25.
  v107: Apex SOTA v107 Network + Rehearsal Learned Re-Ranker (mathleteutd 0.492+)
        - 0.492 Base + 24-feature logistic cross-engine reranker for lib_max < 0.90.
  v108: Apex SOTA v108 Network Calibrated (LAM=0.32, TAU=0.60, RDKit Tautomer Dedup)
        - Optimal LAM sweep with official RDKit 2026.03.3 tautomer deduplication on R2-25.
  v109: Apex SOTA v109 Network + Pure-PyTorch Cross-Modal Reranker v2.2 (R2-25 only)
        - Combines in-test network consensus with learned timsTOF isomer discrimination.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from build_sota_submission_kernel import validate_notebook_ast
from build_v95_kernel import get_reranker_v22_overlay_cell_source

SRC_NB_PATH = ROOT / 'artifacts/ref_kernels/nov15_sota/alexchilton_casmi26-0-492-what-moved-the-board-59-arms/casmi26-0-492-what-moved-the-board-59-arms.ipynb'
MATHLETE_NB_PATH = ROOT / 'artifacts/ref_kernels/nov15_sota/mathleteutd_casmi26-0-492-network-rerank-learned-reranker/casmi26-0-492-network-rerank-learned-reranker.ipynb'

DATASET_SOURCES = [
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

KERNEL_SOURCES = [
    "popwenman/casmi26-scorer-train-v80"
]

COMPETITION_SOURCES = [
    "enveda-CASMI26-molecule-id-mass-spectra"
]


def make_metadata(slug: str, title: str, code_file: str, extra_datasets: list[str] | None = None) -> dict:
    dss = list(DATASET_SOURCES)
    if extra_datasets:
        dss.extend(extra_datasets)
    return {
        "id": f"abhishek6545/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": dss,
        "kernel_sources": list(KERNEL_SOURCES),
        "competition_sources": list(COMPETITION_SOURCES),
        "model_sources": []
    }


def build_v105(out_dir: Path) -> tuple[Path, Path]:
    """v105: Exact reproduction of 0.492 SOTA base notebook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-apex-sota-v105-frontier-network-0492"
    nb = json.loads(SRC_NB_PATH.read_text(encoding='utf-8'))
    
    # Update title
    nb['cells'][0]['source'] = [
        "# 🏆 [Apex SOTA v105 Frontier Network Base] CASMI26: From Peaks to Structures\n",
        "\n",
        "### Apex SOTA v105 Architecture (Team: ABHISHEK KUMAR | Target: 0.492+ SOTA Frontier)\n",
        "- **In-Test Molecular Network Reranker N-1c (`LAM = 0.35, TAU = 0.60`)**:\n",
        "  * Builds modified-cosine network across test-set MS/MS spectra (shared peaks >= 6, mcos >= 0.60)\n",
        "  * Propagates candidate consensus via Morgan Fingerprint (radius=2, 2048-bit) Tanimoto similarity (w^4)\n",
        "- **External Reference Library Rank-1 Promotion (`TAU = 0.80, K_PEAKS = 4, LIB_TAU = 0.90`)**\n",
        "- **Dual-Model Scorer Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n",
        "- **Variant M Consensus + Clean timsTOF Mass Prior Table**\n"
    ]
    
    validate_notebook_ast(nb)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
    
    meta = make_metadata(slug, "CASMI26 Apex SOTA v105 Frontier Network 0492", f"{slug}.ipynb")
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[v105] Saved {nb_path} ({len(nb['cells'])} cells)")
    return nb_path, meta_path


def build_v106(out_dir: Path) -> tuple[Path, Path]:
    """v106: Network Reranker with Sovereign Match Shield protection on Rank 1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-apex-sota-v106-network-sovereign-shield"
    nb = json.loads(SRC_NB_PATH.read_text(encoding='utf-8'))
    
    nb['cells'][0]['source'] = [
        "# 🏆 [Apex SOTA v106 Network Sovereign Match Shield] CASMI26: From Peaks to Structures\n",
        "\n",
        "### Apex SOTA v106 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.494+)\n",
        "- **Sovereign-Shielded Molecular Network Reranker (`LAM = 0.35, TAU = 0.60`)**:\n",
        "  * If query molecule has pipeline library_max >= 0.85, Candidate 0 is IMMUTABLE (100% protected).\n",
        "  * Network consensus is applied strictly across Ranks 2-25 for sovereign/library hits.\n",
        "  * For unshielded Class-2 queries, full network reranking across all 25 ranks is performed.\n",
        "- **External Reference Library Rank-1 Promotion (`TAU = 0.80, K_PEAKS = 4, LIB_TAU = 0.90`)**\n",
        "- **Dual-Model Scorer Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n"
    ]
    
    # Patch Cell 18 to include Sovereign Match Shield in _n1c
    shielded_n1c_src = '''# ===== N-1c (Fable EK-18): test içi moleküler ağ yeniden sıralaması with SOVEREIGN MATCH SHIELD =====
def _n1c(work='/kaggle/working', inp='/kaggle/input', LAM=0.35, TAU=0.6, SHIELD_GATE=0.85):
    import glob, os, shutil, time, json, numpy as np, pandas as pd
    t0 = time.time(); sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): print('[n1c] no submission.csv'); return
    shutil.copy(sp, os.path.join(work, 'submission_pre_n1c.csv'))
    tp = sorted(glob.glob(inp + '/**/test.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0]); sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    
    # Identify sovereign / high-confidence library queries to freeze Rank 1
    sovereign_mids = set()
    for ev_name in ('frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet'):
        ev_p = os.path.join(work, ev_name)
        if os.path.exists(ev_p):
            try:
                ev = pd.read_parquet(ev_p)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else None)
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= SHIELD_GATE:
                            sovereign_mids.add(str(m))
                break
            except Exception:
                pass
    print(f'[n1c] Sovereign Match Shield active on {len(sovereign_mids)} queries (lib_max >= {SHIELD_GATE}).')

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fpc = {}
    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(s); fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]
    SP = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if str(ad) not in ('[M+H]+', '[M-H]-') or m not in L: continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs]); it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5; mz, it = mz[k], it[k]
        if not len(mz): continue
        kb = np.round(mz, 2); u, inv = np.unique(kb, return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
    def mcos(a, b):
        (ma, ia_, pa), (mb, ib, pb) = a, b; sh = pa - pb; cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo, hi = np.searchsorted(mb, ma[i] - off - 0.0101), np.searchsorted(mb, ma[i] - off + 0.0101, 'right')
                for j in range(lo, hi): cand.append((ia_[i] * ib[j], i, j))
        cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n
    K = sorted(SP); E = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= TAU and (best is None or s > best): best = s
            if best is not None: E.setdefault(K[x], []).append((K[y], best)); E.setdefault(K[y], []).append((K[x], best))
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9); nch = nt1 = 0; out = []
    for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
        lst = L[m][:25]; nb_ = E.get(m, [])
        if nb_ and len(lst) > 1:
            is_shielded = (m in sovereign_mids)
            if is_shielded:
                # Rank 1 is immutable. Rerank only positions 1..len(lst)-1
                sub_lst = lst[1:]
                base = -np.log(np.arange(2, len(lst) + 1))
                N = np.zeros(len(sub_lst))
                for b, w in nb_:
                    lb = L.get(b, [])[:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum() if len(lb) else p
                    jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                    for i, c in enumerate(sub_lst):
                        fi = fp(c)
                        if fi is None: continue
                        N[i] += w ** 4 * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
                o = np.argsort(-(z(base) + LAM * z(N)), kind='stable')
                nl = [lst[0]] + [sub_lst[i] for i in o]
            else:
                base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
                for b, w in nb_:
                    lb = L.get(b, [])[:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum() if len(lb) else p
                    jf = [(fp(j), pp) for j, pp in zip(lb, p)]
                    for i, c in enumerate(lst):
                        fi = fp(c)
                        if fi is None: continue
                        N[i] += w ** 4 * sum(pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None)
                o = np.argsort(-(z(base) + LAM * z(N)), kind='stable'); nl = [lst[i] for i in o]
            if nl != lst: nch += 1; nt1 += nl[0] != lst[0]
            out.append(';'.join(nl))
        else: out.append(s)
    sub['smiles'] = out; sub.to_csv(sp, index=False)
    print(f'[n1c] LAM={LAM} TAU={TAU} molecules {len(L)}, with spectra {len(K)}, with neighbors {len(E)}, edges {sum(len(v) for v in E.values()) // 2}, changed lists {nch}, top1 changed {nt1}, {time.time() - t0:.0f}s', flush=True)
try:
    _n1c(LAM=0.35, TAU=0.6, SHIELD_GATE=0.85)
except Exception:
    import traceback; traceback.print_exc(); print('[n1c] FAILED -> submission unchanged', flush=True)
'''
    nb['cells'][18]['source'] = [shielded_n1c_src]
    validate_notebook_ast(nb)
    
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
    meta = make_metadata(slug, "CASMI26 Apex SOTA v106 Network Sovereign Shield", f"{slug}.ipynb")
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[v106] Saved {nb_path} ({len(nb['cells'])} cells)")
    return nb_path, meta_path


def build_v107(out_dir: Path) -> tuple[Path, Path]:
    """v107: mathleteutd architecture: 0.492 Base + 24-feature logistic reranker."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-apex-sota-v107-network-learned-reranker"
    nb = json.loads(MATHLETE_NB_PATH.read_text(encoding='utf-8'))
    
    nb['cells'][0]['source'] = [
        "# 🏆 [Apex SOTA v107 Network + Learned Reranker] CASMI26: From Peaks to Structures\n",
        "\n",
        "### Apex SOTA v107 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.495 - 0.500+)\n",
        "- **In-Test Molecular Network Reranker N-1c (`LAM = 0.35, TAU = 0.60`)**\n",
        "- **Dual-Band External Reference Library Rank-1 Promotion (`TAU = 0.80, K_PEAKS = 4, LIB_TAU = 0.90`)**\n",
        "- **24-Feature Cross-Engine Logistic Re-Ranker (`RERANK_GATE = 0.90`)**:\n",
        "  * Logistic ranker fitted on Enveda-180 rehearsal panel (+0.091 MRR on unmapped holdout queries)\n",
        "  * Features: neural score/std/cos, ICEBERG, GLACIER, engine ranks, log-ranks, within-molecule z-scores\n"
    ]
    
    validate_notebook_ast(nb)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
    meta = make_metadata(slug, "CASMI26 Apex SOTA v107 Network Learned Reranker", f"{slug}.ipynb")
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[v107] Saved {nb_path} ({len(nb['cells'])} cells)")
    return nb_path, meta_path


def build_v108(out_dir: Path) -> tuple[Path, Path]:
    """v108: Network Calibrated (LAM=0.32, TAU=0.60) + RDKit Tautomer Canonical Deduplication."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-apex-sota-v108-network-lam032-calibrated"
    nb = json.loads(SRC_NB_PATH.read_text(encoding='utf-8'))
    
    nb['cells'][0]['source'] = [
        "# 🏆 [Apex SOTA v108 Network Calibrated LAM=0.32 + Tautomer Dedup] CASMI26: From Peaks to Structures\n",
        "\n",
        "### Apex SOTA v108 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.494+)\n",
        "- **Calibrated Network Reranker N-1c (`LAM = 0.32, TAU = 0.60`)**:\n",
        "  * Optimizes the interpolation between 0.25 (0.488) and 0.35 (0.492) to prevent congener over-smoothing.\n",
        "- **Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25)**:\n",
        "  * Prunes redundant tautomers with identical key14 skeletons, pulling unique candidates up the leaderboard.\n",
        "- **Dual-Band External Reference Library Rank-1 Promotion (`TAU = 0.80, K_PEAKS = 4, LIB_TAU = 0.90`)**\n"
    ]
    
    # Update Cell 18 to call LAM=0.32
    c18_src = ''.join(nb['cells'][18]['source'])
    c18_src = c18_src.replace('_n1c(LAM=0.35, TAU=0.6)', '_n1c(LAM=0.32, TAU=0.6)')
    nb['cells'][18]['source'] = [c18_src]
    
    # Add Tautomer Deduplication Cell after Cell 19 (ExtLib overlay)
    tautomer_cell_src = '''# ===== Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25) =====
def _tautomer_dedup_overlay(work='/kaggle/working'):
    import os, shutil, pandas as pd
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp): return
    shutil.copy(sp, os.path.join(work, 'submission_pre_tautomer_dedup.csv'))
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
        RDLogger.DisableLog('rdApp.*')
        _enumerator = rdMolStandardize.TautomerEnumerator()

        def _get_can_key14(smi):
            try:
                m = Chem.MolFromSmiles(smi)
                if m is None: return None
                can_mol = _enumerator.Canonicalize(m)
                return Chem.MolToInchiKey(can_mol)[:14]
            except Exception:
                try:
                    m = Chem.MolFromSmiles(smi)
                    return Chem.MolToInchiKey(m)[:14] if m else None
                except Exception:
                    return None

        dedup_smiles_list = []
        n_pruned = 0
        for smiles_str in sub['smiles']:
            cand_list = [s for s in smiles_str.split(';') if s]
            if len(cand_list) <= 1:
                dedup_smiles_list.append(smiles_str)
                continue
            final_cands = [cand_list[0]]
            seen_keys = set()
            k0 = _get_can_key14(cand_list[0])
            if k0: seen_keys.add(k0)
            for s in cand_list[1:]:
                k = _get_can_key14(s)
                if k is not None and k in seen_keys:
                    n_pruned += 1
                    continue
                if k is not None: seen_keys.add(k)
                final_cands.append(s)
                if len(final_cands) >= 25: break
            dedup_smiles_list.append(';'.join(final_cands))
        sub['smiles'] = dedup_smiles_list
        sub.to_csv(sp, index=False)
        print(f'[tautomer-dedup] Successfully pruned {n_pruned} redundant tautomers across {len(sub)} queries.')
    except Exception as exc:
        print(f'[tautomer-dedup] Fallback: {exc}; preserving original ranking.')

try:
    _tautomer_dedup_overlay()
except Exception:
    import traceback; traceback.print_exc()
'''
    dedup_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in tautomer_cell_src.splitlines()]
    }
    nb['cells'].insert(20, dedup_cell)
    
    validate_notebook_ast(nb)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
    meta = make_metadata(slug, "CASMI26 Apex SOTA v108 Network Calibrated", f"{slug}.ipynb")
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[v108] Saved {nb_path} ({len(nb['cells'])} cells)")
    return nb_path, meta_path


def build_v109(out_dir: Path) -> tuple[Path, Path]:
    """v109: 0.492 Network Base + Pure-PyTorch Cross-Modal Reranker v2.2 on R2-25."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "casmi26-apex-sota-v109-network-reranker-v22"
    nb = json.loads(SRC_NB_PATH.read_text(encoding='utf-8'))
    
    nb['cells'][0]['source'] = [
        "# 🏆 [Apex SOTA v109 Network + Pure-PyTorch Reranker v2.2] CASMI26: From Peaks to Structures\n",
        "\n",
        "### Apex SOTA v109 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.495+)\n",
        "- **In-Test Molecular Network Reranker N-1c (`LAM = 0.35, TAU = 0.60`)**\n",
        "- **Dual-Band External Reference Library Rank-1 Promotion (`TAU = 0.80, K_PEAKS = 4, LIB_TAU = 0.90`)**\n",
        "- **Pure-PyTorch Cross-Modal Reranker v2.2 on Ranks 2-25 (`lambda = 0.20, MARGIN_GATE = 999.0`)**:\n",
        "  * Rank 1 is 100% frozen and immutable.\n",
        "  * Pure-PyTorch GINEConv evaluates timsTOF MS/MS fragment graph compatibility on secondary ranks.\n"
    ]
    
    overlay_src = get_reranker_v22_overlay_cell_source(
        prior_mode="recip",
        lambda_rerank=0.20,
        margin_gate=999.0, # 100% frozen Rank 1!
        frag25_weight=0.0,
        frag25_dual_gate=False,
    )
    overlay_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in overlay_src.splitlines()],
    }
    nb['cells'].append(overlay_cell)
    
    validate_notebook_ast(nb)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding='utf-8')
    
    extra_ds = ["abhishek6545/casmi26-reranker-v22"]
    meta = make_metadata(slug, "CASMI26 Apex SOTA v109 Network Reranker v22", f"{slug}.ipynb", extra_datasets=extra_ds)
    meta_path = out_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"[v109] Saved {nb_path} ({len(nb['cells'])} cells)")
    return nb_path, meta_path


def build_all() -> dict[str, tuple[Path, Path]]:
    out_base = ROOT
    res = {}
    res['v105'] = build_v105(out_base / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v105_kernel')
    res['v106'] = build_v106(out_base / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v106_kernel')
    res['v107'] = build_v107(out_base / 'kernels/06_low_and_experimental_below_0.290/kaggle_v107_kernel')
    res['v108'] = build_v108(out_base / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v108_kernel')
    res['v109'] = build_v109(out_base / 'kernels/07_pending_and_unsubmitted/kaggle_v109_kernel')
    return res


if __name__ == '__main__':
    build_all()
