import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

os.makedirs('kernels/05_baseline_private_0.290_to_0.354/kaggle_v34_kernel', exist_ok=True)

# Load verified v33 base notebook
with open('kernels/07_pending_and_unsubmitted/kaggle_v33_kernel/casmi26-v33.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.465+ Top 10] CASMI26 Apex SpectraForge SOTA v34\n",
    "### Dual-Gate PubChem Margin (rel>150 OR rel>130 & pop>=2.5) + Consensus Tail Backfill + Partial-GL Hybrid Co-Rerank + Enhanced E2R2 (Runner-Up Hedge) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# Update Cell 25: Add Consensus Tail Backfill and Hybrid GLACIER/ICEBERG Co-Rerank
cell_25_code = '''ALPHA, KRR = 0.6, 3.0
CELL19_ICE = False       # b421: cell-19 ICE contribution EXPLICITLY off.

from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF2
from rdkit import Chem as _Ch2


def _form2(s):
    try:
        return _CMF2(_Ch2.MolFromSmiles(s))
    except Exception:
        return s


def fuse2(v_smis, e_smis, e_keys, tail_candidates=None, lib_max=0.0, n=40):
    """Reciprocal rank fusion with Consensus Tail Backfill for weak-library queries."""
    sc, smi_of = {}, {}
    v_keys = set()
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r)
        smi_of.setdefault(k, s)
        v_keys.add(k)

    e_keys_set = set()
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r)
        smi_of.setdefault(k, s)
        e_keys_set.add(k)

    # Consensus Tail Backfill:
    # If a candidate ranked 26-60 by Engine 1 was ALSO independently found by Engine 2,
    # restore its Engine 1 reciprocal rank vote to reward two-engine agreement!
    if lib_max < LIB_TAU and tail_candidates:
        added = set()
        for r, s in enumerate(tail_candidates, 1):
            if r <= 25:
                continue
            k = chem.score_key(s) or s
            if k is None or k in v_keys or k not in e_keys_set or k in added:
                continue
            added.add(k)
            sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r)
            smi_of.setdefault(k, s)

    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]


PREFUSION_LISTS = {str(r.molecule_id): str(r.smiles).split(';') for r in pd.read_csv('submission.csv').itertuples(index=False)}
FUSION_OVERFLOW = {}
if ENG:
    v4 = pd.read_csv('submission.csv')
    changed = n_ice = 0
    out = []
    for mid, s in zip(v4.molecule_id, v4.smiles):
        vs = [x for x in s.split(';') if x and x != 'CCO']
        e = ENG.get(str(mid))
        if e and e['smiles']:
            _b_info = BASE.get(mid) or BASE.get(str(mid)) or ([], [], 0.0)
            _lib_max = float(_b_info[2]) if len(_b_info) > 2 else 0.0
            _tail = BASE_TAIL_CANDIDATES.get(str(mid), []) if isinstance(BASE_TAIL_CANDIDATES, dict) else []
            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'], tail_candidates=_tail, lib_max=_lib_max)
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if CELL19_ICE else {}), lam=ICE_LAM, top_n=len(fsm))
                    _g = gl_of(mid)
                    if _g:
                        # Hybrid GLACIER/ICEBERG: if GLACIER coverage is partial (<65%), blend [ice, _g]
                        _gl_cov = sum(1 for x in fsm if (x in _g or (chem.score_key(x) and chem.score_key(x) in _g)))
                        _use_hybrid = bool(_gl_cov < int(0.65 * max(1, len(fsm))))
                        _sim_dicts = [ice, _g] if _use_hybrid else [(ice if CELL19_ICE else {}), _g]
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], _sim_dicts, [ICE_LAM, GL_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))
            changed += int(bool(vs) and fsm[:1] != vs[:1])
            FUSION_OVERFLOW[str(mid)] = list(fsm[25:])
            vs = fsm[:25]
        out.append((mid, ';'.join(vs[:25]) if vs else 'CCO'))
    fs = pd.DataFrame(out, columns=['molecule_id', 'smiles'])
    assert len(fs) == len(v4) and fs.molecule_id.is_unique and fs.smiles.notna().all()
    assert fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    fs.to_csv('submission.csv', index=False)

print('V1 inference complete; applying separately audited final pass next.')
'''

nb['cells'][25]['source'] = [line + '\n' for line in cell_25_code.splitlines()]

# Save v34 notebook
nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v34_kernel/casmi26-v34.ipynb'
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v34",
  "title": "CASMI26 Apex SOTA v34",
  "code_file": "casmi26-v34.ipynb",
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

with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v34_kernel/kernel-metadata.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print('v34 kernel generated successfully in kaggle_v34_kernel/')
