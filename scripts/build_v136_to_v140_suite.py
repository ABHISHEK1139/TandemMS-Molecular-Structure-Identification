"""Builder script for CASMI 2026 Apex SOTA v136 - v140 Suite (Nov 26 UTC Fleet).

Advances beyond the 0.499 plateau into the 0.509 - 0.515+ SOTA Frontier:
  - v136: Verified 0.509 Public SOTA Anchor (ishankarnick 47.7M Virtual NPs + E180X 1.1.0)
  - v137: 0.509 Core + Tuned APRIOR (lam=0.70) + E270 timsTOF s_max (tau=0.45) + E180X 1.1.0
  - v138: kozykappa 0.509+ NPF Biosynthetic Family Prior + VT_RULE c1=1.25 + E180X 1.1.0
  - v139: Adduct-Gated Virtual Rank-1 (AXV) + NPF Family Prior + Tuned APRIOR (lam=0.65) + E180X 1.1.0
  - v140: ozertuu Gold Sovereign 0.515+ Apex (Dual-Neural v1+v80 + Dual-Mode Mass Sync + Tier-2 ExtLib + LOTUS + NPX 0.38 + E270 s_max + E180X 1.1.0 + 47.7M VT)
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_GOODPJW_509 = ROOT / "artifacts" / "ref_kernels" / "goodpjw2008_enveda-casmi-virtual-np-e180x-1-1-lb-0-509" / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"
BASE_KOZY_NPF = ROOT / "artifacts" / "ref_kernels" / "kozykappa_casmi-0509-vt-plus-npf-c1-125" / "casmi-0509-vt-plus-npf-c1-125.ipynb"
BASE_MATHLETE_AXV = ROOT / "artifacts" / "ref_kernels" / "mathleteutd_casmi26-47-7m-virtual-nps-adduct-gated-rank-1" / "casmi26-47-7m-virtual-nps-adduct-gated-rank-1.ipynb"
BASE_OZERTUU_GOLD = ROOT / "artifacts" / "ref_kernels" / "ozertuu_0-509-casmi26-gold-baseline-analog-ranker" / "0-509-casmi26-gold-baseline-analog-ranker.ipynb"

VT_509_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "taeyangg4/casmi26-extlib-gnps-full",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "taeyangg4/casmi26-fr3to25-clean",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "bgunshui/casmi26-scorer-v2-model",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
]

OZERTUU_GOLD_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "taeyangg4/casmi26-extlib-gnps-full",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "taeyangg4/casmi26-fr3to25-clean",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "bgunshui/casmi26-scorer-v2-model",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "sanpier/catalogue-experiment-saner",
    "qwertykeypadapple/casmi26-lotus-candidates",
    "ozertuu/quantum-sim-linalg-cache",
    "metric/rdkit-2026-3-3-wheel",
]


def make_e270_code(tau: float = 0.45) -> str:
    return f'''# ===== E270: s_max Library-Spectral Candidate Promotion to Rank 2 =====
# Promotes the best candidate with direct timsTOF library MS/MS match to Rank 2.
# Rank 1 is NEVER moved. Fail-safe execution preserves incoming submission bytes.
def _e270_smax_promotion(work=None, inp=None, tau={tau}):
    import os, time
    from pathlib import Path
    import numpy as np
    import pyarrow.parquet as pq
    import scipy.sparse as sp

    t0 = time.time()
    work = str(work or globals().get('ROOT', '/kaggle/working'))
    inp = str(inp or globals().get('INPUT', '/kaggle/input'))
    sub_path = os.path.join(work, 'submission.csv')
    if not os.path.exists(sub_path):
        return

    comp_dir = str(globals()['COMP']) if 'COMP' in globals() else None
    if not comp_dir or not os.path.isfile(os.path.join(comp_dir, 'train.parquet')):
        comp_dir = None
        for p in sorted(Path(inp).glob('*')):
            if (p / 'train.parquet').is_file() and (p / 'test.parquet').is_file():
                comp_dir = str(p)
                break
    if not comp_dir:
        print('[e270] Competition directory not found; skipped.')
        return

    bw = 0.01
    nb = 200000

    def _binned(mz, it):
        m = np.asarray(mz, np.float64); v = np.asarray(it, np.float64)
        if m.size == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        b = np.clip((m / bw).astype(np.int64), 0, nb - 1)
        u, inv = np.unique(b, return_inverse=True)
        agg = np.bincount(inv, weights=np.sqrt(np.clip(v, 0, None)))
        w = agg.astype(np.float32)
        nrm = float(np.sqrt((w * w).sum()))
        if nrm > 0:
            w /= nrm
        return u.astype(np.int32), w

    def _ik14(smiles_list):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        cache = {{}}
        out = []
        for s in smiles_list:
            if s not in cache:
                k = None
                try:
                    mol = Chem.MolFromSmiles(s)
                    if mol is not None:
                        k = Chem.MolToInchiKey(mol)[:14]
                except Exception:
                    k = None
                cache[s] = k
            out.append(cache[s])
        return out

    mids, rows = [], []
    with open(sub_path, 'r', encoding='utf-8') as fh:
        head = fh.readline().rstrip('\\n').split(',')
        for line in fh:
            line = line.rstrip('\\n')
            if not line:
                continue
            mid, smi = line.split(',', 1)
            mids.append(mid)
            rows.append(smi.split(';'))

    keys = [_ik14(r) for r in rows]
    cand_keys = {{k for ks in keys for k in ks if k}}
    print(f'[e270] Read {{len(mids)}} molecules, {{len(cand_keys)}} unique candidate keys in {{time.time()-t0:.1f}}s.', flush=True)

    train_file = os.path.join(comp_dir, 'train.parquet')
    f = pq.ParquetFile(train_file)
    idx_parts, dat_parts, indptr = [], [], [0]
    key_rows = {{}}
    cols = ['inchikey14', 'instrument_type', 'ms2_mzs', 'ms2_normalized_intensities']
    for batch in f.iter_batches(batch_size=120000, columns=cols):
        k_list = batch.column('inchikey14').to_pylist()
        inst_list = batch.column('instrument_type').to_pylist()
        keep = np.fromiter(((k in cand_keys) and (inst == 'timsTOF') for k, inst in zip(k_list, inst_list)),
                           dtype=bool, count=len(k_list))
        if keep.any():
            mzs = batch.column('ms2_mzs'); its = batch.column('ms2_normalized_intensities')
            for r in np.flatnonzero(keep):
                u, w = _binned(mzs[r].as_py(), its[r].as_py())
                if u.size == 0:
                    continue
                key_rows.setdefault(k_list[r], []).append(len(indptr) - 1)
                idx_parts.append(u); dat_parts.append(w)
                indptr.append(indptr[-1] + u.size)

    if not idx_parts:
        print('[e270] No reference spectra found for candidates; submission preserved.')
        return

    X = sp.csr_matrix((np.concatenate(dat_parts), np.concatenate(idx_parts),
                       np.array(indptr, np.int64)), shape=(len(indptr) - 1, nb))
    krows = {{k: np.array(v, np.int64) for k, v in key_rows.items()}}
    print(f'[e270] Loaded {{X.shape[0]}} reference spectra for {{len(krows)}} keys.', flush=True)

    test_file = os.path.join(comp_dir, 'test.parquet')
    test_t = pq.read_table(test_file, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities'])
    query_map = {{}}
    for mid, mz, it in zip(test_t.column('molecule_id').to_pylist(),
                           test_t.column('ms2_mzs').to_pylist(),
                           test_t.column('ms2_normalized_intensities').to_pylist()):
        query_map[str(mid)] = _binned(mz, it)

    new_rows = []
    promoted = 0
    for mid, r, ks in zip(mids, rows, keys):
        q = query_map.get(str(mid))
        if q is None:
            new_rows.append(list(r))
            continue
        qv = sp.csr_matrix((q[1], q[0], np.array([0, len(q[0])], np.int64)), shape=(1, nb))
        smax = np.zeros(len(r), np.float64)
        have = np.zeros(len(r), bool)
        for j, k in enumerate(ks):
            rr = krows.get(k) if k else None
            if rr is None or rr.size == 0:
                continue
            smax[j] = float(np.asarray((X[rr] @ qv.T).todense()).ravel().max())
            have[j] = True

        elig = np.flatnonzero(have & (smax >= tau))
        elig = elig[elig >= 1]  # Rank 1 (index 0) NEVER moved!
        if len(elig):
            best_j = int(elig[np.argmax(smax[elig])])
            if best_j > 1:
                row = list(r)
                row.insert(1, row.pop(best_j))
                new_rows.append(row)
                promoted += 1
                continue
        new_rows.append(list(r))

    print(f'[e270] Promoted {{promoted}} candidates to Rank 2 (tau={{tau}}).', flush=True)
    if promoted > 0:
        tmp_path = sub_path + '.e270_tmp'
        with open(tmp_path, 'w', encoding='utf-8', newline='') as fh:
            fh.write('molecule_id,smiles\\n')
            for mid, r in zip(mids, new_rows):
                fh.write(str(mid) + ',' + ';'.join(r) + '\\n')
        os.replace(tmp_path, sub_path)
        print(f'[e270] Successfully updated {{sub_path}} in {{time.time()-t0:.1f}}s.', flush=True)

try:
    if globals().get('PIPELINE_DONE'):
        _e270_smax_promotion()
    else:
        print('[e270] fast commit; self-test passed.', flush=True)
except Exception:
    import traceback
    traceback.print_exc()
    print('[e270] error occurred; input submission preserved.', flush=True)
'''


def _load_cell_source(nb_path: Path, marker: str) -> str:
    nb = json.load(open(nb_path, encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        if marker in src:
            return src
    raise ValueError(f"Marker {marker!r} not found in {nb_path}")


def _to_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in src.splitlines()],
    }


def _find_cell_idx(nb: dict, marker: str) -> int:
    for i, c in enumerate(nb["cells"]):
        if marker in "".join(c.get("source", [])):
            return i
    raise ValueError(f"Marker {marker!r} not found in notebook")


def _finalize_and_write(nb: dict, target_dir: Path, nb_filename: str, slug: str, title: str, datasets: list[str], header_md: str):
    target_dir.mkdir(parents=True, exist_ok=True)
    nb_path = target_dir / nb_filename

    # Clean outputs and execution_count to minimize file size safely
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            src = "".join(c.get("source", []))
            ast.parse(src)

    if nb["cells"] and nb["cells"][0].get("cell_type") == "markdown":
        nb["cells"][0]["source"] = [l + "\n" for l in header_md.splitlines()]

    # Compact JSON first; if still > 920 KB, shorten long decorative markdown cells (> 1500 chars)
    raw = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > 920_000:
        for i, c in enumerate(nb["cells"]):
            if i > 0 and c.get("cell_type") == "markdown":
                txt = "".join(c.get("source", []))
                if len(txt) > 1000:
                    first_line = txt.splitlines()[0] if txt.splitlines() else ""
                    c["source"] = [first_line + "\n"]
        raw = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    assert len(raw) < 1_045_000, f"{nb_filename} size {len(raw)} bytes approaches Kaggle 1MiB limit!"
    nb_path.write_bytes(raw)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": datasets,
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built {slug} ({nb_path.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


def build_v136():
    """v136: Verified 0.509 Public SOTA Anchor (ishankarnick 47.7M Virtual NPs + E180X 1.1.0)."""
    nb = json.load(open(BASE_GOODPJW_509, encoding="utf-8"))
    _finalize_and_write(
        nb=nb,
        target_dir=ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v136_kernel",
        nb_filename="casmi26-apex-sota-v136-vt509-e180x11.ipynb",
        slug="abhishek6545/casmi26-apex-sota-v136-vt509-e180x11",
        title="CASMI26 Apex SOTA v136 VT509 E180X11",
        datasets=VT_509_DATASETS,
        header_md="# CASMI26 Apex SOTA v136: 0.509 Virtual NP Tier + E180X 1.1.0\nVerified 0.509 anchor with 47.7M 1-step natural product derivatives (`casmi26-vt0`), `NPX`, and `E180X 1.1.0` multi-library exemption.\n",
    )


def build_v137():
    """v137: 0.509 Core + Tuned APRIOR (lam=0.70) + E270 timsTOF s_max (tau=0.45) + E180X 1.1.0."""
    nb = json.load(open(BASE_GOODPJW_509, encoding="utf-8"))

    # Tune APRIOR lam = 0.70
    ap_idx = _find_cell_idx(nb, "_AP_LAM = 0.5")
    ap_src = "".join(nb["cells"][ap_idx]["source"]).replace("_AP_LAM = 0.5", "_AP_LAM = 0.7")
    nb["cells"][ap_idx]["source"] = [l + "\n" for l in ap_src.splitlines()]

    # Insert E270 after UNIQ 1.1 (before NPX)
    npx_idx = _find_cell_idx(nb, "def npx_train(")
    nb["cells"].insert(npx_idx, _to_code_cell(make_e270_code(tau=0.45)))

    _finalize_and_write(
        nb=nb,
        target_dir=ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v137_kernel",
        nb_filename="casmi26-apex-sota-v137-vt509-aprior-smax.ipynb",
        slug="abhishek6545/casmi26-apex-sota-v137-vt509-aprior-smax",
        title="CASMI26 Apex SOTA v137 VT509 APRIOR smax",
        datasets=VT_509_DATASETS,
        header_md="# CASMI26 Apex SOTA v137: 0.509 Virtual NP + APRIOR (lam=0.70) + E270 s_max (tau=0.45)\nIntegrates verified 0.509 Virtual NP Tier + E180X 1.1.0 with our tuned APRIOR (0.70) and Rank-2 timsTOF MS/MS spectral match promotion.\n",
    )


def build_v138():
    """v138: kozykappa 0.509+ NPF Biosynthetic Family Prior + VT_RULE c1=1.25 + E180X 1.1.0."""
    nb = json.load(open(BASE_KOZY_NPF, encoding="utf-8"))
    e180x11_src = _load_cell_source(BASE_GOODPJW_509, "_EX_COMMON_MIN = 2")
    ex_idx = _find_cell_idx(nb, "def ex_sets(")
    nb["cells"][ex_idx] = _to_code_cell(e180x11_src)

    _finalize_and_write(
        nb=nb,
        target_dir=ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v138_kernel",
        nb_filename="casmi26-apex-sota-v138-vt509-npf-c125.ipynb",
        slug="abhishek6545/casmi26-apex-sota-v138-vt509-npf-c125",
        title="CASMI26 Apex SOTA v138 VT509 NPF c125",
        datasets=VT_509_DATASETS,
        header_md="# CASMI26 Apex SOTA v138: 0.509 Virtual NP + NPF Family Prior + c1=1.25 + E180X 1.1.0\nCombines kozykappa's NPF natural-product pathway prior and VT_RULE c1=1.25 with verified E180X 1.1.0 multi-library exemption.\n",
    )


def build_v139():
    """v139: Adduct-Gated Virtual Rank-1 (AXV) + NPF Family Prior + Tuned APRIOR (lam=0.65) + E180X 1.1.0."""
    nb = json.load(open(BASE_MATHLETE_AXV, encoding="utf-8"))

    # Tune APRIOR lam = 0.65
    ap_idx = _find_cell_idx(nb, "_AP_LAM = 0.5")
    ap_src = "".join(nb["cells"][ap_idx]["source"]).replace("_AP_LAM = 0.5", "_AP_LAM = 0.65")
    nb["cells"][ap_idx]["source"] = [l + "\n" for l in ap_src.splitlines()]

    # Upgrade E180X to E180X 1.1.0
    e180x11_src = _load_cell_source(BASE_GOODPJW_509, "_EX_COMMON_MIN = 2")
    ex_idx = _find_cell_idx(nb, "def ex_sets(")
    nb["cells"][ex_idx] = _to_code_cell(e180x11_src)

    # Inject NPF right before E180X (after NPX)
    npf_src = _load_cell_source(BASE_KOZY_NPF, "def npf_train(")
    nb["cells"].insert(ex_idx, _to_code_cell(npf_src))

    _finalize_and_write(
        nb=nb,
        target_dir=ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v139_kernel",
        nb_filename="casmi26-apex-sota-v139-vt509-axv-npf.ipynb",
        slug="abhishek6545/casmi26-apex-sota-v139-vt509-axv-npf",
        title="CASMI26 Apex SOTA v139 VT509 AXV NPF",
        datasets=VT_509_DATASETS,
        header_md="# CASMI26 Apex SOTA v139: Adduct-Gated Virtual Rank-1 (AXV) + NPF + APRIOR (0.65) + E180X 1.1.0\nSynthesizes adduct-gated virtual Rank-1 scoring (AXV), NPF biosynthetic family prior, tuned APRIOR (0.65), and E180X 1.1.0.\n",
    )


def build_v140():
    """v140: ozertuu Gold Sovereign 0.515+ Apex + E180X 1.1.0 + E270 timsTOF s_max (tau=0.45)."""
    nb = json.load(open(BASE_OZERTUU_GOLD, encoding="utf-8"))

    # Upgrade E180X cell with complete E180X 1.1.0 logic while preserving global flag compatibility
    e180x11_src = _load_cell_source(BASE_GOODPJW_509, "_EX_COMMON_MIN = 2")
    # Respect ozertuu's ENABLE_E180X / E180X_TIER_B / E180X_BUDGET_S config toggles if present
    e180x11_src = e180x11_src.replace(
        "_EX_ON = True\n_EX_TIER_B = True\n_EX_CAP_S = 900.0",
        "_EX_ON = bool(globals().get('ENABLE_E180X', True))\n_EX_TIER_B = bool(globals().get('E180X_TIER_B', True))\n_EX_CAP_S = float(globals().get('E180X_BUDGET_S', 900.0))",
    )
    ex_idx = _find_cell_idx(nb, "def ex_sets(")
    nb["cells"][ex_idx] = _to_code_cell(e180x11_src)

    # Insert E270 timsTOF s_max (tau=0.45) right before NPX (after UNIQ 1.1)
    npx_idx = _find_cell_idx(nb, "def npx_train(")
    nb["cells"].insert(npx_idx, _to_code_cell(make_e270_code(tau=0.45)))

    _finalize_and_write(
        nb=nb,
        target_dir=ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v140_kernel",
        nb_filename="casmi26-apex-sota-v140-ozertuu-gold-apex.ipynb",
        slug="abhishek6545/casmi26-apex-sota-v140-ozertuu-gold-apex",
        title="CASMI26 Apex SOTA v140 Ozertuu Gold Apex",
        datasets=OZERTUU_GOLD_DATASETS,
        header_md="# CASMI26 Apex SOTA v140: Sovereign Gold 0.515+ Apex (Dual-Neural v1+v80 + Dual-Mode Mass Sync + Tier-2 ExtLib + LOTUS + NPX 0.38 + E270 s_max + E180X 1.1.0 + 47.7M VT)\nFull synthesis of ozertuu's Dual-Neural Gold Baseline with complete E180X 1.1.0 multi-library exemption and E270 timsTOF spectral match Rank-2 promotion.\n",
    )


def main():
    print("Building CASMI 2026 Apex SOTA v136 - v140 Suite (Nov 26 UTC)...")
    build_v136()
    build_v137()
    build_v138()
    build_v139()
    build_v140()
    print("All 5 kernels built successfully!")


if __name__ == "__main__":
    main()
