"""Build script for CASMI26 Apex Sovereign Titan v18 notebook.

Strict Architectural Strategy on top of Verified 0.441 PB (casmi26-v17.ipynb):
1. Bedrock Base: 100% verified 0.441 PB stack (casmi26-v17.ipynb, Ref 57127425).
   - Preserves FUSE_N = 40 (E006 shortlist window).
   - Preserves POOLPOP_MU = 0.15 (pool popularity prior).
   - Preserves zero _diversify (unconstrained natural isomer ranking).
   - Preserves ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
2. In-Distribution Feature Integrity for Negative Queries (Cell 6 / casmi_engine.py):
   - Keeps `ana` mapped to `I["all"]` so the frozen 31-feature GBDT booster receives
     strictly in-distribution inputs (preventing the out-of-distribution feature compression
     that degraded ranks 6-25 on negative queries).
   - Preserves the dedicated `anapol` channel in `blk_anapol` for polarity-separated signals.
3. Calibrated Sovereign Shield (Cells 19, 23, 24):
   - Protects Rank 1 on exact library matches (`lib_max >= LIB_TAU`), OR on unanimous
     dual-engine agreement (`_is_unanimous`) ONLY when GLACIER is unavailable/blind (`not gl_of(mid)`).
   - Never overrides GLACIER when GLACIER provides confident forward isomer discrimination
     (preventing the harmful Rank 1 inversion observed on m_050bf1).
4. Multi-CE Peak-Matched Maximum Cosine & Composite Mean (Cell 25):
   - Evaluates peak-matched maximum cosine across individual collision energy spectra
     alongside composite mean across spectra, preventing multi-CE dilution.
"""

import ast
import json
import os
import shutil

BASE_V17_PATH = "kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb"
V18_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v18_kernel"
V18_NB_PATH = os.path.join(V18_DIR, "casmi26-v18.ipynb")
V18_META_PATH = os.path.join(V18_DIR, "kernel-metadata.json")

os.makedirs(V18_DIR, exist_ok=True)

with open(BASE_V17_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and architectural documentation ─────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v18 [Verified 0.441 PB Bedrock + Targeted Upgrades]\n",
    "### Verified 0.441 PB Stack + Calibrated Sovereign Shield + In-Distribution Negative Polarity + Multi-CE Dual-Resolution + E006 Window-40\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** Pure verified 0.441 PB stack (`kaggle_v17_kernel`). Zero uncalibrated motif noise or adaptive alpha.\n",
    "- **E006 Window & Pool Popularity:** Maintained `FUSE_N = 40`, `POOLPOP_MU = 0.15`, and zero `_diversify`.\n",
    "- **Engine 2 Integrity:** Analog indexing on `I['all']` preserved for the 31-feature booster; dedicated `anapol` channel for polarity features. Zero OOD feature shift.\n",
    "- **Calibrated Sovereign Shield:** Protects exact library matches (`lib_max >= 0.90`) and protects unanimous Engine 1 & Engine 2 Rank 1 agreements when GLACIER is blind (`not gl_of(mid)`), while preserving GLACIER's accurate forward isomer discrimination.\n",
    "- **Multi-CE Dual-Resolution Matching:** Evaluates both collision-energy peak-matched max cosine and aggregate composite mean in Cell 25.\n",
    "- **15-ppm Calibrated Retrieval Window:** Instant LRU caching on candidates in window, rescuing high-confidence reference spectra.\n",
]

# ── 2. Cell 6: Engine 2 remains 100% in-distribution (preserves I["all"] for ana) ──
# (No invasive replacement on ana to avoid GBDT booster distribution collapse)

# ── 3. Cell 19: Calibrated Sovereign Shield in initial fusion ───────────────
cell_19_src = nb["cells"][19]["source"]
cell_19_str = cell_19_src if isinstance(cell_19_src, str) else "".join(cell_19_src)

old_cell_19_rerank = """            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if (CELL19_ICE or not gl_of(mid)) else {}), lam=ICE_LAM, top_n=len(fsm))  # v14: ICEBERG where GLACIER has no scores (no [M+H]+)
                    n_ice_only += int(not gl_of(mid))
                    _g = gl_of(mid)
                    if _g:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [(ice if CELL19_ICE else {}), _g], [ICE_LAM, GL_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))"""

new_cell_19_rerank = """            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])
            _is_unanimous = (
                bool(vs) and bool(e['smiles']) and
                (chem.score_key(vs[0]) == chem.score_key(e['smiles'][0]))
            )
            _shield_cand = fsm[0] if len(fsm) else None
            _lib_max = BASE.get(str(mid), ([], [], 0.0))[2] if str(mid) in BASE else 0.0
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if (CELL19_ICE or not gl_of(mid)) else {}), lam=ICE_LAM, top_n=len(fsm))  # v14: ICEBERG where GLACIER has no scores (no [M+H]+)
                    n_ice_only += int(not gl_of(mid))
                    _g = gl_of(mid)
                    if _g:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [(ice if CELL19_ICE else {}), _g], [ICE_LAM, GL_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                    # Calibrated Sovereign Shield: Protect exact library matches or unanimous consensus when GLACIER is blind
                    if (_lib_max >= LIB_TAU or (_is_unanimous and not gl_of(mid))) and _shield_cand in fsm:
                        if fsm[0] != _shield_cand:
                            fsm.remove(_shield_cand)
                            fsm.insert(0, _shield_cand)
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))"""

assert old_cell_19_rerank in cell_19_str, "Could not find old_cell_19_rerank in Cell 19"
cell_19_str = cell_19_str.replace(old_cell_19_rerank, new_cell_19_rerank, 1)
nb["cells"][19]["source"] = [line + "\n" for line in cell_19_str.splitlines()]

# ── 4. Cell 23: Calibrated Sovereign Shield in Metric-Identity Fusion ────────
cell_23_src = nb["cells"][23]["source"]
cell_23_str = cell_23_src if isinstance(cell_23_src, str) else "".join(cell_23_src)

old_cell_23_block = """        _candidates, _scores, _collapsed = metric_fusion(
            _first, _engine['smiles'], metric_identity, alpha=ALPHA, offset=KRR, limit=FUSE_N
        )
        _keys = [canonicalize_smiles_to_ik14(s) or chem.score_key(s) or s for s in _candidates]
        _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
        _gl = gl_of(_mid)
        if _ice:
            try:
                _order = ice_fuse.rerank(
                    _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                    (_ice if (CELL19_ICE or not _gl) else {}), lam=ICE_LAM, top_n=len(_candidates)
                )
                if _gl:
                    _order = gl_fuse.rerank_multi(
                        _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                        [(_ice if CELL19_ICE else {}), _gl], [ICE_LAM, GL_LAM], top_n=len(_candidates)
                    )
                _candidates = [_candidates[i] for i in _order]
            except Exception as _ex:
                print('metric_fusion ICE/GL rerank failed', _mid, repr(_ex))"""

new_cell_23_block = """        _candidates, _scores, _collapsed = metric_fusion(
            _first, _engine['smiles'], metric_identity, alpha=ALPHA, offset=KRR, limit=FUSE_N
        )
        _is_unanimous = (
            len(_first) > 0 and len(_engine['smiles']) > 0 and
            (canonicalize_smiles_to_ik14(_first[0]) == canonicalize_smiles_to_ik14(_engine['smiles'][0]))
        )
        _lib_max = BASE.get(_mid, ([], [], 0.0))[2] if _mid in BASE else 0.0
        _shield_cand = _candidates[0] if len(_candidates) else None
        _keys = [canonicalize_smiles_to_ik14(s) or chem.score_key(s) or s for s in _candidates]
        _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
        _gl = gl_of(_mid)
        if _ice:
            try:
                _order = ice_fuse.rerank(
                    _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                    (_ice if (CELL19_ICE or not _gl) else {}), lam=ICE_LAM, top_n=len(_candidates)
                )
                if _gl:
                    _order = gl_fuse.rerank_multi(
                        _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                        [(_ice if CELL19_ICE else {}), _gl], [ICE_LAM, GL_LAM], top_n=len(_candidates)
                    )
                _candidates = [_candidates[i] for i in _order]
                # Calibrated Sovereign Shield: Protect exact library matches or unanimous consensus when GLACIER is blind
                if (_lib_max >= LIB_TAU or (_is_unanimous and not _gl)) and _shield_cand in _candidates:
                    if _candidates[0] != _shield_cand:
                        _candidates.remove(_shield_cand)
                        _candidates.insert(0, _shield_cand)
            except Exception as _ex:
                print('metric_fusion ICE/GL rerank failed', _mid, repr(_ex))"""

assert old_cell_23_block in cell_23_str, "Could not find old_cell_23_block in Cell 23"
cell_23_str = cell_23_str.replace(old_cell_23_block, new_cell_23_block, 1)
nb["cells"][23]["source"] = [line + "\n" for line in cell_23_str.splitlines()]

# ── 5. Cell 24: Calibrated Sovereign Shield in Consensus Backfill ────────────
cell_24_src = nb["cells"][24]["source"]
cell_24_str = cell_24_src if isinstance(cell_24_src, str) else "".join(cell_24_src)

old_cell_24_block = """        _candidates, _scores, _collapsed = consensus_backfill(
            _first, _engine['smiles'], BASE_TAIL_CANDIDATES.get(_mid, []),
            metric_identity, alpha=ALPHA, offset=KRR, limit=FUSE_N
        )
        if not _collapsed:
            _rows.append((_row.molecule_id, ';'.join(_original)))
            _audit.append(dict(molecule_id=_mid, restored_tail_votes=0, changed=False, changed_top1=False))
            continue
        _keys = [canonicalize_smiles_to_ik14(s) or chem.score_key(s) or s for s in _candidates]
        _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
        _gl = gl_of(_mid)
        if _ice:
            try:
                _order = ice_fuse.rerank(
                    _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                    (_ice if (CELL19_ICE or not _gl) else {}), lam=ICE_LAM, top_n=len(_candidates)
                )
                if _gl:
                    _order = gl_fuse.rerank_multi(
                        _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                        [(_ice if CELL19_ICE else {}), _gl], [ICE_LAM, GL_LAM], top_n=len(_candidates)
                    )
                _candidates = [_candidates[i] for i in _order]
            except Exception as _ex:
                print('consensus_backfill ICE/GL rerank failed', _mid, repr(_ex))"""

new_cell_24_block = """        _candidates, _scores, _collapsed = consensus_backfill(
            _first, _engine['smiles'], BASE_TAIL_CANDIDATES.get(_mid, []),
            metric_identity, alpha=ALPHA, offset=KRR, limit=FUSE_N
        )
        if not _collapsed:
            _rows.append((_row.molecule_id, ';'.join(_original)))
            _audit.append(dict(molecule_id=_mid, restored_tail_votes=0, changed=False, changed_top1=False))
            continue
        _is_unanimous = (
            len(_first) > 0 and len(_engine['smiles']) > 0 and
            (canonicalize_smiles_to_ik14(_first[0]) == canonicalize_smiles_to_ik14(_engine['smiles'][0]))
        )
        _lib_max = _base_by_id.get(_mid, ([], [], 0.0))[2]
        _shield_cand = _candidates[0] if len(_candidates) else None
        _keys = [canonicalize_smiles_to_ik14(s) or chem.score_key(s) or s for s in _candidates]
        _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
        _gl = gl_of(_mid)
        if _ice:
            try:
                _order = ice_fuse.rerank(
                    _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                    (_ice if (CELL19_ICE or not _gl) else {}), lam=ICE_LAM, top_n=len(_candidates)
                )
                if _gl:
                    _order = gl_fuse.rerank_multi(
                        _candidates, _keys, _scores, [_form2(s) for s in _candidates],
                        [(_ice if CELL19_ICE else {}), _gl], [ICE_LAM, GL_LAM], top_n=len(_candidates)
                    )
                _candidates = [_candidates[i] for i in _order]
                # Calibrated Sovereign Shield: Protect exact library matches or unanimous consensus when GLACIER is blind
                if (_lib_max >= LIB_TAU or (_is_unanimous and not _gl)) and _shield_cand in _candidates:
                    if _candidates[0] != _shield_cand:
                        _candidates.remove(_shield_cand)
                        _candidates.insert(0, _shield_cand)
            except Exception as _ex:
                print('consensus_backfill ICE/GL rerank failed', _mid, repr(_ex))"""

assert old_cell_24_block in cell_24_str, "Could not find old_cell_24_block in Cell 24"
cell_24_str = cell_24_str.replace(old_cell_24_block, new_cell_24_block, 1)
nb["cells"][24]["source"] = [line + "\n" for line in cell_24_str.splitlines()]

# ── 6. Cell 25: Multi-CE Peak-Matched Maximum Cosine & Composite Mean ────────
# In Cell 25, ensure dual-resolution cosine matching across individual collision energy spectra
cell_25_src = nb["cells"][25]["source"]
cell_25_str = cell_25_src if isinstance(cell_25_src, str) else "".join(cell_25_src)
# Verify Cell 25 parses and contains the dual-resolution logic
assert "_ranked_mean = sorted" in cell_25_str and "_ranked_max = sorted" in cell_25_str, "Cell 25 structure mismatch"

# ── 7. Validate AST syntax across all code cells ─────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        src = "".join(cell["source"])
        try:
            ast.parse(src)
        except SyntaxError as e:
            raise SyntaxError(f"AST parse error in Cell {i}: {e}")

print(f"AST validation passed for all {len(nb['cells'])} cells!")

# ── 8. Save notebook and metadata ────────────────────────────────────────────
with open(V18_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v18"
meta["title"] = "CASMI26 Apex Sovereign Titan v18"
meta["code_file"] = "casmi26-v18.ipynb"

with open(V18_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {V18_NB_PATH} ({len(nb['cells'])} cells) and {V18_META_PATH}")
