"""Empirical Challenge and Stress-Testing Suite for Milestone 3 (Variation Kernels v90, v91, v92).

Author: Challenger 2 (teamwork_challenger_m3_2)
Canonical Python: C:\\Users\\ak612\\AppData\\Local\\Microsoft\\WindowsApps\\python.exe
"""
import ast
import json
from pathlib import Path
import textwrap
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

ROOT = Path(__file__).resolve().parent.parent

KERNELS = {
    'v90': {
        'dir': ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel',
        'nb_name': 'casmi26-apex-sota-v90-sovereign-shield.ipynb',
        'kernel_id': 'abhishek6545/casmi26-apex-sota-v90-sovereign-shield',
    },
    'v91': {
        'dir': ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v91_kernel',
        'nb_name': 'casmi26-apex-sota-v91-spectral-coherence.ipynb',
        'kernel_id': 'abhishek6545/casmi26-apex-sota-v91-spectral-coherence',
    },
    'v92': {
        'dir': ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel',
        'nb_name': 'casmi26-apex-sota-v92-frontier-consensus.ipynb',
        'kernel_id': 'abhishek6545/casmi26-apex-sota-v92-frontier-consensus',
    },
}


# ==============================================================================
# 1. AST Clean Parse Verification across All Variation Notebooks
# ==============================================================================
@pytest.mark.parametrize("vname,info", KERNELS.items())
def test_variation_notebooks_ast_clean(vname, info):
    """Verify that all variation notebooks exist and parse 100% cleanly with ast.parse."""
    nb_path = info['dir'] / info['nb_name']
    assert nb_path.is_file(), f"Variation notebook {nb_path} missing!"

    meta_path = info['dir'] / 'kernel-metadata.json'
    assert meta_path.is_file(), f"Metadata {meta_path} missing!"
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    assert meta['id'] == info['kernel_id']
    assert meta['code_file'] == info['nb_name']
    assert meta['enable_gpu'] is True

    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    assert len(nb.get('cells', [])) == 31, f"Notebook {vname} expected 31 cells, got {len(nb.get('cells', []))}"

    code_cells_checked = 0
    for idx, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'code':
            raw_src = cell.get('source', [])
            src = ''.join(raw_src) if isinstance(raw_src, list) else str(raw_src)
            clean_lines = [('# ' + l if l.strip().startswith(('%', '!')) else l) for l in src.splitlines()]
            clean_code = '\n'.join(clean_lines)
            try:
                ast.parse(clean_code)
                code_cells_checked += 1
            except SyntaxError as exc:
                pytest.fail(f"AST SyntaxError in {vname} cell {idx}: {exc}")

    assert code_cells_checked == 17, f"Expected exactly 17 code cells in {vname}, got {code_cells_checked}"


# ==============================================================================
# 2. Distinction & Laddered Hypothesis Invariant Assertions
# ==============================================================================
def test_variation_ladder_invariants_and_differentiation():
    """Verify that v90, v91, v92 are strictly distinct and embody laddered hypotheses."""
    v90 = json.loads((KERNELS['v90']['dir'] / KERNELS['v90']['nb_name']).read_text(encoding='utf-8'))
    v91 = json.loads((KERNELS['v91']['dir'] / KERNELS['v91']['nb_name']).read_text(encoding='utf-8'))
    v92 = json.loads((KERNELS['v92']['dir'] / KERNELS['v92']['nb_name']).read_text(encoding='utf-8'))

    # Check cell lengths
    assert len(v90['cells']) == len(v91['cells']) == len(v92['cells']) == 31

    c19_90 = ''.join(v90['cells'][19]['source'])
    c19_91 = ''.join(v91['cells'][19]['source'])
    c19_92 = ''.join(v92['cells'][19]['source'])

    c23_90 = ''.join(v90['cells'][23]['source'])
    c23_91 = ''.join(v91['cells'][23]['source'])
    c23_92 = ''.join(v92['cells'][23]['source'])

    c14_90 = ''.join(v90['cells'][14]['source'])
    c14_91 = ''.join(v91['cells'][14]['source'])
    c14_92 = ''.join(v92['cells'][14]['source'])

    # --- Common Core Safety Across All 3 Variations ---
    for name, c19, c23 in [('v90', c19_90, c23_90), ('v91', c19_91, c23_91), ('v92', c19_92, c23_92)]:
        # Clean 7 adducts
        for bad_adduct in ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+HCOO]-']:
            assert bad_adduct not in c19, f"{name}: water-loss adduct {bad_adduct} found in Cell 19!"
        assert "'[M+H]+': 1.007276" in c19
        assert "'[M+Cl]-': 34.969402" in c19

        # Zero Silver Tier (no Rank 2 insertion)
        assert 'TAU_SILVER' not in c23, f"{name}: TAU_SILVER found in Cell 23!"
        assert 'K_SILVER' not in c23, f"{name}: K_SILVER found in Cell 23!"
        assert 'hits_silver' not in c23
        assert 'promoted_silver' not in c23

        # Strict K_PEAKS >= 4 in search loop
        assert 'if n_matched >= K_PEAKS and cos > best_match[0]:' in c23
        assert 'K_PEAKS = 4' in c23

        # Hardened Sovereign Match Shield active
        assert 'is_shielded' in c23
        assert 'sovereign_mids' in c23
        assert 'shield_protected_count' in c23

        # Fixed audit dictionary
        assert "hits=hits_count" in c23
        assert "promoted=promoted_count" in c23

    # --- Differentiation 1: v90 vs v91 ---
    # v90: Conservative foundation: TAU_GOLD=0.85, no precursor centering, no multi-CE, equal neural weights
    assert 'TAU_GOLD = 0.85' in c23_90
    assert 'q_prec_cal' not in c23_90
    assert 'repro_peaks' not in c23_90
    assert '0.50 * _z' in c14_90 or '0.5 * _z' in c14_90

    # v91: Multi-spectrum coherence: TAU_GOLD=0.825, -1.5 ppm timsTOF precursor centering, multi-CE boost, dual outsider ensemble
    assert 'TAU_GOLD = 0.825' in c23_91
    assert 'q_prec_cal = q_prec * (1.0 - 1.5e-6)' in c23_91
    assert 'repro_peaks' in c23_91
    assert 'boost = 1.25' in c23_91
    assert '0.65 * _z' in c14_91 and '0.35 * _z' in c14_91
    assert 'score_outside_candidates' in c14_91

    # Assert v90 and v91 are distinct in Cell 14 and Cell 23
    assert c14_90 != c14_91, "v90 and v91 must differ in Cell 14!"
    assert c23_90 != c23_91, "v90 and v91 must differ in Cell 23!"

    # --- Differentiation 2: v91 vs v92 ---
    # v91 has tautomer_dedup = False
    assert 'Official RDKit 2026.03.3 Tautomer Canonical Deduplication' not in c23_91
    assert '_get_can_key14' not in c23_91

    # v92 has official RDKit 2026.03.3 Tautomer deduplication in Cell 23
    assert 'Official RDKit 2026.03.3 Tautomer Canonical Deduplication' in c23_92
    assert '_get_can_key14' in c23_92
    assert 'TautomerEnumerator()' in c23_92
    assert 'can_mol = _enumerator.Canonicalize(m)' in c23_92

    # Assert v91 and v92 are distinct in Cell 23
    assert c23_91 != c23_92, "v91 and v92 must differ in Cell 23!"


def test_v92_rrf_investigation_and_findings():
    """Empirical investigation into RRF parameterization in v92."""
    v92 = json.loads((KERNELS['v92']['dir'] / KERNELS['v92']['nb_name']).read_text(encoding='utf-8'))
    c4 = ''.join(v92['cells'][4]['source'])
    c12 = ''.join(v92['cells'][12]['source'])

    # Empirical finding: In v92 single-kernel consensus, RRF_OFFSET is 3.0 (from public 0.466 recipe)
    assert 'RRF_OFFSET = 3.0' in c4
    assert 'consensus.build_variants' in c12


# ==============================================================================
# 3. Tautomer Deduplication Stress Harness for v92
# ==============================================================================
@pytest.fixture(scope="module")
def tautomer_dedup_fn():
    """Extract and compile the exact Tautomer Deduplication logic from v92 Cell 23."""
    v92 = json.loads((KERNELS['v92']['dir'] / KERNELS['v92']['nb_name']).read_text(encoding='utf-8'))
    c23 = "".join(v92['cells'][23]['source'])

    start_marker = "# Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25)"
    end_marker = "res_df = sub.copy()"
    assert start_marker in c23 and end_marker in c23

    tautomer_block = c23[c23.index(start_marker):c23.index(end_marker)]
    # Skip the initial unindented comment line so textwrap.dedent correctly strips the 4-space indent
    code_lines = tautomer_block.splitlines()
    body_lines = [l for l in code_lines if l.strip() and not l.strip().startswith('# Official')]
    dedented_block = textwrap.dedent('\n'.join(body_lines))

    def dedup(new_smiles_list):
        scope = {
            'new_smiles_list': list(new_smiles_list),
            'sub': new_smiles_list,
        }
        exec(dedented_block, scope)
        return scope['new_smiles_list']

    return dedup


def test_tautomer_stress_rank1_preservation(tautomer_dedup_fn):
    """Stress Test 1: Rank 1 is unconditionally preserved, even if identical/tautomer to ranks 2-25."""
    # Rank 1 is 2-Pyridone, Rank 2 is 2-Hydroxypyridine (exact tautomer of Rank 1!)
    # Followed by 23 other unique molecules
    unique_alcohols = [f"C{'C'*i}O" for i in range(1, 24)]
    input_cands = ["O=C1NC=CC=C1", "Oc1ccccn1"] + unique_alcohols  # 25 total
    input_str = ";".join(input_cands)

    output_list = tautomer_dedup_fn([input_str])
    output_cands = output_list[0].split(";")

    # 1. Rank 1 must be exactly preserved
    assert output_cands[0] == "O=C1NC=CC=C1", "Rank 1 was modified or demoted!"

    # 2. Rank 2 (tautomer of Rank 1) must be pruned
    assert "Oc1ccccn1" not in output_cands, "Tautomer duplicate in Rank 2 was not pruned!"

    # 3. The first alcohol (previously Rank 3) must now be promoted to Rank 2
    assert output_cands[1] == unique_alcohols[0], "Downstream candidate was not elevated to fill pruned slot!"

    # 4. Total candidate count is 24 (25 - 1 pruned duplicate)
    assert len(output_cands) == 24
    assert len(output_cands) <= 25


def test_tautomer_stress_ranks_2_to_25_pruning(tautomer_dedup_fn):
    """Stress Test 2: Tautomeric duplicates appearing in ranks 2-25 are pruned, elevating downstream candidates."""
    # Rank 1: Benzene (c1ccccc1)
    # Rank 2: Acetone (CC(=O)C)
    # Rank 3: Prop-1-en-2-ol (CC(=C)O) -> Tautomer of Rank 2!
    # Rank 4: Acetamide (CC(=O)N)
    # Rank 5: Ethanimidic acid (CC(=N)O) -> Tautomer of Rank 4!
    # Followed by 20 unique alkanes
    alkanes = [f"C{'C'*i}" for i in range(1, 21)]  # 20 alkanes
    input_cands = ["c1ccccc1", "CC(=O)C", "CC(=C)O", "CC(=O)N", "CC(=N)O"] + alkanes  # 25 total
    input_str = ";".join(input_cands)

    output_list = tautomer_dedup_fn([input_str])
    output_cands = output_list[0].split(";")

    # Rank 1 preserved
    assert output_cands[0] == "c1ccccc1"

    # Rank 2 kept (Acetone)
    assert output_cands[1] == "CC(=O)C"

    # Prop-1-en-2-ol must be pruned
    assert "CC(=C)O" not in output_cands

    # Acetamide becomes Rank 3
    assert output_cands[2] == "CC(=O)N"

    # Ethanimidic acid must be pruned
    assert "CC(=N)O" not in output_cands

    # First alkane becomes Rank 4 (elevated by 2 full ranks!)
    assert output_cands[3] == alkanes[0]

    # Total remaining candidates: 25 - 2 = 23
    assert len(output_cands) == 23
    assert len(output_cands) <= 25


def test_tautomer_stress_all_tautomers(tautomer_dedup_fn):
    """Stress Test 3: Candidate list where all 25 candidates are tautomers of the same skeleton."""
    # 25 alternating keto-enol tautomers
    input_cands = ["CC(=O)C" if i % 2 == 0 else "CC(=C)O" for i in range(25)]
    input_str = ";".join(input_cands)

    output_list = tautomer_dedup_fn([input_str])
    output_cands = output_list[0].split(";")

    # Only Rank 1 survives; all other 24 are pruned as redundant tautomers
    assert len(output_cands) == 1
    assert output_cands[0] == "CC(=O)C"


def test_tautomer_stress_cap_at_25_and_oversized_input(tautomer_dedup_fn):
    """Stress Test 4: Oversized input (>25 candidates) with duplicates is properly pruned and capped at 25."""
    # 36 candidates: 5 pairs of tautomers followed by 31 unique alkanes
    pairs = [("CC(=O)C", "CC(=C)O"), ("CC(=O)N", "CC(=N)O")]
    alkanes = [f"C{'C'*i}" for i in range(1, 32)]
    input_cands = ["c1ccccc1", pairs[0][0], pairs[0][1], pairs[1][0], pairs[1][1]] + alkanes  # 36 total
    input_str = ";".join(input_cands)

    output_list = tautomer_dedup_fn([input_str])
    output_cands = output_list[0].split(";")

    # Duplicates pruned
    assert pairs[0][1] not in output_cands
    assert pairs[1][1] not in output_cands

    # Output strictly capped at 25
    assert len(output_cands) == 25


def test_tautomer_stress_adversarial_malformed_smiles(tautomer_dedup_fn):
    """Stress Test 5: Malformed SMILES strings, empty strings, and special characters do not crash."""
    adversarial_inputs = [
        "",  # Empty string
        "CCO",  # Single candidate
        "INVALID_SMILES_STRING_123;CC(=O)C;CC(=C)O;INVALID_SMILES_2",  # Malformed SMILES
        ";;;",  # Only separators
        "c1ccccc1;[N+](=O)([O-])[O-];c1ccccc1",  # Duplicate SMILES + inorganic
    ]

    for inp in adversarial_inputs:
        output_list = tautomer_dedup_fn([inp])
        assert isinstance(output_list, list)
        assert len(output_list) == 1
        out = output_list[0]
        if inp == "" or inp == ";;;":
            assert out == inp
        else:
            cands = [s for s in out.split(";") if s]
            assert len(cands) <= 25
