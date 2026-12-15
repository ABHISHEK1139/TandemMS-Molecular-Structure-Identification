"""Integrity, AST validity, and invariant verification for Sovereign Match Shield and v90-v92 kernels."""
import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

SCRIPTS = [
    ROOT / 'scripts' / 'build_sota_submission_kernel.py',
    ROOT / 'scripts' / 'build_v90_kernel.py',
    ROOT / 'scripts' / 'build_v91_kernel.py',
    ROOT / 'scripts' / 'build_v92_kernel.py',
    ROOT / 'kaggle_submission_kernel' / 'submission_script.py',
]

KERNELS = [
    ('kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel', 'casmi26-apex-sota-v90-sovereign-shield.ipynb', 'abhishek6545/casmi26-apex-sota-v90-sovereign-shield'),
    ('kernels/05_baseline_private_0.290_to_0.354/kaggle_v91_kernel', 'casmi26-apex-sota-v91-spectral-coherence.ipynb', 'abhishek6545/casmi26-apex-sota-v91-spectral-coherence'),
    ('kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel', 'casmi26-apex-sota-v92-frontier-consensus.ipynb', 'abhishek6545/casmi26-apex-sota-v92-frontier-consensus'),
]


@pytest.mark.parametrize("script_path", SCRIPTS)
def test_python_scripts_ast(script_path):
    """Verify that all python builder and generated scripts parse cleanly."""
    assert script_path.is_file(), f"Missing script {script_path}"
    code = script_path.read_text(encoding='utf-8')
    try:
        ast.parse(code)
    except SyntaxError as e:
        pytest.fail(f"AST SyntaxError in {script_path.name}: {e}")


@pytest.mark.parametrize("kernel_dir,nb_name,expected_id", KERNELS)
def test_notebook_metadata_and_ast(kernel_dir, nb_name, expected_id):
    """Verify notebook existence, metadata properties, and AST parsing across all code cells."""
    meta_path = ROOT / kernel_dir / 'kernel-metadata.json'
    assert meta_path.is_file(), f"Missing {meta_path}"
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    assert meta['id'] == expected_id
    assert meta['code_file'] == nb_name
    assert meta['enable_gpu'] is True
    assert meta['kernel_type'] == 'notebook'

    nb_path = ROOT / kernel_dir / nb_name
    assert nb_path.is_file(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding='utf-8'))

    # Verify all code cells parse with ast.parse
    for idx, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'code':
            src = ''.join(cell.get('source', [])) if isinstance(cell.get('source'), list) else str(cell.get('source', ''))
            clean_lines = [('# ' + l if l.strip().startswith(('%', '!')) else l) for l in src.splitlines()]
            try:
                ast.parse('\n'.join(clean_lines))
            except SyntaxError as e:
                pytest.fail(f"AST SyntaxError in {nb_name} cell {idx}: {e}")


@pytest.mark.parametrize("kernel_dir,nb_name,_", KERNELS)
def test_sovereign_shield_invariants(kernel_dir, nb_name, _):
    """Verify exact Sovereign Match Shield invariants across Cell 19 and Cell 23."""
    nb_path = ROOT / kernel_dir / nb_name
    nb = json.loads(nb_path.read_text(encoding='utf-8'))

    # 1. Cell 19: Clean 7-adduct table (reverting water-loss adduct additions)
    c19 = ''.join(nb['cells'][19]['source'])
    for bad_adduct in ['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+HCOO]-']:
        assert bad_adduct not in c19, f"Destructive adduct {bad_adduct} found in Cell 19 of {nb_name}"
    assert "'[M+H]+': 1.007276" in c19
    assert "'[M+Cl]-': 34.969402" in c19

    # 2. Cell 23: Complete abolition of destructive Silver Tier
    c23 = ''.join(nb['cells'][23]['source'])
    assert 'TAU_SILVER' not in c23, f"TAU_SILVER unexpectedly found in {nb_name}"
    assert 'K_SILVER' not in c23, f"K_SILVER unexpectedly found in {nb_name}"
    assert 'hits_silver' not in c23, f"hits_silver unexpectedly found in {nb_name}"
    assert 'promoted_silver' not in c23, f"promoted_silver unexpectedly found in {nb_name}"

    # 3. Cell 23: Strict K_PEAKS >= 4 in search loop
    assert 'if n_matched >= K_PEAKS and cos > best_match[0]:' in c23, (
        f"Search loop in {nb_name} does not enforce strict K_PEAKS >= 4"
    )

    # 4. Cell 23: Hardened Sovereign Match Shield active
    assert 'is_shielded' in c23
    assert 'sovereign_mids' in c23
    assert 'shield_protected_count' in c23

    # 5. Cell 23: Fixed NameError bug in audit dict
    assert "hits=hits_count" in c23
    assert "promoted=promoted_count" in c23
