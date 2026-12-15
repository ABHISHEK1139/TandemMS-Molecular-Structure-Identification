import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding='utf-8')

def test_v50_generated_files():
    # 1. Verify files exist
    nb_path = Path('kernels/05_baseline_private_0.290_to_0.354/kaggle_v50_kernel/casmi26-v50-depth3-unclamped.ipynb')
    meta_path = Path('kernels/05_baseline_private_0.290_to_0.354/kaggle_v50_kernel/kernel-metadata.json')
    assert nb_path.is_file(), f"Missing {nb_path}"
    assert meta_path.is_file(), f"Missing {meta_path}"

    # 2. Check metadata fields
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    assert meta['id'] == 'abhishek6545/casmi26-apex-sota-v50-depth3-unclamped'
    assert meta['code_file'] == 'casmi26-v50-depth3-unclamped.ipynb'
    assert meta['enable_gpu'] is True
    assert meta['enable_internet'] is False

    # 3. Load notebook and verify cell contents
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    assert len(nb['cells']) == 22

    # Check Cell 10 contains unclamped filter and max_breaks=3
    c10_src = nb['cells'][10]['source']
    if isinstance(c10_src, list):
        c10_src = ''.join(c10_src)

    assert "max_breaks=3," in c10_src
    assert "dict(DEFAULT_CFG, max_breaks=2, w2=1.0," in c10_src
    assert "if margin < 0.060: continue" in c10_src
    assert "oldmargin<.028" not in c10_src
    assert "oldmargin < .028" not in c10_src
    assert "if mol_formula(s)!=anchor:continue" in c10_src

    # Execute Cell 10 definitions in isolated environment
    loc = {}
    tmp_code_dir = Path("tmp_p2s_code")
    tmp_code_dir.mkdir(exist_ok=True)
    exec('from pathlib import Path\nROOT = Path(".")\nCODE = Path("tmp_p2s_code")\n' + c10_src, loc)

    frag_path = Path('frag_rescore.py')
    post_path = tmp_code_dir / 'parallax_physical.py'
    assert frag_path.is_file(), "frag_rescore.py not created"
    assert post_path.is_file(), "parallax_physical.py not created"

    # 4. Smoke test frag_rescore on real molecule with 3 bond breaks
    sys.path.insert(0, str(Path(".").resolve()))
    sys.path.insert(0, str(tmp_code_dir.resolve()))
    import frag_rescore as frag
    import parallax_physical as post

    cfg_def = frag.resolve_cfg()
    assert cfg_def['max_breaks'] == 3, f"Expected max_breaks=3, got {cfg_def['max_breaks']}"
    assert cfg_def['w3'] == 0.3, f"Expected w3=0.3, got {cfg_def['w3']}"

    cfg_base = frag.resolve_cfg(frag.BASELINE_CFG)
    assert cfg_base['max_breaks'] == 2, f"Expected BASELINE_CFG max_breaks=2, got {cfg_base['max_breaks']}"

    # Test scoring a molecule
    # Aspirin: CC(=O)Oc1ccccc1C(=O)O
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    dummy_spectra = [{
        'mz': np.array([121.029, 137.024, 163.039, 181.050]),
        'it': np.array([0.5, 0.8, 0.4, 1.0]),
        'adduct': '[M+H]+',
        'prec': 181.050,
        'mode': 1
    }]
    score_opt = frag.score_molecule(dummy_spectra, [smiles])
    assert len(score_opt) == 1 and score_opt[0] is not None and score_opt[0] > 0
    print(f"frag_rescore test score: {score_opt[0]:.4f}")

    # 5. Smoke test decision in parallax_physical with synthetic data
    # Create two isomers with same formula
    # Isomer 1 (leader): CC(=O)Oc1ccccc1C(=O)O (Aspirin, C9H8O4)
    # Isomer 2 (contender): O=C(O)c1ccc(OC(=O)C)cc1 (4-acetoxybenzoic acid, C9H8O4)
    # Isomer 3 (different formula): c1ccccc1 (Benzene, C6H6)
    s_leader = "CC(=O)Oc1ccccc1C(=O)O"
    s_contender = "O=C(O)c1ccc(OC(=O)C)cc1"
    s_diff_formula = "c1ccccc1"

    anchor = post.mol_formula(s_leader)
    assert anchor == post.mol_formula(s_contender)
    assert anchor != post.mol_formula(s_diff_formula)

    # Test decision logic
    control = [s_leader, s_contender, "CCC(=O)O"]
    listed = pd.DataFrame([
        {'smiles': s_leader, 'metric_key': 'k1', 'processed': True, 'neural_ok': True, 'neural_score': 0.50, 'neural_cos': 0.60, 'neural_fp': 0.40, 'baseline_rank': 1, 'library_max': 0.10, 'engine2_rank': 2, 'pubchem_rank': 2, 'main_rank': 2, 'ice': 0.5, 'gl': 0.5},
        {'smiles': s_contender, 'metric_key': 'k2', 'processed': True, 'neural_ok': True, 'neural_score': 0.65, 'neural_cos': 0.65, 'neural_fp': 0.42, 'baseline_rank': 2, 'library_max': 0.10, 'engine2_rank': 1, 'pubchem_rank': 1, 'main_rank': 1, 'ice': 0.6, 'gl': 0.6},
        {'smiles': "CCC(=O)O", 'metric_key': 'k3', 'processed': True, 'neural_ok': True, 'neural_score': 0.40, 'neural_cos': 0.50, 'neural_fp': 0.30, 'baseline_rank': 3, 'library_max': 0.10, 'engine2_rank': 3, 'pubchem_rank': 3, 'main_rank': 3, 'ice': 0.4, 'gl': 0.4},
    ])

    class MockFrag:
        BASELINE_CFG = {'mock': True}
        def score_molecule(self, spec, candidates, cfg=None, cache=None):
            if cfg == self.BASELINE_CFG:
                return [0.28 if s == s_leader else 0.28 if s == s_contender else 0.1 for s in candidates]
            else:
                return [0.30 if s == s_leader else 0.365 if s == s_contender else 0.1 for s in candidates]

    query = pd.DataFrame([
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 10, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 20, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
        {'ms2_mzs': [100.0, 120.0, 140.0, 160.0, 180.0], 'ms2_normalized_intensities': [0.5, 0.6, 0.7, 0.8, 1.0], 'collision_energy_ev': 40, 'adduct': '[M+H]+', 'precursor_mz': 181.0, 'ionization_mode': 'positive'},
    ])
    payload = {}
    cache = {}

    res, diag = post.decision('test_mol', control, listed, None, query, payload, MockFrag(), cache, allow_tail=False, allow_top=True)
    assert diag['top1_changed'] is True, f"Expected contender to be promoted under v50 unclamped rules, got diag={diag}"
    assert res[0] == s_contender, f"Expected {s_contender} at rank 1, got {res[0]}"
    print("Decision smoke test PASSED: contender promoted with margin=0.065 and oldmargin=0.000!")

    # Clean up created test files
    if frag_path.is_file():
        frag_path.unlink()
    if post_path.is_file():
        post_path.unlink()
    import shutil
    if tmp_code_dir.is_dir():
        shutil.rmtree(tmp_code_dir, ignore_errors=True)

    print("ALL V50 SMOKE TESTS COMPLETED SUCCESSFULLY!")

if __name__ == '__main__':
    test_v50_generated_files()
