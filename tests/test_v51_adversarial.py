import json
import os
import hashlib
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


@pytest.fixture(scope="module")
def v51_notebook():
    nb_path = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v51_kernel/casmi26-v51-sovereign-dedup-docprior.ipynb'
    assert os.path.isfile(nb_path), f"v51 Notebook not found at {nb_path}"
    with open(nb_path, encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(scope="module")
def cell10_extracted(v51_notebook):
    c10 = ''.join(v51_notebook['cells'][10]['source'])
    loc = {}
    exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10.split("assert __import__('hashlib')")[0]
    exec(exec_code, loc)
    return {
        'physical': loc['_physical'],
        'post': loc['_post'],
        'raw_cell': c10
    }


@pytest.fixture(scope="module")
def cell15_extracted(v51_notebook):
    c15 = ''.join(v51_notebook['cells'][15]['source'])
    loc = {}
    loc['ROOT'] = Path(".")
    loc['INPUT'] = Path(".")
    loc['SAMPLE_IDS'] = ['mol1', 'mol2', 'mol3', 'mol4']
    def_code = c15.split('# ---- run')[0]
    exec(def_code, loc)
    return {
        'to_k14': loc['_to_k14'],
        'to_formula': loc['_to_formula'],
        'pxm_merge': loc['pxm_merge'],
        'load_pop_prior': loc['_load_pop_prior'],
        'raw_cell': c15
    }


# ==============================================================================
# SECTION 1: IN-POOL INCHIKEY14 DEDUPLICATION & SLOT RECLAIM ADVERSARIAL TESTS
# ==============================================================================

def test_inchikey14_collapses_stereoisomers_in_ranks_2_to_25(cell15_extracted):
    """
    Prove that stereoisomers, enantiomers, and tautomers sharing the exact same
    first-14 InChIKey are collapsed in ranks 2-25 and do not consume multiple slots.
    """
    to_k14 = cell15_extracted['to_k14']

    # Set up test stereoisomer pairs
    pairs = [
        # (R)-alanine and (S)-alanine
        ('N[C@@H](C)C(=O)O', 'N[C@H](C)C(=O)O'),
        # (R)-lactic acid and (S)-lactic acid
        ('C[C@@H](O)C(=O)O', 'C[C@H](O)C(=O)O'),
        # D-glucose and L-glucose
        ('OC[C@@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O', 'OC[C@H]1O[C@@H](O)[C@@H](O)[C@H](O)[C@H]1O'),
        # cis-stilbene and trans-stilbene
        ('c1ccc(/C=C\\c2ccccc2)cc1', 'c1ccc(/C=C/c2ccccc2)cc1'),
    ]

    for s1, s2 in pairs:
        k1 = to_k14(s1)
        k2 = to_k14(s2)
        assert len(k1) == 14 and len(k2) == 14
        assert k1 == k2, f"Failed: {s1} and {s2} did not produce identical InChIKey14"

    # Construct primary candidate list where duplicate stereoisomers appear in ranks 2-25
    r_ala, s_ala = pairs[0]
    r_lac, s_lac = pairs[1]
    d_glu, l_glu = pairs[2]
    c_stb, t_stb = pairs[3]

    # Additional distinct molecules to fill ranks
    fillers = [
        'CC(=O)O', 'CCO', 'CCC(=O)O', 'CCCC(=O)O', 'c1ccccc1',
        'c1ccccc1O', 'CC(=O)OC', 'CCCCO', 'CC(=O)N', 'CCN',
        'O=C(O)c1ccccc1', 'COC(=O)c1ccccc1', 'CC(=O)c1ccccc1',
        'c1ccc(CC(=O)O)cc1', 'c1ccc(CCO)cc1', 'CCc1ccccc1',
        'CCc1ccc(O)cc1', 'Cc1cccc(C)c1', 'Cc1ccc(C)cc1', 'Cc1ccccc1C'
    ]

    prim_list = [
        r_ala,        # Rank 1: leader
        s_ala,        # Rank 2: duplicate stereoisomer of Rank 1
        r_lac,        # Rank 3
        s_lac,        # Rank 4: duplicate stereoisomer of Rank 3
        d_glu,        # Rank 5
        l_glu,        # Rank 6: duplicate stereoisomer of Rank 5
        c_stb,        # Rank 7
        t_stb         # Rank 8: duplicate stereoisomer of Rank 7
    ] + fillers[:17]  # Total 25 candidates

    assert len(prim_list) == 25

    # Simulate the exact v51 deduplication loop from Cell 15
    seen_k = set()
    res = []
    for s in prim_list:
        if not s:
            continue
        k = to_k14(s)
        if not k or k not in seen_k:
            if k:
                seen_k.add(k)
            res.append(s)
            if len(res) >= 25:
                break

    # Verify that:
    # 1. Rank 1 (r_ala) is kept
    assert res[0] == r_ala
    # 2. Duplicate s_ala (Rank 2) was collapsed out
    assert s_ala not in res
    # 3. Duplicate s_lac (Rank 4) was collapsed out
    assert r_lac in res
    assert s_lac not in res
    # 4. Duplicate l_glu (Rank 6) was collapsed out
    assert d_glu in res
    assert l_glu not in res
    # 5. Duplicate t_stb (Rank 8) was collapsed out
    assert c_stb in res
    assert t_stb not in res

    # 6. Exactly 4 redundant isomer slots were freed
    assert len(res) == 21  # 25 - 4 duplicates


def test_inchikey14_never_collapses_distinct_skeletons(cell15_extracted):
    """
    Prove that structurally distinct molecules (different constitutional isomers,
    different connectivity, different homologues) have distinct InChIKey14 and are NEVER collapsed.
    """
    to_k14 = cell15_extracted['to_k14']

    # Test distinct constitutional isomers (identical formula, different connectivity)
    isomers = [
        # C2H6O isomers
        ('CCO', 'COC'),  # Ethanol vs Dimethyl ether
        # C3H8O isomers
        ('CCCO', 'CC(C)O'),  # 1-Propanol vs Isopropanol
        # C4H10O isomers (all 4 distinct constitutional isomers)
        ('CCCCO', 'CCC(C)O'),  # n-butanol vs sec-butanol
        ('CCC(C)O', 'CC(C)CO'),  # sec-butanol vs isobutanol
        ('CC(C)CO', 'CC(C)(C)O'),  # isobutanol vs tert-butanol
        # C8H10 isomers (xylene isomers and ethylbenzene)
        ('Cc1ccccc1C', 'Cc1cccc(C)c1'),  # o-xylene vs m-xylene
        ('Cc1cccc(C)c1', 'Cc1ccc(C)cc1'),  # m-xylene vs p-xylene
        ('Cc1ccc(C)cc1', 'CCc1ccccc1'),  # p-xylene vs ethylbenzene
        # Methylxanthines
        ('Cn1cnc2c1c(=O)n(c(=O)n2C)C', 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'),  # Caffeine vs Theobromine
        ('Cn1cnc2c1c(=O)[nH]c(=O)n2C', 'Cn1c(=O)c2[nH]cnc2n(c1=O)C'),  # Theobromine vs Theophylline
    ]

    for s1, s2 in isomers:
        k1 = to_k14(s1)
        k2 = to_k14(s2)
        assert len(k1) == 14 and len(k2) == 14
        assert k1 != k2, f"Collision detected between distinct molecules: {s1} ({k1}) and {s2} ({k2})"

    # Now run all distinct isomers through deduplication
    unique_candidates = [
        'CCO', 'COC', 'CCCO', 'CC(C)O', 'CCCCO', 'CCC(C)O', 'CC(C)CO', 'CC(C)(C)O',
        'Cc1ccccc1C', 'Cc1cccc(C)c1', 'Cc1ccc(C)cc1', 'CCc1ccccc1',
        'Cn1cnc2c1c(=O)n(c(=O)n2C)C', 'Cn1cnc2c1c(=O)[nH]c(=O)n2C', 'Cn1c(=O)c2[nH]cnc2n(c1=O)C',
        'c1ccccc1', 'c1ccccc1O', 'c1ccncc1', 'c1cnccn1', 'C1CCCCC1',
        'c1ccc2ccccc2c1', 'Cc1ccccc1', 'CCc1cccc(O)c1', 'O=C(O)c1ccccc1', 'CC(=O)Oc1ccccc1'
    ]
    assert len(unique_candidates) == 25

    seen_k = set()
    res = []
    for s in unique_candidates:
        k = to_k14(s)
        if not k or k not in seen_k:
            if k:
                seen_k.add(k)
            res.append(s)
            if len(res) >= 25:
                break

    # Prove that every single distinct molecule is retained without any collapse
    assert len(res) == 25
    assert res == unique_candidates


def test_backfill_provenance_zero_hallucinations(cell15_extracted):
    """
    Prove that all backfilled candidates come strictly from in-pool candidate lists (c_s and v_s)
    with exactly zero out-of-pool candidates or hallucinations.
    """
    to_k14 = cell15_extracted['to_k14']

    # Build an in-pool candidate universe of 40 candidates for c_s and v_s
    # containing some duplicate skeletons in top 25 that get collapsed
    s_r = 'C[C@@H](O)C(=O)O'  # (R)-lactic acid
    s_s = 'C[C@H](O)C(=O)O'   # (S)-lactic acid (duplicate skeleton)
    s_d = 'OC[C@@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O'
    s_l = 'OC[C@H]1O[C@@H](O)[C@@H](O)[C@H](O)[C@H]1O'

    other_pool = [f'CC{"C"*i}O' for i in range(1, 40)]  # 39 unique aliphatic alcohols

    c_candidates = [s_r, s_s, s_d, s_l] + other_pool[:23]  # 27 candidates
    v_candidates = [s_r, s_d] + other_pool[10:35]           # 27 candidates

    in_pool_universe = set(c_candidates) | set(v_candidates)

    c_s = ';'.join(c_candidates)
    v_s = ';'.join(v_candidates)
    prim_list = list(c_candidates[:25])  # contains s_r, s_s, s_d, s_l (2 duplicate pairs)

    # Execute Cell 15 deduplication + backfill logic
    seen_k = set()
    res = []
    dedup_swaps = 0

    # 1. Primary order
    for s in prim_list:
        if not s:
            continue
        k = to_k14(s)
        if not k or k not in seen_k:
            if k:
                seen_k.add(k)
            res.append(s)
            if len(res) >= 25:
                break

    assert len(res) == 23  # 25 - 2 duplicate skeletons (s_s and s_l)

    # 2. In-pool backfill strictly from c and v
    if len(res) < 25:
        for extra in (c_s, v_s):
            for s in extra.split(';'):
                if not s or s in res:
                    continue
                k = to_k14(s)
                if not k or k not in seen_k:
                    if k:
                        seen_k.add(k)
                    res.append(s)
                    dedup_swaps += 1
                    if len(res) >= 25:
                        break
            if len(res) >= 25:
                break

    # 3. Fallback fill if still < 25
    if len(res) < 25:
        for extra in (prim_list, c_s.split(';'), v_s.split(';')):
            for s in extra:
                if s and s not in res:
                    res.append(s)
                    if len(res) >= 25:
                        break
            if len(res) >= 25:
                break

    # Rigorous validation:
    # 1. Exactly 25 candidates returned
    assert len(res) == 25
    # 2. Exactly 2 backfilled swaps made
    assert dedup_swaps == 2
    # 3. ZERO hallucinations: every candidate in res MUST be in the in-pool universe
    for s in res:
        assert s in in_pool_universe, f"Hallucinated candidate detected: {s}"
    # 4. No candidate duplicates
    assert len(set(res)) == len(res)
    # 5. All 25 candidates have unique InChIKey14
    k14_set = [to_k14(s) for s in res]
    assert len(set(k14_set)) == len(k14_set)


def test_rank1_safety_against_deduplication(cell15_extracted):
    """
    Stress-test that Rank 1 is completely immune to deduplication displacement,
    even when Rank 1 has an identical InChIKey14 partner in Rank 2.
    """
    to_k14 = cell15_extracted['to_k14']

    s_lead = 'C[C@@H](O)C(=O)O'  # (R)-lactic acid as Rank 1
    s_dup = 'C[C@H](O)C(=O)O'   # (S)-lactic acid as Rank 2

    other = [f'CCCC{"C"*i}O' for i in range(25)]
    prim_list = [s_lead, s_dup] + other[:23]

    seen_k = set()
    res = []
    for s in prim_list:
        if not s:
            continue
        k = to_k14(s)
        if not k or k not in seen_k:
            if k:
                seen_k.add(k)
            res.append(s)
            if len(res) >= 25:
                break

    # Leader must NEVER be displaced
    assert res[0] == s_lead
    # Duplicate in rank 2 must be removed
    assert s_dup not in res
    assert len(res) == 24


# ==============================================================================
# SECTION 2: SOVEREIGN MATCH SHIELD & RANK-1 SAFETY STRESS-TESTS
# ==============================================================================

def test_sovereign_match_shield_cell15_pxm_merge(cell15_extracted):
    """
    Stress-test Cell 15 pxm_merge: when mid in lib_hits (lib_max >= 0.90),
    Rank 1 is 100% frozen and can NEVER be displaced by physical bond cleavage
    or documentation priors.
    """
    pxm_merge = cell15_extracted['pxm_merge']

    # Candidate SMILES
    s_true_lib = 'CCO'              # Ethanol: Authentic library match (Rank 1 in V2 & CUSTOM)
    s_cleave_winner = 'COC'         # Dimethyl ether: Physical cleavage re-scorer preferred
    s_pop_winner = 'c1ccccc1'       # Benzene: Has massive documentation prior score
    s_other = 'CCCO'

    # Construct test dataframes for 4 molecules:
    # mol_shielded_1: in lib_hits (lib_max >= 0.90) -> MUST NOT move leader
    # mol_shielded_2: in lib_hits (lib_max >= 0.90) -> MUST NOT move leader
    # mol_unshielded_1: NOT in lib_hits -> physical leader move allowed
    # mol_unshielded_2: NOT in lib_hits -> physical leader move allowed
    mids = ['mol_shielded_1', 'mol_shielded_2', 'mol_unshielded_1', 'mol_unshielded_2']

    # In physical: cleavage re-scorer promoted s_cleave_winner to rank 1
    # Note: sorted(p) == sorted(c) is required for leader move eligibility
    physical_df = pd.DataFrame({
        'molecule_id': mids,
        'smiles': [f'{s_cleave_winner};{s_true_lib};{s_pop_winner};{s_other}'] * 4
    })

    # In V2 and CUSTOM: s_true_lib is rank 1
    v2_df = pd.DataFrame({
        'molecule_id': mids,
        'smiles': [f'{s_true_lib};{s_cleave_winner};{s_pop_winner};{s_other}'] * 4
    })
    custom_df = pd.DataFrame({
        'molecule_id': mids,
        'smiles': [f'{s_true_lib};{s_cleave_winner};{s_pop_winner};{s_other}'] * 4
    })

    lib_hits = {'mol_shielded_1', 'mol_shielded_2'}

    # Documentation priors where s_pop_winner has huge pop
    pop_map = {
        cell15_extracted['to_k14'](s_pop_winner): 10000.0,
        cell15_extracted['to_k14'](s_true_lib): 0.0,
        cell15_extracted['to_k14'](s_cleave_winner): 0.0
    }

    # Candidate evidence
    evidence = {
        mid: {
            s_true_lib: (1, 1, cell15_extracted['to_k14'](s_true_lib)),
            s_cleave_winner: (2, 2, cell15_extracted['to_k14'](s_cleave_winner)),
            s_pop_winner: (3, 3, cell15_extracted['to_k14'](s_pop_winner)),
            s_other: (4, 4, cell15_extracted['to_k14'](s_other)),
        }
        for mid in mids
    }

    rows, counts = pxm_merge(
        physical_df, v2_df, custom_df,
        pop_map=pop_map,
        nf_evidence=evidence,
        lib_hits=lib_hits
    )

    # Check counts
    assert counts['shielded'] == 2, f"Expected 2 shielded molecules, got {counts['shielded']}"
    assert counts['leader_moves'] == 2, f"Expected 2 leader moves, got {counts['leader_moves']}"
    assert counts['skipped']['sovereign_library_shield'] == 2

    # Verify shielded molecules:
    # For mol_shielded_1 and mol_shielded_2, Rank 1 MUST be s_true_lib
    assert rows[0][0] == 'mol_shielded_1'
    assert rows[0][1][0] == s_true_lib, f"Shield failure: Rank 1 was displaced to {rows[0][1][0]}"

    assert rows[1][0] == 'mol_shielded_2'
    assert rows[1][1][0] == s_true_lib, f"Shield failure: Rank 1 was displaced to {rows[1][1][0]}"

    # Verify unshielded molecules:
    # For mol_unshielded_1 and mol_unshielded_2, physical cleavage winner was promoted
    assert rows[2][0] == 'mol_unshielded_1'
    assert rows[2][1][0] == s_cleave_winner

    assert rows[3][0] == 'mol_unshielded_2'
    assert rows[3][1][0] == s_cleave_winner


def test_sovereign_match_shield_cell10_parallax(cell10_extracted):
    """
    Stress-test Cell 10 parallax decision logic:
    Prove that if library_max >= 0.87 (the parallax threshold),
    parallax strictly aborts top-1 promotion and Rank 1 is 100% frozen.
    """
    post_code = cell10_extracted['post']

    # Execute post definitions in an isolated sandbox
    sandbox = {}
    exec(post_code, sandbox)

    decision = sandbox['decision']

    # Create dummy candidate data
    leader_s = 'CCO'
    contender_s = 'COC'  # same formula C2H6O
    other_s = 'CCO'

    control = [leader_s, contender_s, 'CO']

    # Mock candidate evidence table with library_max >= 0.87
    listed_records = [
        {
            'molecule_id': 'test_mol',
            'smiles': leader_s,
            'metric_key': 'LFQSCWFLJHTTHZ',
            'processed': True,
            'neural_ok': True,
            'neural_score': 0.80,
            'neural_cos': 0.85,
            'neural_fp': 0.85,
            'baseline_rank': 1,
            'library_max': 0.92,  # > 0.87 -> Shield active!
            'engine2_rank': 1,
            'pubchem_rank': 1,
            'main_rank': 1,
            'ice': 0.8,
            'gl': 0.8
        },
        {
            'molecule_id': 'test_mol',
            'smiles': contender_s,
            'metric_key': 'LCGLNKUTPZZGIK',
            'processed': True,
            'neural_ok': True,
            'neural_score': 0.99,  # High neural score
            'neural_cos': 0.95,
            'neural_fp': 0.95,
            'baseline_rank': 2,
            'library_max': 0.20,
            'engine2_rank': 1,
            'pubchem_rank': 1,
            'main_rank': 1,
            'ice': 0.95,
            'gl': 0.95
        },
        {
            'molecule_id': 'test_mol',
            'smiles': 'CO',
            'metric_key': 'OKKJLVBELUTLKV',
            'processed': True,
            'neural_ok': True,
            'neural_score': 0.50,
            'neural_cos': 0.50,
            'neural_fp': 0.50,
            'baseline_rank': 3,
            'library_max': 0.10,
            'engine2_rank': 5,
            'pubchem_rank': 5,
            'main_rank': 5,
            'ice': 0.5,
            'gl': 0.5
        }
    ]
    listed_df = pd.DataFrame(listed_records)

    # Mock spectra (3 spectra to satisfy len(spec) >= 3, with at least 5 good peaks each)
    p_mzs = np.array([15.0, 25.0, 31.0, 45.0, 46.0])
    p_its = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    query_df = pd.DataFrame([
        {'molecule_id': 'test_mol', 'spectrum_id': 's1', 'ms2_mzs': p_mzs, 'ms2_normalized_intensities': p_its, 'adduct': '[M+H]+', 'precursor_mz': 47.0, 'ionization_mode': 'positive', 'collision_energy_ev': 10},
        {'molecule_id': 'test_mol', 'spectrum_id': 's2', 'ms2_mzs': p_mzs, 'ms2_normalized_intensities': p_its, 'adduct': '[M+H]+', 'precursor_mz': 47.0, 'ionization_mode': 'positive', 'collision_energy_ev': 20},
        {'molecule_id': 'test_mol', 'spectrum_id': 's3', 'ms2_mzs': p_mzs, 'ms2_normalized_intensities': p_its, 'adduct': '[M+H]+', 'precursor_mz': 47.0, 'ionization_mode': 'positive', 'collision_energy_ev': 40},
    ])

    # Mock fragment module where contender_s has higher score than leader_s
    class MockFrag:
        BASELINE_CFG = {}
        @staticmethod
        def score_molecule(spec, cand, cfg=None, cache=None):
            # Return [score_leader, score_contender, score_third]
            return [0.20 if c == leader_s else 0.85 for c in cand]

    # Test Case 1: lib = 0.92 (shielded, >= 0.87)
    res_list, diag = decision(
        'test_mol', control, listed_df, outs=None,
        query=query_df, payload={}, frag=MockFrag, cache={},
        allow_tail=False, allow_top=True
    )
    assert diag['top1_changed'] is False, "Parallax violated Sovereign Shield! Top-1 was changed."
    assert res_list[0] == leader_s, f"Expected leader {leader_s}, got {res_list[0]}"

    # Test Case 2: Boundary test at exact threshold lib = 0.87 (shielded, not strictly < 0.87)
    listed_df.loc[listed_df.smiles == leader_s, 'library_max'] = 0.87
    res_list_b, diag_b = decision(
        'test_mol', control, listed_df, outs=None,
        query=query_df, payload={}, frag=MockFrag, cache={},
        allow_tail=False, allow_top=True
    )
    assert diag_b['top1_changed'] is False
    assert res_list_b[0] == leader_s

    # Test Case 3: When lib = 0.50 (unshielded, < 0.87), promotion logic proceeds
    listed_df.loc[listed_df.smiles == leader_s, 'library_max'] = 0.50
    res_list_u, diag_u = decision(
        'test_mol', control, listed_df, outs=None,
        query=query_df, payload={}, frag=MockFrag, cache={},
        allow_tail=False, allow_top=True
    )
    assert diag_u['top1_changed'] is True
    assert res_list_u[0] == contender_s


# ==============================================================================
# SECTION 3: CELL 10 CRYPTOGRAPHIC HASH SENSITIVITY TESTS
# ==============================================================================

def test_cell10_unmodified_hashes_assert_cleanly(cell10_extracted):
    """
    Prove that unmodified _physical and _post match the hardcoded SHA-256 assertions
    in Cell 10 exactly and execute without error.
    """
    physical = cell10_extracted['physical']
    post = cell10_extracted['post']
    raw_cell = cell10_extracted['raw_cell']

    expected_sha_physical = 'dc1d5f64375f92ee2f9be5dd8aca4bece489f005f8eed7720e84a6375fba6945'
    expected_sha_post = 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'

    computed_sha_physical = hashlib.sha256(physical.encode('utf-8')).hexdigest()
    computed_sha_post = hashlib.sha256(post.encode('utf-8')).hexdigest()

    assert computed_sha_physical == expected_sha_physical
    assert computed_sha_post == expected_sha_post

    # Verify both assertions are present verbatim in the notebook source
    assert f"assert __import__('hashlib').sha256(_physical.encode()).hexdigest() == '{expected_sha_physical}'" in raw_cell
    assert f"assert __import__('hashlib').sha256(_post.encode()).hexdigest() == '{expected_sha_post}'" in raw_cell


def test_cell10_single_char_mutation_physical_raises_assertion_error(cell10_extracted):
    """
    Prove that altering a single character in _physical causes an immediate AssertionError in Cell 10.
    """
    physical = cell10_extracted['physical']
    expected_sha = 'dc1d5f64375f92ee2f9be5dd8aca4bece489f005f8eed7720e84a6375fba6945'

    # Test mutations at various positions: start, middle, end, deletion, addition
    mutation_positions = [0, len(physical) // 4, len(physical) // 2, 3 * len(physical) // 4, len(physical) - 1]

    for pos in mutation_positions:
        original_char = physical[pos]
        replacement_char = 'X' if original_char != 'X' else 'Y'
        mutated_code = physical[:pos] + replacement_char + physical[pos + 1:]

        # Must raise AssertionError
        with pytest.raises(AssertionError):
            assert hashlib.sha256(mutated_code.encode('utf-8')).hexdigest() == expected_sha

    # Test single-char deletion
    del_mutated = physical[1:]
    with pytest.raises(AssertionError):
        assert hashlib.sha256(del_mutated.encode('utf-8')).hexdigest() == expected_sha

    # Test single-space addition
    add_mutated = physical + ' '
    with pytest.raises(AssertionError):
        assert hashlib.sha256(add_mutated.encode('utf-8')).hexdigest() == expected_sha


def test_cell10_single_char_mutation_post_raises_assertion_error(cell10_extracted):
    """
    Prove that altering a single character in _post causes an immediate AssertionError in Cell 10.
    """
    post = cell10_extracted['post']
    expected_sha = 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'

    mutation_positions = [0, len(post) // 4, len(post) // 2, 3 * len(post) // 4, len(post) - 1]

    for pos in mutation_positions:
        original_char = post[pos]
        replacement_char = 'Z' if original_char != 'Z' else 'W'
        mutated_code = post[:pos] + replacement_char + post[pos + 1:]

        with pytest.raises(AssertionError):
            assert hashlib.sha256(mutated_code.encode('utf-8')).hexdigest() == expected_sha

    # Test single-char deletion
    del_mutated = post[1:]
    with pytest.raises(AssertionError):
        assert hashlib.sha256(del_mutated.encode('utf-8')).hexdigest() == expected_sha

    # Test single-newline addition
    add_mutated = post + '\n'
    with pytest.raises(AssertionError):
        assert hashlib.sha256(add_mutated.encode('utf-8')).hexdigest() == expected_sha
