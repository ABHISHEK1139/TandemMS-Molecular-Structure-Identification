import json
import os
import ast
import pandas as pd
import pytest

def test_kernel_notebooks_ast():
    for nb_path in [
        'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel/casmi26-v66-canonical-tautomer-dedup.ipynb',
        'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb'
    ]:
        assert os.path.exists(nb_path), f"Missing {nb_path}"
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        for i, cell in enumerate(nb['cells']):
            if cell.get('cell_type') == 'code':
                src = "".join(cell.get('source', []))
                clean_lines = [l for l in src.splitlines() if not l.strip().startswith('!') and not l.strip().startswith('%')]
                clean_src = "\n".join(clean_lines)
                try:
                    ast.parse(clean_src)
                except Exception as e:
                    pytest.fail(f"AST parse failed in {nb_path} cell {i}: {e}")

def test_downloaded_submissions_integrity():
    for sub_path in [
        'artifacts/kernel_out_v66/submission.csv',
        'artifacts/kernel_out_v67/submission.csv'
    ]:
        assert os.path.exists(sub_path), f"Missing {sub_path}"
        df = pd.read_csv(sub_path)
        assert len(df) == 400, f"Expected 400 rows, got {len(df)}"
        assert list(df.columns) == ['molecule_id', 'smiles'], f"Unexpected columns: {list(df.columns)}"
        assert df['molecule_id'].is_unique, "Duplicate molecule_id detected"
        assert not df['molecule_id'].isnull().any(), "Null molecule_id detected"
        assert not df['smiles'].isnull().any(), "Null smiles detected"
        for idx, row in df.iterrows():
            smis = row['smiles'].split(';')
            assert 1 <= len(smis) <= 25, f"Row {idx} invalid smiles count {len(smis)}"
            assert len(set(smis)) == len(smis), f"Row {idx} duplicate SMILES"

def test_validation_json_records():
    for json_path, expected_ref in [
        ('artifacts/validation/v66_submission.json', '57933072'),
        ('artifacts/validation/v67_submission.json', '57933083')
    ]:
        assert os.path.exists(json_path), f"Missing {json_path}"
        with open(json_path, 'r', encoding='utf-8') as f:
            rec = json.load(f)
        assert rec['submission_ref'] == expected_ref
        assert rec['verification']['row_count'] == 400
        assert rec['verification']['unique_ids'] is True
        assert rec['verification']['golden_invariants_preserved']['cell1_custom_balance'] is True
        assert rec['verification']['golden_invariants_preserved']['cell15_sovereign_shield'] is True
