"""Test integrity, AST validity, and bundle compatibility for v80 through v84 kernels."""
import ast
import json
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent

KERNELS = [
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v80_kernel", "casmi26-v80.ipynb", "abhishek6545/casmi26-apex-v80-reranker-sovereign"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v81_kernel", "casmi26-v81.ipynb", "abhishek6545/casmi26-apex-v81-gated-leader-promotion"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v82_kernel", "casmi26-v82.ipynb", "abhishek6545/casmi26-apex-v82-same-formula-tournament"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v83_kernel", "casmi26-v83.ipynb", "abhishek6545/casmi26-apex-v83-frontier-quad-synergy"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v84_kernel", "casmi26-v84.ipynb", "abhishek6545/casmi26-apex-v84-grand-sovereign-consensus"),
]

@pytest.mark.parametrize("kernel_dir,nb_name,kernel_id", KERNELS)
def test_kernel_metadata_and_ast(kernel_dir, nb_name, kernel_id):
    meta_path = ROOT / kernel_dir / "kernel-metadata.json"
    assert meta_path.is_file(), f"Missing {meta_path}"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["id"] == kernel_id
    assert meta["code_file"] == nb_name
    assert meta["enable_gpu"] is True
    assert "abhishek6545/casmi26-reranker-v21" in meta["dataset_sources"]

    nb_path = ROOT / kernel_dir / nb_name
    assert nb_path.is_file(), f"Missing {nb_path}"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            clean_lines = [("# " + l if l.strip().startswith(("%", "!")) else l) for l in src.splitlines()]
            try:
                ast.parse("\n".join(clean_lines))
            except Exception as e:
                pytest.fail(f"AST failure in {kernel_dir}/{nb_name} cell {idx}: {e}")

def test_v80_bundle_load():
    bundle_path = ROOT / "artifacts/datasets/casmi26-reranker-v21/reranker_v21_bundle.pt"
    assert bundle_path.is_file()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    assert "spec_encoder_state_dict" in bundle
    assert "mol_encoder_state_dict" in bundle
    assert "reranker_state_dict" in bundle
