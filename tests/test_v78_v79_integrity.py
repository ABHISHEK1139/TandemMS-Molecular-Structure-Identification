"""Test integrity, architecture, and bundle loading for V78 and V79 notebooks."""
import ast
import json
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent

@pytest.mark.parametrize("kernel_dir,nb_name,kernel_id", [
    (ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v78_kernel", "casmi26-v78.ipynb", "abhishek6545/casmi26-apex-v78-reranker-v2-1-sota"),
    (ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v79_kernel", "casmi26-v79.ipynb", "abhishek6545/casmi26-apex-v79-frontier-synergy-sota"),
])
def test_kernel_metadata_and_cells(kernel_dir, nb_name, kernel_id):
    meta_path = kernel_dir / "kernel-metadata.json"
    assert meta_path.is_file(), f"Missing {meta_path}"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["id"] == kernel_id
    assert meta["code_file"] == nb_name
    assert meta["enable_gpu"] is True
    assert "abhishek6545/casmi26-reranker-v21" in meta["dataset_sources"]

    nb_path = kernel_dir / nb_name
    assert nb_path.is_file(), f"Missing {nb_path}"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            clean_lines = [("# " + l if l.strip().startswith(("%", "!")) else l) for l in src.splitlines()]
            ast.parse("\n".join(clean_lines))


def test_v78_v79_model_bundle_compatibility():
    """Verify that cell 15 inlined models load the real checkpoint state_dict with 0 errors."""
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v79_kernel" / "casmi26-v79.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    c15 = "".join(nb["cells"][15]["source"])
    ns = {}
    exec(c15[:c15.find("def _compute_reranker_scores")], ns)

    bundle_path = ROOT / "artifacts" / "datasets" / "casmi26-reranker-v21" / "reranker_v21_bundle.pt"
    assert bundle_path.is_file(), f"Missing bundle {bundle_path}"
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    # 1. SpecEnc
    se = ns["_SpecEnc"](embed_dim=256)
    se.load_state_dict(bundle["spec_encoder_state_dict"])
    se.eval()

    # 2. MolGNN
    me = ns["_MolGNN"](embed_dim=256)
    me.load_state_dict(bundle["mol_encoder_state_dict"])
    me.eval()

    # 3. Reranker
    rk = ns["_Reranker"](embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10)
    rk.load_state_dict(bundle["reranker_state_dict"])
    rk.eval()

    # 4. Featurizer check
    s2g = ns["_fast_smiles_to_graph"]
    g = s2g("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert g.x.shape[1] == 41, f"Expected 41 node features, got {g.x.shape[1]}"
    assert g.edge_attr.shape[1] == 10, f"Expected 10 edge features, got {g.edge_attr.shape[1]}"

    # 5. Full forward pass
    spec_t = torch.randn(1, 1483)
    z_spec = se(spec_t)
    bx = g.x
    bei = g.edge_index
    bea = g.edge_attr
    bb = torch.zeros(g.x.size(0), dtype=torch.long)
    z_mol = me(bx, bei, bea, bb)
    out = rk(z_spec, z_mol, torch.zeros(1, 1), torch.zeros(1, 10))
    assert out.shape == (1,)
    assert torch.isfinite(out).all()
