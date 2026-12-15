"""Test integrity and syntax of Kaggle V77 submission kernel."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def test_v77_kernel_metadata():
    meta_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v77_kernel" / "kernel-metadata.json"
    assert meta_path.is_file(), "kernel-metadata.json does not exist"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["id"] == "abhishek6545/casmi26-apex-v77-reranker-nl-sota"
    assert meta["code_file"] == "casmi26-v77.ipynb"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert "abhishek6545/casmi26-reranker-v21" in meta["dataset_sources"]
    assert "metric/rdkit-2026-3-3-wheel" in meta["dataset_sources"]

def test_v77_notebook_cells_compile():
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v77_kernel" / "casmi26-v77.ipynb"
    assert nb_path.is_file(), "casmi26-v77.ipynb does not exist"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    cells = nb.get("cells", [])
    assert len(cells) > 15, f"Expected >15 cells, got {len(cells)}"

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            # Strip IPython magic lines like %cd, !pip, etc.
            clean_lines = []
            for line in src.splitlines():
                stripped = line.strip()
                if stripped.startswith("%") or stripped.startswith("!"):
                    clean_lines.append("# " + line)
                else:
                    clean_lines.append(line)
            clean_src = "\n".join(clean_lines)
            try:
                ast.parse(clean_src)
            except SyntaxError as e:
                assert False, f"Syntax error in cell {idx}: {e}"

def test_cell15_three_way_mechanisms():
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v77_kernel" / "casmi26-v77.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    c15 = "".join(nb["cells"][15]["source"])
    assert "def pxm_merge(" in c15
    assert "rk_scores_by_mid=None" in c15
    assert "nl_scores_by_mid=None" in c15
    assert "frag_scores_by_mid=None" in c15
    assert "def _compute_reranker_scores(" in c15
    assert "def _compute_neutral_loss_scores(" in c15
    assert "def _compute_fragment_scores(" in c15
    assert "w_rk = 0.50" in c15
    assert "w_nl = 0.15" in c15
    assert "w_frag = 0.15" in c15
    assert "sovereign_library_shield" in c15
    assert "leader = c[0]" in c15
