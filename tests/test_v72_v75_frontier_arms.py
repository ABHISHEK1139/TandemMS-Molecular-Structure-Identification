"""Unit tests for CASMI26 Apex Frontier Arms v72–v75."""

import ast
import json
import os
import pytest


@pytest.mark.parametrize("tag,kernel_id", [
    ("v72", "abhishek6545/casmi26-apex-v72-pure-v2-482"),
    ("v73", "abhishek6545/casmi26-apex-v73-481-physical-merge"),
    ("v74", "abhishek6545/casmi26-apex-v74-np-library-conditional"),
    ("v75", "abhishek6545/casmi26-apex-v75-class3-conditional"),
])
def test_frontier_arm_invariants_and_ast(tag, kernel_id):
    import glob
    matches = glob.glob(f"kernels/*/kaggle_{tag}_kernel")
    kdir = matches[0] if matches else f"kernels/05_baseline_private_0.290_to_0.354/kaggle_{tag}_kernel"
    nb_path = os.path.join(kdir, f"casmi26-{tag}.ipynb")
    meta_path = os.path.join(kdir, "kernel-metadata.json")

    assert os.path.isfile(nb_path), f"Missing notebook: {nb_path}"
    assert os.path.isfile(meta_path), f"Missing metadata: {meta_path}"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["id"] == kernel_id
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert "metric/rdkit-2026-3-3-wheel" in meta["dataset_sources"], "RDKit offline wheel missing in datasets"

    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    # 1. AST Validation
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            ast.parse(src)

    # 2. Golden Invariants
    c1 = "".join(nb["cells"][1]["source"])
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, f"{tag}: Cell 1 CUSTOM failed"

    c8 = "".join(nb["cells"][8]["source"])
    assert "combined.mean(0)" in c8, f"{tag}: Cell 8 neural head failed"

    c10 = "".join(nb["cells"][10]["source"])
    assert "max_breaks=3" in c10, f"{tag}: Cell 10 depth-3 failed"
    assert "margin<.095" in c10 or "margin < .095" in c10 or "margin < 0.095" in c10, f"{tag}: Cell 10 clamp failed"

    c15 = "".join(nb["cells"][15]["source"])
    assert "library_max >= 0.90" in c15 and "sovereign_library_shield" in c15, f"{tag}: Cell 15 Sovereign Shield failed"
    assert "for extra in (c_s, v_s):" in c15, f"{tag}: Cell 15 dedup restriction failed"
