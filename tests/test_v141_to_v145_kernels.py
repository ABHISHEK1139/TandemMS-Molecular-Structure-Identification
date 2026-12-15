"""Verification tests for CASMI 2026 v141 - v145 research kernels."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_v141_to_v145_suite as b141  # noqa: E402


KERNEL_SPECS = [
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v141_kernel", "casmi26-sota-v141-dreams-d2-x1full-vt.ipynb", False),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v142_kernel", "casmi26-sota-v142-spec2mol-np-full.ipynb", True),
    ("kernels/07_pending_and_unsubmitted/kaggle_v143_kernel", "casmi26-sota-v143-spec2mol-tail-rescue.ipynb", True),
    ("kernels/07_pending_and_unsubmitted/kaggle_v144_kernel", "casmi26-sota-v144-polarity-vt-aprior.ipynb", True),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v145_kernel", "casmi26-sota-v145-gold-spec2mol-apex.ipynb", True),
]


def _extract_frozen(nb: dict) -> tuple[dict, str, dict]:
    idx = b141._find_cell_idx(nb, "FROZEN_B64 =")
    src = "".join(nb["cells"][idx]["source"])
    marker = "FROZEN_B64 = '"
    pos = src.find(marker) + len(marker)
    b64 = src[pos:src.find("'", pos)]
    raw = base64.b64decode(b64)
    sha_m = "FROZEN_SHA256 = '"
    sp = src.find(sha_m) + len(sha_m)
    declared_sha = src[sp:src.find("'", sp)]
    assert hashlib.sha256(raw).hexdigest() == declared_sha, "FROZEN_SHA256 mismatch!"
    return json.loads(raw.decode("utf-8")), src, {"sha": declared_sha}


def test_v141_to_v145_kernels_valid_and_consistent():
    for kdir, nb_name, expect_s2m in KERNEL_SPECS:
        kpath = ROOT / kdir
        nb_file = kpath / nb_name
        meta_file = kpath / "kernel-metadata.json"
        assert nb_file.is_file(), f"Missing {nb_file}"
        assert meta_file.is_file(), f"Missing {meta_file}"
        assert nb_file.stat().st_size < 1_045_000, f"{nb_name} exceeds Kaggle 1MiB cap"

        nb = json.loads(nb_file.read_text(encoding="utf-8"))
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        assert "ahmedberatozer/casmi26-dreamsfp-d2" in meta["dataset_sources"]
        assert "abhishek6545/casmi26-spec2mol-np" in meta["dataset_sources"]
        assert "ishankarnick/casmi-scorer-x1full" in meta["dataset_sources"]
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is False
        slug_tail = meta["id"].split("/", 1)[1]
        assert meta["title"].lower().replace("_", "-").replace(" ", "-") == slug_tail, (meta["title"], slug_tail)

        # Every code cell must parse cleanly as Python AST with no leftover outputs
        for i, c in enumerate(nb["cells"]):
            if c.get("cell_type") == "code":
                assert c["outputs"] == []
                ast.parse("".join(c["source"]))

        # Verify FROZEN_B64 integrity & pc_runner patch
        frozen, _, _ = _extract_frozen(nb)
        pc_cell = None
        for c in frozen["cells"]:
            txt = "".join(c.get("source", []))
            if "RUNNER =" in txt and "UnifiedLogitBank" in txt:
                pc_cell = txt
                break
        assert pc_cell is not None, f"pc_runner not patched in {nb_name}"
        pc_runner_txt = None
        for node in ast.parse(pc_cell).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RUNNER" for t in node.targets):
                pc_runner_txt = ast.literal_eval(node.value)
                break
        assert isinstance(pc_runner_txt, str)
        ast.parse(pc_runner_txt)
        assert "UnifiedLogitBank" in pc_runner_txt
        assert "'use_s2m': False" in pc_runner_txt

        # Verify Main Neural cell prefers x1full & invokes s2m_main_runner
        m_idx = b141._find_cell_idx(nb, "def _swap_to_ours(base_bundle):")
        m_src = "".join(nb["cells"][m_idx]["source"])
        assert "casmi-scorer-x1full" in m_src
        assert "s2m_main_runner.py" in m_src
        assert "--self-test" in m_src
        if expect_s2m:
            assert "'d2_tan': 0.1" in m_src and "'d2_dn': 0.3" in m_src and "'s2m_ct': 0.15" in m_src

        # Verify VT cell enables CUDA, drops weak scorer-v2, and configures UnifiedLogitBank
        vt_idx = b141._find_cell_idx(nb, "VT_RULE =")
        vt_src = "".join(nb["cells"][vt_idx]["source"])
        assert "casmi26-scorer-v2-model" not in vt_src.split("_VT_FILES")[0].split("VT_RUNNER_PY")[0]
        assert "'DEVICE': 'cuda'" in vt_src
        if "VT_RUNNER_PY = " in vt_src:
            vt_runner_txt = None
            for node in ast.parse(vt_src).body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VT_RUNNER_PY" for t in node.targets):
                    vt_runner_txt = ast.literal_eval(node.value)
                    break
            assert isinstance(vt_runner_txt, str)
        else:
            ns_vt = {}
            exec(vt_src.split("def _vt_overlay")[0], ns_vt)
            vt_runner_txt = base64.b64decode(ns_vt["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
        ast.parse(vt_runner_txt)
        assert "UnifiedLogitBank" in vt_runner_txt
        assert "'use_s2m_fp': False" in vt_runner_txt
        if expect_s2m:
            assert "'w_s2m_ct': 0.2" in vt_runner_txt
        else:
            assert "'w_s2m_ct': 0.0" in vt_runner_txt


def test_dataset_staging_self_contained():
    d = ROOT / "artifacts" / "spec2mol_np_dataset"
    for fname in ("spec2mol_np_best.pt", "spec2mol_np.py", "spec2mol_runtime.py",
                  "s2m_main_runner.py", "dreams_model.py", "dataset-metadata.json"):
        assert (d / fname).is_file(), f"Missing staged asset {fname}"
    # Verify none of the staged python files reference repo-internal 'src.'
    for pyf in ("spec2mol_np.py", "spec2mol_runtime.py", "s2m_main_runner.py", "dreams_model.py"):
        txt = (d / pyf).read_text(encoding="utf-8")
        ast.parse(txt)
        assert "from src." not in txt and "import src." not in txt, f"Non-standalone import in {pyf}"
