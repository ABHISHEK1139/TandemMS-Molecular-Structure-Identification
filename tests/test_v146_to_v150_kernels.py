"""Structural & isolation tests for generated CASMI 2026 v146 - v150 notebooks."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BASE_509 = ROOT / "artifacts" / "ref_kernels" / "goodpjw2008_enveda-casmi-virtual-np-e180x-1-1-lb-0-509" / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"

KERNELS = [
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v146_kernel", "casmi26-sota-v146-vt-d2-s2m-isolated.ipynb", False, False, True),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v147_kernel", "casmi26-sota-v147-main-contrastive-only.ipynb", False, True, False),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v148_kernel", "casmi26-sota-v148-main-contrastive-d2cal.ipynb", False, True, False),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v149_kernel", "casmi26-sota-v149-pc-scalelocked-d2.ipynb", True, False, False),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v150_kernel", "casmi26-sota-v150-clean-synergy-s2m-d2.ipynb", True, True, True),
]


def _extract_frozen(nb: dict) -> tuple[str, str]:
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        if "FROZEN_B64 =" in src:
            s_mark = "FROZEN_SHA256 = '"
            s_pos = src.find(s_mark) + len(s_mark)
            sha = src[s_pos:src.find("'", s_pos)]
            b_mark = "FROZEN_B64 = '"
            b_pos = src.find(b_mark) + len(b_mark)
            b64 = src[b_pos:src.find("'", b_pos)]
            return sha, b64
    raise AssertionError("FROZEN_B64 cell not found")


@pytest.mark.parametrize("kdir,nb_name,pc_changed,main_changed,vt_changed", KERNELS)
def test_v146_to_v150_isolation_and_validity(kdir: str, nb_name: str, pc_changed: bool, main_changed: bool, vt_changed: bool):
    base_nb = json.loads(BASE_509.read_text(encoding="utf-8"))
    base_sha, _ = _extract_frozen(base_nb)
    base_main = "".join(next(c["source"] for c in base_nb["cells"] if "def _swap_to_ours" in "".join(c.get("source", []))))
    base_vt = "".join(next(c["source"] for c in base_nb["cells"] if "VT_RULE =" in "".join(c.get("source", []))))

    p = ROOT / kdir / nb_name
    assert p.is_file(), p
    assert p.stat().st_size < 1_045_000

    meta = json.loads((ROOT / kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == nb_name
    assert meta["kernel_sources"] == ["popwenman/casmi26-scorer-train-v80"]
    assert "ahmedberatozer/casmi26-dreamsfp-d2" in meta["dataset_sources"]
    assert "abhishek6545/casmi26-spec2mol-np" in meta["dataset_sources"]

    nb = json.loads(p.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            ast.parse("".join(c.get("source", [])))

    sha, b64 = _extract_frozen(nb)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == sha

    cur_main = "".join(next(c["source"] for c in nb["cells"] if "def _swap_to_ours" in "".join(c.get("source", []))))
    cur_vt = "".join(next(c["source"] for c in nb["cells"] if "VT_RULE =" in "".join(c.get("source", []))))

    # v80 selection MUST remain preserved in ALL v146-v150 arms
    assert "_own = [h for h in _hits if 'scorer-train-v80' in str(h)]" in cur_main

    if pc_changed:
        assert sha != base_sha
        frozen = json.loads(raw.decode("utf-8"))
        pc_src = "".join(next(c["source"] for c in frozen["cells"] if "UnifiedLogitBank" in "".join(c.get("source", []))))
        runner_txt = None
        for node in ast.parse(pc_src).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RUNNER" for t in node.targets):
                runner_txt = ast.literal_eval(node.value)
        assert runner_txt is not None
        ast.parse(runner_txt)
        assert "'drop_fold0': False" in runner_txt and "'calibrate_scale': True" in runner_txt
    else:
        assert sha == base_sha

    if main_changed:
        assert "s2m_main_runner.py" in cur_main and cur_main != base_main
    else:
        assert cur_main == base_main

    if vt_changed:
        assert cur_vt != base_vt
        ns = {}
        exec(cur_vt.split("def _vt_overlay")[0], ns)
        vtr = base64.b64decode(ns["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
        ast.parse(vtr)
        assert "'drop_fold0': False" in vtr and "'calibrate_scale': True" in vtr and "'w_s2m_ct': 0.2" in vtr
        assert ns["VT_CFG"]["DEVICE"] == "cuda"
        assert len(ns["VT_CFG"]["NEURAL"]) == 2
    else:
        assert cur_vt == base_vt
