"""Unit & integration tests for the v151 - v155 cleanly isolated experiment suite."""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_v151_to_v155_suite as b151  # noqa: E402


KERNEL_SPECS = [
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v151_kernel", "casmi26-sota-v151-vt-d2tancos-clean.ipynb", "abhishek6545/casmi26-sota-v151-vt-d2tancos-clean"),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v152_kernel", "casmi26-sota-v152-main-3way-d2-clean.ipynb", "abhishek6545/casmi26-sota-v152-main-3way-d2-clean"),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel", "casmi26-sota-v153-trainret-mp4-monotonic.ipynb", "abhishek6545/casmi26-sota-v153-trainret-mp4-monotonic"),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel", "casmi26-sota-v154-rr8-lock1-alpha050.ipynb", "abhishek6545/casmi26-sota-v154-rr8-lock1-alpha050"),
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel", "casmi26-sota-v155-clean-synergy-v2.ipynb", "abhishek6545/casmi26-sota-v155-clean-synergy-v2"),
]


def _load_nb(kdir: str, fname: str) -> dict:
    p = ROOT / kdir / fname
    assert p.is_file(), f"Missing generated notebook {p}"
    assert p.stat().st_size < 1_045_000, f"{fname} too large: {p.stat().st_size}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_all_v151_to_v155_kernels_parse_and_have_valid_metadata():
    for kdir, fname, slug in KERNEL_SPECS:
        nb = _load_nb(kdir, fname)
        for idx, c in enumerate(nb["cells"]):
            if c.get("cell_type") == "code":
                ast.parse("".join(c.get("source", [])), filename=f"{fname}:cell{idx}")
        meta = json.loads((ROOT / kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == slug
        assert meta["code_file"] == fname
        assert "popwenman/casmi26-scorer-train-v80" in meta["kernel_sources"]
        assert "ahmedberatozer/casmi26-dreamsfp-d2" in meta["dataset_sources"]
        assert "abhishek6545/casmi26-spec2mol-np" in meta["dataset_sources"]
        assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]
        assert meta["enable_internet"] is False
        assert meta["enable_gpu"] is True


def test_v151_and_v155_vt_keep_stage1_untouched_and_drop_v2_and_s2m_ct():
    for kdir, fname in [
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v151_kernel", "casmi26-sota-v151-vt-d2tancos-clean.ipynb"),
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel", "casmi26-sota-v155-clean-synergy-v2.ipynb"),
    ]:
        nb = _load_nb(kdir, fname)
        vt_cell = next("".join(c.get("source", [])) for c in nb["cells"] if "VT_RULE =" in "".join(c.get("source", [])))
        assert "'casmi-scorer-x1full/**/final_model.pt', 0.375" in vt_cell
        assert "casmi26-scorer-v2-model" not in vt_cell.split("_VT_FILES")[0]
        ns = {}
        exec(vt_cell.split("def _vt_overlay")[0], ns)
        vtr = base64.b64decode(ns["_VT_FILES"]["vt_runner.py"]).decode("utf-8")
        ast.parse(vtr)
        assert "bank = fpnet.ModelBank(models + [FOLD0], device=dev)" in vtr
        assert "UnifiedLogitBank" not in vtr
        assert "spec2mol_np_best" not in vtr
        assert "_D2_Z[str(mid)]" in vtr
        assert "scores.extend([_tan, _cos]); wts = wts + [0.15, 0.15]" in vtr


def test_v152_and_v155_main_scale_locked_and_no_s2m_ct():
    for kdir, fname in [
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v152_kernel", "casmi26-sota-v152-main-3way-d2-clean.ipynb"),
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel", "casmi26-sota-v155-clean-synergy-v2.ipynb"),
    ]:
        nb = _load_nb(kdir, fname)
        c9 = next("".join(c.get("source", [])) for c in nb["cells"] if "def _swap_to_ours" in "".join(c.get("source", [])))
        assert "s2m_main_runner" not in c9
        assert "_clean_main_runner.py" in c9
        assert "'w_kit': 0.7" in c9
        assert "'w_x1': 0.15" in c9
        assert "'w_d2_tan': 0.075" in c9
        assert "'w_d2_cos': 0.075" in c9
        assert "spec2mol_np_best" not in c9
        assert "encode_molecules" not in c9
        # v152 strictly leaves VT and RR8 untouched
        if kdir == "kernels/04_strong_private_0.355_to_0.359/kaggle_v152_kernel":
            c2 = next("".join(c.get("source", [])) for c in nb["cells"] if "V8 = " in "".join(c.get("source", [])))
            assert "V8 = 'MASS'" in c2
            vt_cell = next("".join(c.get("source", [])) for c in nb["cells"] if "VT_RULE =" in "".join(c.get("source", [])))
            assert "casmi26-scorer-v2-model" in vt_cell


def test_v153_and_v155_trainret_monotonic_rule_and_isolation():
    for kdir, fname in [
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel", "casmi26-sota-v153-trainret-mp4-monotonic.ipynb"),
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel", "casmi26-sota-v155-clean-synergy-v2.ipynb"),
    ]:
        nb = _load_nb(kdir, fname)
        tr_cell = next("".join(c.get("source", [])) for c in nb["cells"] if "def _run_trainret_v153" in "".join(c.get("source", [])))
        ast.parse(tr_cell)
        assert "if old_i <= target_pos:" in tr_cell
        assert "if mp >= 4" in tr_cell
        assert "0.97" in tr_cell and "0.9" in tr_cell and "0.85" in tr_cell
        assert "enveda-180" in tr_cell


def test_v154_and_v155_rr8_lock1_and_alpha050():
    for kdir, fname in [
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel", "casmi26-sota-v154-rr8-lock1-alpha050.ipynb"),
        ("kernels/04_strong_private_0.355_to_0.359/kaggle_v155_kernel", "casmi26-sota-v155-clean-synergy-v2.ipynb"),
    ]:
        nb = _load_nb(kdir, fname)
        c2 = next("".join(c.get("source", [])) for c in nb["cells"] if "V8 = " in "".join(c.get("source", [])))
        assert "V8 = 'BOTH'" in c2
        assert "RR8_ALPHA = 0.5" in c2
        c15 = next("".join(c.get("source", [])) for c in nb["cells"] if "_RR8_OVERLAY =" in "".join(c.get("source", [])))
        ov_line = next(l for l in c15.splitlines() if l.startswith("_RR8_OVERLAY = "))
        ov = ast.literal_eval(ov_line[len("_RR8_OVERLAY = "):])
        assert "(s == smis[0]) or (facts(s)[1] in train_keys)" in ov
        import hashlib
        assert hashlib.sha256(ov.encode()).hexdigest() in c15


def test_clean_main_scale_locking_helper():
    # Verify _z_stats preserves exact per-molecule (mu_k, sd_k) distribution and handles NaNs cleanly
    ns: dict = {}
    exec(compile(b151.CLEAN_MAIN_RUNNER_PY, "<clean_main>", "exec"), ns)
    raw = np.array([1.2, 2.4, np.nan, -0.5, 0.3], dtype=np.float64)
    z, mu, sd = ns["_z_stats"](raw)
    assert np.isclose(z[np.isfinite(raw)].mean(), 0.0, atol=1e-7)
    assert np.isclose(z[np.isfinite(raw)].std(ddof=0), 1.0, atol=1e-7)
    assert z[2] == 0.0
    # Applying exact (mu, sd) onto outside scores preserves scale
    out_raw = np.array([2.4, np.nan], dtype=np.float64)
    zo, _, _ = ns["_z_stats"](out_raw, mu, sd)
    assert np.isclose(zo[0], z[1], atol=1e-7)
    assert zo[1] == 0.0
