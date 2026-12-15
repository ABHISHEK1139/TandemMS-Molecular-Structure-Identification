"""Regenerate the verified v158 notebook plus one validated MIST overlay.

The original 45 cell sources remain byte-identical. Model runtime, hashes and
promotion receipt are embedded in one additional cell for offline execution.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v158_kernel/casmi26-v158-strat-prean2.ipynb"
BASELINE_SHA256 = "63f8d0b41a11d6f7534314fce8cebfacbc2cccf7b7b06ce6da0f8eaff2559e73"
METHOD = "same_formula_rrf60_top25_lib0825_pos_hplus8_v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_gate(gate_path, model, checkpoint_sha):
    if not gate_path.is_file():
        raise RuntimeError("Apply mode requires the saved genuine-NP paired gate")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("decision") != "KEEP" or not gate.get("dc_improved") or not gate.get("d1_nonregression"):
        raise RuntimeError("The paired DC/D1 gate rejected this overlay")
    if gate.get("model_id") != model or gate.get("method_id") != METHOD:
        raise RuntimeError("Gate checkpoint or ranking method differs")
    if gate.get("checkpoint_sha256") != checkpoint_sha:
        raise RuntimeError("Gate weights differ from deployment weights")
    if gate.get("runtime_source_sha256") != sha256(ROOT / "src/inference/mist_channel.py"):
        raise RuntimeError("MIST runtime changed after paired evaluation")
    if gate.get("identity_stable_sensitivity", {}).get("DC", {}).get("baseline", {}).get("n") != 580:
        raise RuntimeError("Missing prespecified identity-stable sensitivity")
    if model == "modern_canopus_aug":
        absent = gate.get("no_measured_canopus_source_overlap") or {}
        if absent.get("DC", {}).get("baseline", {}).get("n") != 212:
            raise RuntimeError("Missing measured-CANOPUS-source sensitivity")
    for field, path in (("scores_sha256", gate.get("scores_path")),
                        ("baseline_rows_sha256", ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json")):
        if not path or sha256(path) != gate.get(field):
            raise RuntimeError(f"Gate input changed: {field}")
    return gate


def build(output, mode="audit", model="legacy_ft"):
    if model not in ("legacy_ft", "modern_canopus_aug") or mode not in ("audit", "apply"):
        raise ValueError("Unknown model or deployment mode")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if sha256(BASELINE) != BASELINE_SHA256:
        raise RuntimeError("The verified v158 source changed; audit it before rebuilding")
    metadata = json.loads((BASELINE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    notebook = json.loads(BASELINE.read_text(encoding="utf-8"))
    original_sources = [cell["source"] for cell in notebook["cells"]]
    paths = {
        "mist_channel.py": ROOT / "src/inference/mist_channel.py",
        "mist_frontier_overlay.py": ROOT / "src/inference/mist_frontier_overlay.py",
        "mist_min_infer.py": ROOT / "scripts/mist_min_infer.py",
    }
    modern = model == "modern_canopus_aug"
    if modern:
        paths["mist2026_predict.py"] = ROOT / "scripts/experiment_mist2026.py"
    modules = {name: path.read_text(encoding="utf-8") for name, path in paths.items()}
    for source in modules.values():
        ast.parse(source)
    if modern:
        assets_dir = ROOT / "artifacts/kaggle_dataset_mist2026"
        asset_names = ("mist_canopus_aug.ckpt", "MIST-main.zip.blob", "mist_src.zip.blob", "mist_min_infer.py", "LICENSE.md", "NOTICE.md")
        checkpoint = "mist_canopus_aug.ckpt"
        dataset = "abhishek6545/casmi26-mist2026-canopus-runtime"
        slug, title = "casmi26-v161-mist2026-frontier", "CASMI26 v161 MIST2026 frontier"
        gate_path = ROOT / "artifacts/validation/mist2026_np_gate_decision_20261212.json"
    else:
        assets_dir = ROOT / "artifacts/kaggle_dataset_mist"
        asset_names = ("mist_ft_best.ckpt", "mist_src.zip", "mist_min_infer.py")
        checkpoint = "mist_ft_best.ckpt"
        dataset = "abhishek6545/casmi26-mist-ft"
        slug, title = "casmi26-v160-mist-frontier", "CASMI26 v160 MIST frontier"
        gate_path = ROOT / "artifacts/validation/mist_np_gate_decision_20261212.json"
    assets = {name: sha256(assets_dir / name) for name in asset_names}
    config = {"mode": mode, "model_id": model, "checkpoint_file": checkpoint,
              "assets": assets, "baseline_notebook_sha256": BASELINE_SHA256,
              "local_gate_required": mode == "apply", "one_mechanism": METHOD}
    if mode == "apply":
        validate_gate(gate_path, model, assets[checkpoint])
        config["gate_sha256"] = sha256(gate_path)
    cell = f'''# Audited MIST overlay: authoritative source embedded by the frontier builder.
import json as _mj, subprocess as _ms, sys as _my
from pathlib import Path as _MP
_MWORK = _MP('/kaggle/working')
_MCODE = _MWORK / 'mist_overlay_code'
_MCODE.mkdir(exist_ok=True)
_MMODULES = {modules!r}
for _mn, _mt in _MMODULES.items():
    (_MCODE / _mn).write_text(_mt, encoding='utf-8')
_MCONFIG = {config!r}
(_MCODE / 'config.json').write_text(_mj.dumps(_MCONFIG, indent=2), encoding='utf-8')
_MHITS = sorted(_MP('/kaggle/input').rglob(_MCONFIG['checkpoint_file']))
assert len(_MHITS) == 1, f'Expected one attached MIST checkpoint, found {{len(_MHITS)}}'
_MCMD = [_my.executable, str(_MCODE / 'mist_frontier_overlay.py'),
         '--competition', str(COMP), '--work', str(_MWORK), '--dataset', str(_MHITS[0].parent),
         '--config', str(_MCODE / 'config.json')]
if _MCONFIG['mode'] == 'apply':
    _MCMD.append('--apply')
_ms.run(_MCMD, check=True)
assert (_MWORK / 'mist_overlay_audit.json').is_file(), 'Missing MIST execution receipt'
'''
    ast.parse(cell)
    for index, row in enumerate(notebook["cells"]):
        assert row["source"] == original_sources[index]
        if row["cell_type"] == "code":
            row["execution_count"], row["outputs"] = None, []
    notebook["cells"].append({"cell_type": "code", "execution_count": None,
                              "metadata": {}, "outputs": [], "source": cell.splitlines(keepends=True)})
    filename = slug + ".ipynb"
    (output / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    metadata.update(id="abhishek6545/" + slug, title=title, code_file=filename)
    if dataset not in metadata["dataset_sources"]:
        metadata["dataset_sources"].append(dataset)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    manifest = {**config, "notebook": str((output / filename).resolve()),
                "notebook_sha256": sha256(output / filename), "baseline_cells_preserved": len(original_sources),
                "embedded_modules_sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in modules.items()},
                "dataset_sources": metadata["dataset_sources"], "kernel": metadata["id"],
                "kaggle_version": None, "submission_ref": None, "kaggle_score": None}
    (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("audit", "apply"), default="audit")
    parser.add_argument("--model", choices=("legacy_ft", "modern_canopus_aug"), default="legacy_ft")
    args = parser.parse_args()
    output = args.output or ROOT / ("kaggle_v161_kernel" if args.model == "modern_canopus_aug" else "kaggle_v160_kernel")
    build(output, args.mode, args.model)
