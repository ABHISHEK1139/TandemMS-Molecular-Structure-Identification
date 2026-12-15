"""Build a small CPU Kaggle probe that must actually execute modern EMA MIST."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/kaggle_mist2026_runtime_probe_20261212"
FIXTURE = ROOT / "artifacts/mist2026_runtime_smoke_20261212"


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    fixture_paths = [FIXTURE / "candidate_plan.json", FIXTURE / "multi_labels.tsv",
                     *sorted((FIXTURE / "subforms").glob("*.json"))]
    files = {p.relative_to(FIXTURE).as_posix(): p.read_text(encoding="utf-8") for p in fixture_paths}
    files["mist2026_predict.py"] = (ROOT / "scripts/experiment_mist2026.py").read_text(encoding="utf-8")
    reference_path = FIXTURE / "scores.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    assets = json.loads((ROOT / "kaggle_v161_kernel/build-manifest.json").read_text(encoding="utf-8"))["assets"]
    payload = {"files": files, "reference": reference, "assets": assets,
               "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest()}
    source = '''# Runtime parity probe only. This is not a competition submission.
from pathlib import Path
import hashlib, json, platform, subprocess, sys, zipfile
PAYLOAD = __PAYLOAD__
root = Path('/kaggle/working')
mount = Path('/kaggle/input')
abi = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheels = [p for p in mount.rglob('rdkit-*.whl') if '2026.3.3' in p.name and f'-{abi}-{abi}-' in p.name]
assert len(wheels) == 1, [p.name for p in wheels]
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall', str(wheels[0])], check=True)
from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
checkpoints = list(mount.rglob('mist_canopus_aug.ckpt'))
assert len(checkpoints) == 1, [str(p) for p in checkpoints]
dataset = checkpoints[0].parent
for name, expected in PAYLOAD['assets'].items():
    assert hashlib.sha256((dataset/name).read_bytes()).hexdigest() == expected, name
work = root/'mist_runtime_probe'
work.mkdir(exist_ok=False)
for name, text in PAYLOAD['files'].items():
    path = work/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
for archive_name, directory in [('MIST-main.zip.blob','modern'), ('mist_src.zip.blob','legacy')]:
    target = work/directory
    target.mkdir()
    with zipfile.ZipFile(dataset/archive_name) as archive:
        for member in archive.infolist():
            assert (target/member.filename).resolve().is_relative_to(target.resolve()), member.filename
        archive.extractall(target)
repos = [p.parent.parent.parent for p in (work/'modern').rglob('mist/models/scaled_mist.py')]
assert len(repos) == 1, [str(p) for p in repos]
# p is <repo>/src/mist/models/scaled_mist.py; use <repo> for the official adapter.
repo = repos[0].parent
command = [sys.executable, str(work/'mist2026_predict.py'), '--labels',str(work/'multi_labels.tsv'),
           '--subforms',str(work/'subforms'), '--output',str(work/'prediction'),
           '--checkpoint',str(checkpoints[0]), '--repo',str(repo),
           '--candidate-plan',str(work/'candidate_plan.json'), '--formula-source','candidate_pool',
           '--device','cpu','--threads','2','--batch-size','8']
subprocess.run(command, check=True)
scores = json.loads((work/'prediction/scores.json').read_text())
reference = PAYLOAD['reference']
assert set(scores) == set(reference)
errors = []
for mid, values in scores.items():
    assert set(values) == set(reference[mid]), mid
    errors.extend(abs(score-reference[mid][key]) for key, score in values.items())
assert len(errors) == 20, len(errors)
maximum = max(errors)
assert maximum < 1e-5, maximum
inference = json.loads((work/'prediction/inference.json').read_text())
assert inference['predicted_pairs'] == 5 and inference['parameter_count'] == 72296996
report = {'status':'PASS','kind':'offline actual EMA checkpoint inference parity, CPU',
          'molecules':len(scores),'formula_pairs':5,'candidate_scores':len(errors),
          'max_absolute_score_error':maximum,'tolerance':1e-5,
          'assets_sha256':PAYLOAD['assets'],'reference_sha256':PAYLOAD['reference_sha256'],
          'python':platform.python_version(),'inference':inference,
          'competition_score':None,'competition_submission':False,
          'interpretation':'Runtime proof only; all tested fixed ranking overlays failed promotion.'}
(root/'mist_runtime_probe_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
'''.replace("__PAYLOAD__", repr(payload))
    ast.parse(source)
    code = OUT / "runtime_probe.py"
    code.write_text(source, encoding="utf-8")
    metadata = {"id": "abhishek6545/casmi26-mist2026-actual-runtime-parity-probe",
                "title": "CASMI26 MIST2026 actual runtime parity probe", "code_file": code.name,
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
                "dataset_sources": ["abhishek6545/casmi26-mist2026-canopus-runtime", "metric/rdkit-2026-3-3-wheel"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    manifest = {"kernel": metadata["id"], "cpu_only": True, "competition_submission": False,
                "script_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
                "reference_sha256": payload["reference_sha256"], "assets_sha256": assets,
                "adapter_sha256": hashlib.sha256(files["mist2026_predict.py"].encode()).hexdigest(),
                "fixture_files_sha256": {p: hashlib.sha256(t.encode()).hexdigest() for p, t in files.items()}}
    (OUT / "build-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build()
