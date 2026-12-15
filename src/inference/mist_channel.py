"""Formula-conditioned MIST inference and slot-preserving candidate reranking.

The fine-tuned checkpoint supports protonated positive spectra only. Scoring uses
actual precursor masses and the competition's tautomer-canonical identity. Errors
propagate so an all-null run cannot masquerade as a successful experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

SUPPORTED = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200000)
def official_key14(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid candidate SMILES: {smiles!r}")
    return Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(mol))[:14]


@lru_cache(maxsize=200000)
def molecular_formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid candidate SMILES: {smiles!r}")
    return rdMolDescriptors.CalcMolFormula(mol)


def supported_formula(formula: str) -> bool:
    # A full match rejects charged formula strings and unsupported elements.
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    return bool(tokens) and "".join(a + b for a, b in tokens) == formula and {a for a, _ in tokens} <= SUPPORTED


def prepare_runtime(dataset_dir: Path, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    package = work_dir / "mist"
    if not (package / "__init__.py").is_file():
        archive_path = dataset_dir / "mist_src.zip.blob"
        if not archive_path.is_file():
            archive_path = dataset_dir / "mist_src.zip"
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if not (work_dir / member.filename).resolve().is_relative_to(work_dir.resolve()):
                    raise ValueError("Unsafe path in MIST source archive")
            archive.extractall(work_dir)
        unpacked = work_dir / "mist_src"
        if unpacked.exists() and not package.exists():
            unpacked.rename(package)
        # The legacy namespace package has no __init__.py at its root.
        if not (package / "models" / "mist_model.py").is_file():
            raise FileNotFoundError("MIST model source missing from runtime archive")
    return work_dir


def _write_ms(path: Path, mz, intensity, formula: str, precursor_mz: float) -> None:
    header = [f">parentmass {precursor_mz:.8f}", ">ion [M+H]+", f">formula {formula}",
              f"#parentmass {precursor_mz:.8f}", "#ion [M+H]+", f"#formula {formula}", "", ">spec"]
    path.write_text("\n".join(header + [f"{m:.6f} {v:.8e}" for m, v in zip(mz, intensity)]) + "\n", encoding="utf-8")


def compute_mist_scores(specs, cand_lists, dataset_dir, work_dir, device="cpu", *, modern=False):
    """Return (canonical-key scores, audit).

    specs: dictionaries with mid, mz, intensity, precursor_mz, adduct. A caller
    supplies one measured [M+H]+ spectrum per molecule. Candidate lists contain
    SMILES; no truth labels or oracle formula are read by this function.
    """
    import torch
    import pandas as pd

    specs, cand_lists = list(specs), list(cand_lists)
    if len(specs) != len(cand_lists):
        raise ValueError("Spectrum and candidate list counts differ")
    dataset_dir, work_dir = Path(dataset_dir).resolve(), Path(work_dir).resolve()
    if (work_dir / "multi_labels.tsv").exists():
        raise FileExistsError(f"Use a new experiment directory: {work_dir}")
    src_root = prepare_runtime(dataset_dir, work_dir)
    for directory in (str(src_root), str(dataset_dir)):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    ms_dir = work_dir / "ms"
    ms_dir.mkdir(exist_ok=True)
    plans, mgf, labels = [], [], []
    audit = {"requested_molecules": len(specs), "unsupported_adduct": 0,
             "invalid_spectrum": 0, "unsupported_formula_candidates": 0}
    for index, (spectrum, candidates) in enumerate(zip(specs, cand_lists)):
        if spectrum["adduct"] != "[M+H]+":
            audit["unsupported_adduct"] += 1
            continue
        mid = str(spectrum["mid"])
        mz = np.asarray(spectrum["mz"], dtype=np.float64)
        intensity = np.asarray(spectrum["intensity"], dtype=np.float64)
        if mz.shape != intensity.shape or mz.ndim != 1:
            raise ValueError(f"Malformed spectrum arrays for {mid}")
        keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz, intensity = mz[keep], intensity[keep]
        if not len(mz) or not np.isfinite(spectrum["precursor_mz"]) or spectrum["precursor_mz"] <= 0:
            audit["invalid_spectrum"] += 1
            continue
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
        by_formula, smi_by_key = {}, {}
        for smiles in candidates:
            formula = molecular_formula(smiles)
            if not supported_formula(formula):
                audit["unsupported_formula_candidates"] += 1
                continue
            key = official_key14(smiles)
            # Keep the first representative for an official identity consistently.
            if key not in smi_by_key:
                smi_by_key[key] = smiles
                by_formula.setdefault(formula, []).append(key)
        plan = {}
        for form_index, formula in enumerate(by_formula):
            name = f"m{index:06d}_f{form_index:03d}"
            _write_ms(ms_dir / f"{name}.ms", mz, intensity, formula, float(spectrum["precursor_mz"]))
            mgf.extend(["BEGIN IONS", f"FEATURE_ID={name}", f"PEPMASS={spectrum['precursor_mz']:.8f}", "CHARGE=1+"])
            mgf.extend(f"{m:.6f} {v:.8e}" for m, v in zip(mz, intensity))
            mgf.append("END IONS")
            labels.append(dict(spec=name, formula=formula, ionization="[M+H]+", dataset="casmi",
                               compound=name, parentmass=spectrum["precursor_mz"], instrument="timsTOF"))
            plan[formula] = name
        if plan:
            plans.append((mid, by_formula, smi_by_key, plan))
    audit["active_molecules"] = len(plans)
    audit["formula_pairs"] = len(labels)
    if not plans:
        return {}, audit
    (work_dir / "multi.mgf").write_text("\n".join(mgf) + "\n", encoding="utf-8")
    (work_dir / "candidate_plan.json").write_text(json.dumps([
        {"mid": mid, "by_formula": by_formula, "smiles_by_key": smi_by_key, "prediction_name": plan}
        for mid, by_formula, smi_by_key, plan in plans
    ]), encoding="utf-8")
    pd.DataFrame(labels).to_csv(work_dir / "multi_labels.tsv", sep="\t", index=False)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    bootstrap = (
        "import sys,runpy; "
        f"sys.path.insert(0,{str(dataset_dir)!r}); "
        "from mist_min_infer import _install_pl_stubs; _install_pl_stubs(); "
        f"runpy.run_path({str(src_root / 'mist' / 'subformulae' / 'assign_subformulae.py')!r},run_name='__main__')"
    )
    command = [sys.executable, "-c", bootstrap,
               "--spec-files", str(work_dir / "multi.mgf"), "--labels-file", str(work_dir / "multi_labels.tsv"),
               "--output-dir", str(work_dir / "subforms"), "--max-formulae", "50", "--num-workers", "0",
               "--feature-id", "FEATURE_ID", "--mass-diff-thresh", "20"]
    with (work_dir / "subformula.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if modern:
        checkpoint = dataset_dir / "mist_canopus_aug.ckpt"
        expected = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Modern MIST checkpoint differs from the official release")
        modern_root = work_dir / "modern_source"
        modern_root.mkdir()
        with zipfile.ZipFile(dataset_dir / "MIST-main.zip.blob") as archive:
            for member in archive.infolist():
                if not (modern_root / member.filename).resolve().is_relative_to(modern_root.resolve()):
                    raise ValueError("Unsafe path in modern MIST source archive")
            archive.extractall(modern_root)
        repos = list(modern_root.glob("*/src/mist/models/scaled_mist.py"))
        if len(repos) != 1:
            raise RuntimeError("Expected exactly one official modern MIST implementation")
        repo = repos[0].parents[3]
        predictor = Path(__file__).with_name("mist2026_predict.py")
        if not predictor.is_file():
            predictor = Path(__file__).resolve().parents[2] / "scripts/experiment_mist2026.py"
        output = work_dir / "modern_prediction"
        command = [sys.executable, str(predictor), "--labels", str(work_dir / "multi_labels.tsv"),
                   "--subforms", str(work_dir / "subforms"), "--output", str(output),
                   "--checkpoint", str(checkpoint), "--repo", str(repo),
                   "--candidate-plan", str(work_dir / "candidate_plan.json"),
                   "--formula-source", "candidate_pool", "--device", device, "--threads", "4"]
        with (work_dir / "modern_prediction.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        scores = json.loads((output / "scores.json").read_text(encoding="utf-8"))
        if set(scores) != {mid for mid, *_ in plans}:
            raise RuntimeError("Modern MIST molecule identities are incomplete")
        for mid, _, smiles_by_key, _ in plans:
            if set(scores[mid]) != set(smiles_by_key) or not all(np.isfinite(v) for v in scores[mid].values()):
                raise RuntimeError(f"Modern MIST candidate identities are incomplete or nonfinite: {mid}")
        audit.update(model_id="modern_canopus_aug", scored_molecules=len(scores),
                     scored_candidates=sum(map(len, scores.values())), checkpoint_sha256=expected,
                     inference=json.loads((output / "inference.json").read_text(encoding="utf-8")))
        (work_dir / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
        (work_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        return scores, audit
    from mist_min_infer import load_model, predict_folder

    torch.set_num_threads(4)
    runtime_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    model, kwargs = load_model(str(dataset_dir / "mist_ft_best.ckpt"), str(src_root), device=runtime_device)
    names, predictions = predict_folder(model, kwargs, str(work_dir / "multi_labels.tsv"),
                                         str(ms_dir), str(work_dir / "subforms"), device=runtime_device)
    pred_of = dict(zip(names, np.asarray(predictions, dtype=np.float64)))
    if set(pred_of) != {row["spec"] for row in labels}:
        raise RuntimeError("MIST returned incomplete formula-conditioned predictions")
    scores = {}
    fp_cache = {}
    for mid, by_formula, smi_by_key, plan in plans:
        values = {}
        for formula, keys in by_formula.items():
            probability = pred_of[plan[formula]]
            if not np.isfinite(probability).all() or np.linalg.norm(probability) == 0:
                raise RuntimeError(f"Nonfinite or empty MIST fingerprint for {mid}/{formula}")
            for key in keys:
                smiles = smi_by_key[key]
                if smiles not in fp_cache:
                    arr = np.zeros(4096, dtype=np.float32)
                    fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smiles), 2, nBits=4096)
                    DataStructs.ConvertToNumpyArray(fp, arr)
                    fp_cache[smiles] = arr
                fingerprint = fp_cache[smiles]
                value = float(np.dot(probability, fingerprint) / max(1e-12, np.linalg.norm(probability) * np.linalg.norm(fingerprint)))
                values[key] = value
        scores[mid] = values
    audit["scored_molecules"] = len(scores)
    audit["scored_candidates"] = sum(map(len, scores.values()))
    audit["checkpoint_sha256"] = hashlib.sha256((dataset_dir / "mist_ft_best.ckpt").read_bytes()).hexdigest()
    (work_dir / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    (work_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return scores, audit


def rerank_same_formula(smiles, mist_scores, library_max: float, max_library: float = 0.825,
                        rrf_offset: float = 60.0, *, candidate_keys=None):
    """Fuse ranks only among scored candidates occupying the same formula's slots.

    Preserve unsupported candidates and every inter-formula slot exactly. A flat
    new signal leaves the group alone. No injection, truncation, or deduplication
    changes are mixed into this experiment.
    """
    original = list(smiles)
    if not np.isfinite(library_max) or library_max >= max_library or not mist_scores:
        return original
    groups = {}
    keys = [official_key14(s) for s in original] if candidate_keys is None else list(candidate_keys)
    if len(keys) != len(original) or any(not re.fullmatch(r"[A-Z]{14}", key) for key in keys):
        raise ValueError("Frozen canonical identities must align with all candidate SMILES")
    for slot, (smi, key) in enumerate(zip(original, keys)):
        if key in mist_scores and np.isfinite(mist_scores[key]):
            groups.setdefault(molecular_formula(smi), []).append(slot)
    result = original.copy()
    for slots in groups.values():
        if len(slots) < 2:
            continue
        values = np.array([mist_scores[keys[i]] for i in slots], dtype=float)
        if np.ptp(values) <= 1e-12:
            continue
        order = np.argsort(-values, kind="stable")
        mist_rank = np.empty(len(slots), dtype=int)
        mist_rank[order] = np.arange(1, len(slots) + 1)
        baseline_rank = np.arange(1, len(slots) + 1)
        fused = 1 / (rrf_offset + baseline_rank) + 1 / (rrf_offset + mist_rank)
        new_order = np.argsort(-fused, kind="stable")
        for slot, source in zip(slots, new_order):
            result[slot] = original[slots[int(source)]]
    return result
