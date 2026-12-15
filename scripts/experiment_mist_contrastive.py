"""Frozen CANOPUS contrastive retrieval experiment; never modifies shared runtimes.

Run smoke on CPU before infer on CUDA. Candidate formulas and canonical identities
come only from the existing frozen plan. Evaluation is a separate read-only join
against frozen truths and rankings. All experiment outputs are exclusive creates.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
import urllib.request

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/mist_contrastive_eval_20261212"
COHORT = ROOT / "artifacts/mist_np_gate_20261212"
SOURCE = ROOT / "temp_probe/mist/repo/src"
MODEL_ID = "legacy_canopus_contrastive_pretrain"
MD5 = "83ea82bf0b1e1ac7dbfbab5905ddcd1e"
SIZE = 64950696
CHECKPOINT = WORK / "mist_contrastive_canopus_pretrain.ckpt"
PLAN_HASH = "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
BASELINE_HASH = "876324448d9fef21cc07f4dd7c4273408cd20b1e50ce303b775b9990c73c7052"
TIERS = ("DC", "D1", "D2")
KEY = re.compile(r"[A-Z]{14}\Z")


def digest(path, kind="sha256"):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, default=str)
        handle.write("\n")


def capture_sources():
    prefix = "https://raw.githubusercontent.com/samgoldman97/mist/126649324655f00f8a8707f75a0c0492b11cbb4f/"
    names = {
        "contrastive_model.py": "src/mist/models/contrastive_model.py",
        "retrieval_contrast.py": "src/mist/retrieval_contrast.py",
        "quickstart_00_download.sh": "quickstart/00_download_models.sh",
        "quickstart_01_run.sh": "quickstart/01_run_models.sh",
        "contrastive_training.yaml": "configs/canopus_compare/canopus_contrastive_mist.yaml",
    }
    records = {}
    for name, relative in names.items():
        path = WORK / f"official_{name}"
        if not path.exists():
            with urllib.request.urlopen(prefix + relative, timeout=60) as response, path.open("xb") as handle:
                handle.write(response.read())
        records[name] = {"path": str(path), "sha256": digest(path), "url": prefix + relative}
    for name, local in (("contrastive_model.py", SOURCE / "mist/models/contrastive_model.py"),
                        ("retrieval_contrast.py", SOURCE / "mist/retrieval_contrast.py")):
        local_text = local.read_text(encoding="utf-8")
        official_path = Path(records[name]["path"])
        official_text = official_path.read_text(encoding="utf-8")
        records[name]["local_raw_sha256"] = digest(local)
        records[name]["normalized_lf_sha256"] = hashlib.sha256(local_text.encode("utf-8")).hexdigest()
        if local_text != official_text:
            raise RuntimeError(f"Local contrastive numerical source differs from pinned upstream: {local}")
    return records


def load_model():
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected official RDKit2026.03.3, got {rdBase.rdkitVersion}")
    if CHECKPOINT.stat().st_size != SIZE or digest(CHECKPOINT, "md5") != MD5:
        raise RuntimeError("Contrastive checkpoint does not match the official release")
    if "mist" in sys.modules:
        raise RuntimeError("Run this adapter in an isolated process, without modern mist imported")
    sys.path.insert(0, str(ROOT / "artifacts/kaggle_dataset_mist"))
    from mist_min_infer import _install_pl_stubs
    _install_pl_stubs()
    sys.path.insert(0, str(SOURCE))
    from mist.models import base
    from mist.models.contrastive_model import ContrastiveModel
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    params = copy.deepcopy(checkpoint["hyper_parameters"])
    model = base.build_model(**params)
    if not isinstance(model, ContrastiveModel):
        raise TypeError(f"Expected exact legacy ContrastiveModel, got {type(model)}")
    state_result = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if state_result.missing_keys or state_result.unexpected_keys:
        raise RuntimeError("Strict checkpoint loading did not preserve every parameter")
    model.eval()
    merged = copy.deepcopy(params["base_model_hparams"])
    merged.update(params)
    base_fingerprints = params["base_model_hparams"]["fp_names"]
    if (base_fingerprints != ["morgan4096"] or model.main_model.output_size != 4096
            or model.mol_aux_encoder.in_features != 4096 or model.dist_name != "cosine"):
        raise RuntimeError("Unexpected official base fingerprint, learned head or retrieval distance contract")
    # The released wrapper retains fp_names=[morgan2048], an unused constructor
    # default. Upstream retrieval reads Morgan4096 from its HDF library instead;
    # both the base model and learned 4096->256 candidate head establish the input.
    merged["fp_names"] = base_fingerprints
    return model, merged, {
        "path": str(CHECKPOINT), "url": "https://zenodo.org/records/8316682/files/mist_contrastive_canopus_pretrain.ckpt",
        "size_bytes": SIZE, "md5": MD5, "sha256": digest(CHECKPOINT),
        "epoch": checkpoint.get("epoch"), "global_step": checkpoint.get("global_step"),
        "hyper_parameters": params, "strict_state_loading": True,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "contrastive_latent": model.contrastive_latent,
        "candidate_encoder": str(model.mol_aux_encoder),
        "license": "Zenodo other-open; no further model-license description",
        "source_commit": "126649324655f00f8a8707f75a0c0492b11cbb4f",
        "source_head_sha256": digest(SOURCE / "mist/models/contrastive_model.py"),
        "source_retrieval_sha256": digest(SOURCE / "mist/retrieval_contrast.py"),
        "lightning_stub_sha256": digest(ROOT / "artifacts/kaggle_dataset_mist/mist_min_infer.py"),
    }


def inputs():
    plan_path = COHORT / "inference/candidate_plan.json"
    if digest(plan_path) != PLAN_HASH:
        raise RuntimeError("The candidate plan differs from the frozen experiment")
    plan = read_json(plan_path)
    with (COHORT / "inference/multi_labels.tsv").open(encoding="utf-8", newline="") as handle:
        labels = list(csv.DictReader(handle, delimiter="\t"))
    pairs = {}
    for record in plan:
        if set(record["prediction_name"]) != set(record["by_formula"]):
            raise ValueError(f"Formula/prediction mismatch: {record['mid']}")
        flat = [key for keys in record["by_formula"].values() for key in keys]
        if len(flat) != len(set(flat)) or set(flat) != set(record["smiles_by_key"]) or any(not KEY.fullmatch(k) for k in flat):
            raise ValueError(f"Malformed canonical candidate plan: {record['mid']}")
        for formula, name in record["prediction_name"].items():
            if name in pairs:
                raise ValueError(f"Duplicate formula label: {name}")
            pairs[name] = formula
    if len(labels) != 6282 or len(plan) != 1619 or sum(len(x["smiles_by_key"]) for x in plan) != 98624:
        raise ValueError("The frozen formula, query or candidate counts changed")
    if {row["spec"]: row["formula"] for row in labels} != pairs or len(set(row["spec"] for row in labels)) != len(labels):
        raise ValueError("Labels do not exactly match candidate-derived formulas")
    return plan, labels


def featurizer(params):
    from mist.data.featurizers import PeakFormulaTest
    kwargs = copy.deepcopy(params)
    kwargs.update(subform_folder=str(COHORT / "inference/subforms"), cache_featurizers=False,
                  forward_labels=None, forward_aug_folder=None, augment_data=False)
    return PeakFormulaTest(**kwargs)


def feature(row, official):
    from mist.data.data import Spectra
    path = COHORT / "inference/subforms" / f"{row['spec']}.json"
    tree = read_json(path)
    if tree["cand_form"] != row["formula"] or tree["cand_ion"] != row["ionization"]:
        raise ValueError(f"Subformula/label disagreement: {row['spec']}")
    spectrum = Spectra(spectra_name=row["spec"], spectra_formula=row["formula"], instrument=row["instrument"])
    result = official.featurize(spectrum, train_mode=False)
    if not all(np.isfinite(np.asarray(result[k])).all() for k in ("form_vec", "ion_vec", "frag_intens")):
        raise ValueError(f"Nonfinite official features: {row['spec']}")
    return result


def manual_feature(row, official):
    """Independent input assembly to detect collation/precision or max-peak changes."""
    from mist import utils
    tree = read_json(COHORT / "inference/subforms" / f"{row['spec']}.json")
    table = tree["output_tbl"]
    forms = list(table["formula"]) if table else []
    ions = list(table["ions"]) if table else []
    intensity = list(table["ms2_inten"]) if table else []
    if official.max_peaks is not None:
        # Preserve the exact legacy released featurizer's cutoff, including len-1.
        keep = np.argsort(intensity)[::-1][:min(len(intensity) - 1, official.max_peaks)]
        forms, ions, intensity = ([values[i] for i in keep] for values in (forms, ions, intensity))
    types = [0] * len(forms) + [3]
    root = tree["cand_form"] if official.cls_type == "ms1" else ""
    form_vec = [utils.formula_to_dense(f) for f in forms]
    form_vec.append(utils.formula_to_dense(root) if root else np.zeros_like(utils.formula_to_dense(tree["cand_form"])))
    ions.append(tree["cand_ion"])
    intensity.append(1.0 if official.cls_type == "ms1" else 0.0)
    intensity = np.asarray(intensity)
    if official.inten_transform == "log":
        intensity = np.log(intensity + 1e-5)
    elif official.inten_transform == "zero":
        intensity = np.zeros_like(intensity)
    elif official.inten_transform == "cat":
        intensity = np.digitize(intensity, np.linspace(0, 1, official.num_inten_bins))
    elif official.inten_transform != "float":
        raise ValueError(official.inten_transform)
    return {"peak_type": np.array(types), "form_vec": np.asarray(form_vec),
            "ion_vec": [utils.get_ion_idx(i) for i in ions], "frag_intens": intensity,
            "name": row["spec"], "magma_fps": np.zeros((len(types), official.aug_nbits)) - 1,
            "magma_aux_loss": False, "instrument": utils.get_instr_idx(row["instrument"])}


def move(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("Nonfinite or zero contrastive embedding norm")
    result = (a * b).sum(axis=-1) / denominator
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite contrastive cosine")
    return result


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "rdkit": rdBase.rdkitVersion, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "script_sha256": digest(__file__), "precision": "FP32; no autocast; TF32 disabled"}


def smoke(output):
    output.mkdir(parents=True, exist_ok=False)
    model, params, checkpoint = load_model()
    primary = capture_sources()
    plan, labels = inputs()
    official = featurizer(params)
    selected = labels[:3]
    actual = [feature(row, official) for row in selected]
    reference = [manual_feature(row, official) for row in selected]
    for a, b in zip(actual, reference):
        for key in ("peak_type", "form_vec", "ion_vec", "frag_intens", "instrument"):
            np.testing.assert_array_equal(a[key], b[key])
    batch, ref_batch = official.collate_fn(actual), official.collate_fn(reference)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, ref_batch[key], rtol=0, atol=0)
    from mist.data.featurizers import FingerprintFeaturizer
    from mist.retrieval_contrast import _cosine_dist
    smiles = list(dict.fromkeys(s for record in plan[:3] for s in record["smiles_by_key"].values()))[:8]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    fps = np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])
    mol_features = FingerprintFeaturizer(fp_names=["morgan4096"])
    for smiles_value, expected in zip(smiles, fps):
        np.testing.assert_array_equal(expected, mol_features.featurize_smiles(smiles_value))
    with torch.inference_mode():
        fp_cpu, spectrum_aux = model.encode_spectra(batch)
        embed_cpu = spectrum_aux["contrast"]
        _, molecule_aux = model.encode_mol({"mols": torch.from_numpy(fps)})
        mol_cpu = molecule_aux["contrast"]
        torch.testing.assert_close(mol_cpu, model.mol_aux_encoder(torch.from_numpy(fps).float()), rtol=0, atol=0)
        if model.contrastive_latent in ("h0", "h0_learned"):
            torch.testing.assert_close(embed_cpu, spectrum_aux["h0"], rtol=0, atol=0)
        elif model.contrastive_latent == "fp":
            torch.testing.assert_close(embed_cpu, fp_cpu, rtol=0, atol=0)
        elif model.contrastive_latent == "aux":
            torch.testing.assert_close(embed_cpu, model.spec_aux_encoder(spectrum_aux["h0"]), rtol=0, atol=0)
        elif model.contrastive_latent == "fp_aux":
            torch.testing.assert_close(embed_cpu, model.spec_aux_encoder(fp_cpu), rtol=0, atol=0)
        else:
            raise ValueError(f"Unsupported official head: {model.contrastive_latent}")
        exact = 1.0 - _cosine_dist(mol_cpu.numpy(), embed_cpu[0].numpy()).reshape(-1)
        np.testing.assert_allclose(cosine(mol_cpu.numpy(), embed_cpu[0].numpy()), exact, rtol=1e-6, atol=1e-7)
        errors = None
        if torch.cuda.is_available():
            model.to("cuda")
            fp_gpu, aux_gpu = model.encode_spectra(move(batch, "cuda"))
            _, mol_gpu = model.encode_mol({"mols": torch.from_numpy(fps).to("cuda")})
            errors = {"fingerprint_max_abs": float((fp_gpu.cpu() - fp_cpu).abs().max()),
                      "spectrum_embedding_max_abs": float((aux_gpu["contrast"].cpu() - embed_cpu).abs().max()),
                      "candidate_embedding_max_abs": float((mol_gpu["contrast"].cpu() - mol_cpu).abs().max())}
            torch.testing.assert_close(fp_gpu.cpu(), fp_cpu, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(aux_gpu["contrast"].cpu(), embed_cpu, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(mol_gpu["contrast"].cpu(), mol_cpu, rtol=2e-4, atol=2e-5)
    report = {"kind": "CPU official-feature, candidate-FP, exact-head and cosine parity; optional CUDA FP32 parity",
              "checkpoint": checkpoint, "environment": environment(), "primary_sources": primary,
              "names": [row["spec"] for row in selected], "candidate_smiles_checked": smiles,
              "independent_feature_assembly_exact": True, "official_morgan_fingerprints_exact": True,
              "strict_official_head_and_candidate_route": True, "official_cosine_parity": True,
              "gpu_parity": errors, "all_checks_passed": True}
    save_json(output / "smoke.json", report)
    print(json.dumps({"smoke": str(output / "smoke.json"), "head": checkpoint["contrastive_latent"], "gpu_parity": errors}), flush=True)


def infer(output):
    proof = read_json(WORK / "cpu_smoke_passed/smoke.json")
    if not proof["all_checks_passed"] or proof["checkpoint"]["sha256"] != digest(CHECKPOINT):
        raise RuntimeError("Run the bounded CPU feature/head parity check first")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen full experiment requires the authorized CUDA environment")
    output.mkdir(parents=True, exist_ok=False)
    model, params, checkpoint = load_model()
    model.to("cuda").eval()
    plan, labels = inputs()
    official = featurizer(params)
    names, predictions = [], []
    input_hash = hashlib.sha256()
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(labels), 8):
            selected = labels[offset:offset + 8]
            batch = official.collate_fn([feature(row, official) for row in selected])
            for row in selected:
                raw = (COHORT / "inference/subforms" / f"{row['spec']}.json").read_bytes()
                input_hash.update(row["spec"].encode() + b"\0" + raw)
            _, auxiliary = model.encode_spectra(move(batch, "cuda"))
            embedded = auxiliary["contrast"].float().cpu().numpy()
            if len(embedded) != len(selected) or not np.isfinite(embedded).all() or np.any(np.linalg.norm(embedded, axis=1) <= 0):
                raise RuntimeError("Incomplete, zero or nonfinite spectrum embeddings")
            predictions.append(embedded)
            names.extend(row["spec"] for row in selected)
            if offset % 400 == 0 or offset + 8 >= len(labels):
                print(f"[contrastive] spectra {len(names)}/{len(labels)} elapsed={time.monotonic()-start:.1f}s", flush=True)
        predictions = np.concatenate(predictions)
        spectrum_of = dict(zip(names, predictions))
        smiles_list = list(dict.fromkeys(s for record in plan for s in record["smiles_by_key"].values()))
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
        candidate_embeddings = []
        for offset in range(0, len(smiles_list), 8):
            selected = smiles_list[offset:offset + 8]
            molecules = [Chem.MolFromSmiles(s) for s in selected]
            if any(m is None for m in molecules):
                raise ValueError("Invalid candidate SMILES in authoritative plan")
            fps = np.stack([generator.GetFingerprintAsNumPy(m) for m in molecules])
            _, auxiliary = model.encode_mol({"mols": torch.from_numpy(fps).to("cuda")})
            embedded = auxiliary["contrast"].float().cpu().numpy()
            if not np.isfinite(embedded).all() or np.any(np.linalg.norm(embedded, axis=1) <= 0):
                raise RuntimeError("Zero or nonfinite candidate embeddings")
            candidate_embeddings.append(embedded)
        candidate_embeddings = np.concatenate(candidate_embeddings)
    candidate_of = dict(zip(smiles_list, candidate_embeddings))
    scores = {}
    for record in plan:
        values = {}
        for formula, keys in record["by_formula"].items():
            query = spectrum_of[record["prediction_name"][formula]]
            candidates = np.stack([candidate_of[record["smiles_by_key"][key]] for key in keys])
            values.update(zip(keys, map(float, cosine(candidates, query))))
        if set(values) != set(record["smiles_by_key"]):
            raise RuntimeError(f"Candidate identity loss at {record['mid']}")
        scores[record["mid"]] = values
    if len(scores) != 1619 or sum(map(len, scores.values())) != 98624 or set(names) != {row["spec"] for row in labels}:
        raise RuntimeError("Inference failed to preserve every frozen pair or candidate")
    save_json(output / "scores.json", scores)
    with (output / "embeddings.npz").open("xb") as handle:
        np.savez_compressed(handle, names=np.asarray(names), spectra=predictions,
                            candidate_smiles=np.asarray(smiles_list), candidates=candidate_embeddings)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "model_id": MODEL_ID,
              "checkpoint": checkpoint, "environment": environment(), "formula_source": "candidate_pool",
              "candidate_plan_sha256": PLAN_HASH, "labels_sha256": digest(COHORT / "inference/multi_labels.tsv"),
              "subform_combined_sha256": input_hash.hexdigest(), "batch_size": 8,
              "distance": "official cosine of spectrum contrast embedding and learned candidate embedding",
              "candidate_fingerprint": "Morgan4096 radius2 no chirality on exact plan representative SMILES",
              "source_head_sha256": digest(SOURCE / "mist/models/contrastive_model.py"),
              "source_feature_sha256": digest(SOURCE / "mist/data/featurizers.py"),
              "predicted_formula_pairs": len(names), "active_plan_records": len(scores),
              "candidate_scores": sum(map(len, scores.values())), "unique_candidate_smiles": len(smiles_list),
              "rejected_inputs": [], "seconds": time.monotonic() - start,
              "smoke_sha256": digest(WORK / "cpu_smoke_passed/smoke.json"),
              "scores_sha256": digest(output / "scores.json"), "embeddings_sha256": digest(output / "embeddings.npz"),
              "truth_or_oracle_formula_read_during_inference": False,
              "provenance_limits": ["Legacy release license is Other Open without further description.",
                                    "Checkpoint training includes CANOPUS/ICEBERG augmentation; full forward-model lineage remains unresolved.",
                                    "Measured CANOPUS source overlap is audited; synthetic overlap and full training membership are unmeasured."]}
    save_json(output / "inference.json", report)
    print(json.dumps({"inference": str(output / "inference.json"), "pairs": len(names), "candidates": report["candidate_scores"],
                      "seconds": report["seconds"], "checkpoint_sha256": checkpoint["sha256"]}), flush=True)
    evaluate(output)


def evaluate(output):
    # Reuse pure evaluator functions; never alter their hard-coded model routing.
    import audit_mist_np_channels as standalone
    import evaluate_mist_np_pair as paired_eval
    scores = read_json(output / "scores.json")
    inference = read_json(output / "inference.json")
    if inference["scores_sha256"] != digest(output / "scores.json") or inference["candidate_plan_sha256"] != PLAN_HASH:
        raise RuntimeError("Inference audit does not bind these scores to the frozen candidate plan")
    plan, labels = inputs()
    plan_of = {r["mid"]: r for r in plan}
    models = {"legacy_ft": read_json(COHORT / "inference/scores.json"),
              "modern_canopus_aug": read_json(ROOT / "artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212/scores.json"),
              MODEL_ID: scores}
    for model, values in models.items():
        if set(values) != set(plan_of):
            raise RuntimeError(f"{model} query identities differ from the plan")
        for mid, mapping in values.items():
            if set(mapping) != set(plan_of[mid]["smiles_by_key"]) or not all(math.isfinite(v) for v in mapping.values()):
                raise RuntimeError(f"{model} candidate identities differ: {mid}")
    overlap_path = ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json"
    absent = set(read_json(overlap_path)["canopus_all_source_no_overlap_official_keys"])
    primary = [r for r in read_json(COHORT / "primary_queries.json")["rows"] if r["included_in_primary_metrics"]]
    truth = read_json(COHORT / "truth_with_identity_flags.json")["rows"]
    if len(primary) != 612 or len({r["official_key14"] for r in primary}) != 612 or len(truth) != 1836 or len(absent) != 212:
        raise ValueError("Primary cohort or measured-source slice differs")
    standalone_rows = []
    for item in truth:
        mid, identity = item["mid"], item["truth_official_key14"]
        values = {model: result.get(mid, {}) for model, result in models.items()}
        row = {"mid": mid, "tier": item["tier"], "truth_official_key14": identity,
               "raw_truth_key14": item["raw_truth_key14"], "mist_supported": item["mist_supported"],
               "raw_identity_changed": item["raw_identity_changed"], "known_alias_reference_leak": item["known_alias_reference_leak"],
               "absent_from_all_measured_canopus_source": identity in absent,
               "n_candidates_raw": item["n_candidates_raw"], "n_scored_candidates": len(values[MODEL_ID]),
               "truth_in_scoreable_plan": identity in values[MODEL_ID],
               "ranks": {model: standalone.worst_rank(v, identity) for model, v in values.items()},
               "truth_tie_sizes": {model: sum(v == mapping[identity] for v in mapping.values()) if identity in mapping else 0
                                   for model, mapping in values.items()}}
        standalone_rows.append(row)
    predicates = {"full612": lambda r: True, "identity_stable580": lambda r: not r["raw_identity_changed"],
                  "absent_from_all_measured_canopus212": lambda r: r["absent_from_all_measured_canopus_source"],
                  "identity_stable_and_absent_measured_canopus199": lambda r: not r["raw_identity_changed"] and r["absent_from_all_measured_canopus_source"]}
    by_slice = {}
    for name, predicate in predicates.items():
        by_slice[name] = {}
        expected_n = {"full612": 612, "identity_stable580": 580,
                      "absent_from_all_measured_canopus212": 212, "identity_stable_and_absent_measured_canopus199": 199}[name]
        for tier in TIERS:
            rows = [r for r in standalone_rows if r["tier"] == tier and predicate(r)]
            if len(rows) != expected_n:
                raise ValueError(f"Unexpected sensitivity denominator: {name}/{tier}")
            metrics = {model: standalone.metrics(rows, model) for model in models}
            compare = {}
            for reference in ("legacy_ft", "modern_canopus_aug"):
                before = [r["ranks"][reference] for r in rows]
                after = [r["ranks"][MODEL_ID] for r in rows]
                compare[reference] = {"delta_MRR@25": metrics[MODEL_ID]["MRR@25"] - metrics[reference]["MRR@25"],
                                      "rescues": {f"{k}->1": sum(a == k and b == 1 for a, b in zip(before, after)) for k in (2, 3, 4, 5)},
                                      "rank1_damage": sum(a == 1 and b != 1 for a, b in zip(before, after))}
            by_slice[name][tier] = {"models": metrics, "contrastive_vs_reference": compare}
    save_json(output / "standalone.json", {"model_id": MODEL_ID, "evaluation_kind": "standalone diagnostic; not promotion evidence",
              "ranking": "descending official contrastive cosine; exact score ties receive worst rank",
              "denominator": "all primary identities including unsupported/empty/absent as zero credit",
              "formula_source": "candidate_pool", "candidate_plan_sha256": PLAN_HASH,
              "scores_sha256": digest(output / "scores.json"), "by_slice": by_slice, "rows": standalone_rows})
    baseline_path = COHORT / "baseline_rows.json"
    if digest(baseline_path) != BASELINE_HASH:
        raise RuntimeError("Frozen baseline rankings changed")
    baseline = read_json(baseline_path)
    if isinstance(baseline, dict):
        baseline = baseline["rows"]
    spec_of = {r["mid"]: r for r in read_json(COHORT / "mist_inputs_unordered.json")["specs"]}
    rows = []
    for record in baseline:
        mid = record["mid"]
        original = record["ordered_smiles"][:25]
        spectrum = spec_of.get(mid)
        eligible = False
        if spectrum is not None:
            mz, intensity = np.asarray(spectrum["mz"]), np.asarray(spectrum["intensity"])
            eligible = (np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)).sum() >= 8
        eligible = bool(eligible and record["d_max"] < 0.825 and record["all_positive"])
        candidate = paired_eval.rerank_same_formula(original, scores.get(mid, {}) if eligible else {}, record["d_max"],
                                                    candidate_keys=record["ordered_official_keys"][:25])
        if set(candidate) != set(original) or len(candidate) != len(original):
            raise RuntimeError("Fixed fusion changed candidate membership")
        if [paired_eval.molecular_formula(s) for s in candidate] != [paired_eval.molecular_formula(s) for s in original]:
            raise RuntimeError("Fixed fusion changed formula slots")
        full = candidate + record["ordered_smiles"][25:]
        identity_by_smiles = dict(zip(record["ordered_smiles"], record["ordered_official_keys"]))
        keys = [identity_by_smiles[s] for s in full]
        identity = record["truth_official_key14"]
        before_keys = record["ordered_official_keys"]
        before = before_keys.index(identity) + 1 if identity in before_keys else -1
        if before != record["baseline_rank"]:
            raise RuntimeError("Frozen baseline rank/identity disagreement")
        rows.append({"mid": mid, "tier": record["tier"], "eligible": eligible,
                     "truth_official_key14": identity, "official_alias_query": record["official_alias_query"],
                     "baseline_rank": before, "mist_rank": keys.index(identity) + 1 if identity in keys else -1,
                     "raw_identity_changed": record["raw_identity_changed"],
                     "known_alias_reference_leak": record["known_alias_reference_leak"],
                     "absent_from_measured_canopus": identity in absent, "changed": candidate != original,
                     "all_positive": record["all_positive"]})
    if len(rows) != 1836 or any(sum(r["tier"] == t for r in rows) != 612 for t in TIERS):
        raise ValueError("Paired gate did not retain every primary query")
    filters = {"by_tier": lambda r: True, "excluding_tautomer_alias_query": lambda r: not r["official_alias_query"],
               "identity_stable_sensitivity": lambda r: not r["raw_identity_changed"],
               "no_measured_canopus_source_overlap": lambda r: r["absent_from_measured_canopus"],
               "no_measured_canopus_source_overlap_and_identity_stable": lambda r: r["absent_from_measured_canopus"] and not r["raw_identity_changed"]}
    screens = {name: {tier: paired_eval.paired([r for r in rows if r["tier"] == tier and predicate(r)]) for tier in TIERS}
               for name, predicate in filters.items()}
    dc_ok = all(s["DC"]["delta_MRR@25"] > 0 for s in screens.values())
    d1_ok = all(s["D1"]["delta_MRR@25"] >= -1e-12 for s in screens.values())
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "model_id": MODEL_ID,
              "baseline": "frozen local 31-feature/12 rankers/2 FPNet; not deployed 0.524 frontier",
              "change": "official legacy CANOPUS contrastive channel; same fixed equal-RRF60 first25 same-formula permutation",
              "method_id": "same_formula_rrf60_top25_lib0825_pos_hplus8_v1", "formula_source": "candidate_pool",
              "candidate_plan_sha256": PLAN_HASH, "baseline_rows_sha256": BASELINE_HASH,
              "scores_sha256": digest(output / "scores.json"), "checkpoint_sha256": inference["checkpoint"]["sha256"],
              "shared_runtime_sha256": digest(ROOT / "src/inference/mist_channel.py"),
              "paired_functions_sha256": digest(ROOT / "scripts/evaluate_mist_np_pair.py"),
              "standalone_functions_sha256": digest(ROOT / "scripts/audit_mist_np_channels.py"),
              "overlap_report_sha256": digest(overlap_path), **screens,
              "dc_improved": dc_ok, "d1_nonregression": d1_ok, "decision": "KEEP" if dc_ok and d1_ok else "REJECT",
              "caveats": ["Legacy baseline spectrum selection uses labeled mass agreement; not deployment parity.",
                          "DC coverage is manufactured and D1 includes query-library evidence.",
                          "CANOPUS measured pretraining overlap inflates full cohort; synthetic overlap is unmeasured.",
                          "Contrastive weights retain Other Open licensing and unresolved legacy forward-model lineage.",
                          "A local KEEP would be a mechanism-screen result, not a Kaggle forecast or submission approval."],
              "kernel_version": None, "submission_ref": None, "kaggle_score": None, "rows": rows}
    save_json(output / "paired_gate.json", report)
    print(json.dumps({"paired_gate": str(output / "paired_gate.json"), "decision": report["decision"],
                      "deltas": {name: {t: s[t]["delta_MRR@25"] for t in TIERS} for name, s in screens.items()},
                      "standalone_full": {t: by_slice["full612"][t]["models"][MODEL_ID]["MRR@25"] for t in TIERS}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "infer", "evaluate"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261212)
    output = args.output or WORK / ("cpu_smoke_passed" if args.stage == "smoke" else "full_gpu")
    {"smoke": smoke, "infer": infer, "evaluate": evaluate}[args.stage](output)


if __name__ == "__main__":
    main()
