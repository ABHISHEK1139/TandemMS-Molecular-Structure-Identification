"""Independent source/identity/feature audit of the bounded sparse-MIST branch.

No experiment functions are imported. Only the released chemistry/featurizer
functions shared with the fixed inference adapter are used. Writes exclusive
peer-review receipts; never changes preparation, source data, weights or scores.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "artifacts/mist2026_sparse_finetune_20261212"
OUT = PARENT / "corrected_preparation"
PREPARED = OUT / "prepared.json"
REPO = ROOT / "artifacts/external_models/mist2026/MIST-main"
TRAIN = ROOT / "dataset/train.parquet"
POOL = ROOT / "artifacts/v3_clean/candidate_union.parquet"
NP_ROOT = ROOT / "artifacts/mist_np_gate_20261212"
MSG = ROOT / "assets/mist2026/msg_metadata/official_identities_rdkit2026033.json"
MSG_SHA = "1ea7c5263734ab92738e74ca1ea517141413a4b10eefa35df0b214cabbff1f0b"
IMPLEMENTATION = ROOT / "scripts/experiment_mist2026_sparse_prepare_corrected.py"
IMPLEMENTATION_SHA = "891d2bf85aa8202b0943b6035b092429144f74c56cd3ee112e9439d971ddd863"
CANO = ROOT / "assets/mist2026/canopus_metadata/labels.tsv"
FT = NP_ROOT / "finetune_identity_audit.json"
ADAPTER = ROOT / "scripts/experiment_mist2026.py"
SEED = 20261212
PROTON = 1.00727646677
ELEMENTS = {"C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def identity(smiles):
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, {"valid": False}
    raw = Chem.MolToInchiKey(mol).split("-")[0]
    official = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol)).split("-")[0]
    assert re.fullmatch("[A-Z]{14}", raw) and re.fullmatch("[A-Z]{14}", official)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False).GetFingerprint(mol)
    packed = np.packbits(np.asarray(fp, dtype=np.uint8), bitorder="little").tobytes()
    return smiles, {"valid": True, "raw": raw, "key": official, "formula": rdMolDescriptors.CalcMolFormula(mol), "mass": rdMolDescriptors.CalcExactMolWt(mol), "charge": Chem.GetFormalCharge(mol), "packed": packed.hex(), "fingerprint_sha256": hashlib.sha256(packed).hexdigest()}


def split(key):
    return "val" if int(hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()[:16], 16) / 2**64 < .1 else "train"


def order(tag, key):
    return hashlib.sha256(f"{SEED}|{tag}|{key}".encode()).hexdigest(), key


def formula_allowed(formula):
    if not isinstance(formula, str):
        return False
    pieces = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    return bool(pieces) and "".join(a+b for a, b in pieces) == formula and all(a in ELEMENTS for a, _ in pieces)


def np_forbidden():
    primary = load(NP_ROOT / "primary_queries.json")["rows"]
    assert len(primary) == 613 and len({r["official_key14"] for r in primary}) == 612
    bad = {r[k] for r in primary for k in ("raw_key14", "official_key14")}
    bad.update(key for row in load(NP_ROOT / "truth.json")["rows"] for key in row["official_aliases"])
    assert len(bad) == 645
    return bad


def bindings():
    assert rdBase.rdkitVersion == "2026.03.3"
    assert sha(IMPLEMENTATION) == IMPLEMENTATION_SHA
    con, prepared = load(OUT / "contract.json"), load(PREPARED)
    assert sha(OUT / "executed_prepare.py") == IMPLEMENTATION_SHA
    assert con["parent_preparation"]["source_sha256"] == sha(PARENT / "executed_prepare.py") == "25730aad1b71494f87458b73a91bed6e0db6abc6b29f2ae2561809c4606915b7"
    assert con["parent_preparation"]["contract_sha256"] == sha(PARENT / "contract.json") == "25829d05e68fb2cc15bc6cf86406950c12ba163b7f3861da8472a13bf7cc2b7c"
    assert con["parent_preparation"]["failure_sha256"] == sha(PARENT / "preparation_failure.json") == "8d0efb5f417b2e5623896d2f59e3d9f2e4b982a22e9c02c76163f203634b319b"
    assert sha(OUT / "contract.json") == prepared["contract_sha256"]
    recovery = load(OUT / "preparation_recovery.json")
    assert recovery["all_checks_passed"] is True
    assert sha(ROOT / "scripts/recover_mist2026_sparse_preparation.py") == sha(OUT / "executed_recovery.py") == recovery["source_sha256"] == "ba8095464501e17af45961cd94c6672c98b8c51bacb17a82de346d75a01001b7"
    assert recovery["frozen_prepare_source_sha256"] == IMPLEMENTATION_SHA
    assert recovery["new_prepared_sha256"] == sha(PREPARED)
    assert recovery["partial_prepared_sha256"] == recovery["preserved_partial_sha256"] == sha(OUT / "prepared_failed_serialization.json") == "6da16ec43a3b1b77bd875bf0c8fd7ddfcbfe8142c2900696a4d991dbe640694e"
    assert (OUT / "prepared_failed_serialization.json").stat().st_size == 35412
    assert recovery["serialization_failure_sha256"] == sha(OUT / "preparation_serialization_failure.json")
    failure = load(OUT / "preparation_serialization_failure.json")
    assert failure["source_sha256"] == IMPLEMENTATION_SHA and failure["partial_sha256"] == recovery["partial_prepared_sha256"]
    assert failure["recovery_source_sha256"] == recovery["source_sha256"]
    assert failure["optimizer_steps"] == recovery["optimizer_steps"] == 0
    assert failure["NP_scores_read"] is False and recovery["NP_scores_read"] is False
    assert recovery["all_model_tensors_unchanged"] is True and recovery["all_identity_representations_unchanged"] is True
    assert recovery["instrument_histogram_model_indices_unchanged"] is True and recovery["prevalidated_complete_JSON"] is True
    assert recovery["identity_cache_selection_used"] is False
    assert recovery["identity_cache_sha256"] == sha(OUT / "identities.json")
    assert recovery["contract_sha256"] == sha(OUT / "contract.json")
    assert set(recovery["verified_json"]) == {"contract.json", "representations.json", "subformulae.json", "identities.json", "exclusions.json", "proposals.json"}
    assert set(recovery["verified_npz"]) == {"features.npz", "candidate_fingerprints.npz"}
    for filename, expected in recovery["original_output_hashes"].items():
        assert sha(OUT / ("prepared_failed_serialization.json" if filename == "prepared.json" else filename)) == expected
    for relative, expected in con["hashes"].items():
        assert sha(ROOT / relative) == expected, relative
    for relative, expected in prepared["output_hashes"].items():
        assert sha(OUT / relative) == expected, relative
    assert sha(MSG) == MSG_SHA
    msg = load(MSG)
    assert msg["official_key_count"] == len(set(msg["all_official_keys"])) == 28909
    for path, expected in msg["bindings"].items():
        assert sha(path) == expected["sha256"], path
    assert con["initialization"]["loss"] == {"cosine_weight": 1., "tanimoto_weight": .1, "iterative_weight": .4}
    assert con["initialization"]["parameters"] == 72296996
    assert prepared["optimizer_steps"] == 0
    assert con["deployment_gate_prespecified"]["np_training_selection_forbidden"]
    assert len(con["deployment_gate_prespecified"]["msg_all_source_absent_keys"]) == 36
    assert len(con["deployment_gate_prespecified"]["msg_stable_source_absent_keys"]) == 33
    return con, prepared, msg


def physical(mzs, intensities, precursor):
    mz, it = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
    if mz.ndim != 1 or mz.shape != it.shape:
        return None
    values = {}
    for m, v in zip(mz, it):
        if np.isfinite(m) and np.isfinite(v) and 0 < m <= precursor+1 and v > 0:
            values[float(m)] = max(values.get(float(m), 0.), float(v))
    if not 8 <= len(values) <= 64:
        return None
    mz, it = np.asarray(sorted(values.items()), dtype=float).T
    return mz, np.sqrt(it / it.max())


def source_views(identities, proposals, excluded, canraw, bad, assign):
    columns = ["ingest_lib", "instrument_type", "adduct", "inchikey14", "normalized_smiles", "molecular_formula", "num_peaks", "precursor_mz"]
    frame = pd.read_parquet(TRAIN, columns=columns)
    frame["source_row"] = np.arange(len(frame), dtype=np.int64)
    allowed = {f for f in frame.molecular_formula.dropna().unique() if formula_allowed(f)}
    neutral = frame.precursor_mz-PROTON
    mask = (frame.adduct == "[M+H]+") & ~frame.ingest_lib.isin(["enveda-180", "enveda-np-examples", "masaryk"]) & frame.num_peaks.between(8,64) & np.isfinite(frame.precursor_mz) & neutral.between(150,1000) & frame.molecular_formula.isin(allowed)
    meta = frame[mask]
    expected_proposals = sorted(set(meta.inchikey14), key=lambda k: order("sparse-proposal", k))[:8192]
    assert proposals["raw_keys"] == expected_proposals
    variants = sorted(set(frame.loc[frame.inchikey14.isin(expected_proposals), "normalized_smiles"]))
    assert proposals["all_literal_variants"] == variants
    assert proposals["metadata_rows"] == len(meta) and proposals["metadata_raw_keys"] == meta.inchikey14.nunique()
    rows = {}
    for r in meta[meta.inchikey14.isin(expected_proposals)].to_dict("records"):
        v = identities[r["normalized_smiles"]]
        if not v["valid"] or v["raw"] != r["inchikey14"] or v["raw"] in bad|canraw or v["key"] in excluded:
            continue
        if v["charge"] != 0 or v["formula"] != r["molecular_formula"] or not 150 <= v["mass"] <= 1000:
            continue
        ppm = abs(r["precursor_mz"]-(v["mass"]+PROTON))/(v["mass"]+PROTON)*1e6
        if ppm > 20:
            continue
        r["official_key"] = v["key"]
        rows[r["source_row"]] = r
    del frame, meta
    bykey = defaultdict(list)
    offset = 0
    for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=16384, columns=["ms2_mzs", "ms2_normalized_intensities"]):
        for absolute in sorted(i for i in rows if offset <= i < offset+batch.num_rows):
            row = rows[absolute]
            raw_mz = batch.column(0)[absolute-offset].as_py()
            raw_it = batch.column(1)[absolute-offset].as_py()
            row["original_peak_arrays_sha256"] = hashlib.sha256(np.asarray(raw_mz,dtype=np.float64).tobytes()+np.asarray(raw_it,dtype=np.float64).tobytes()).hexdigest()
            peaks = physical(raw_mz, raw_it, row["precursor_mz"])
            if peaks is None:
                continue
            mz, it = peaks
            criterion = (-len(mz), absolute, row["normalized_smiles"])
            bykey[row["official_key"]].append((criterion, row, mz, it))
        offset += batch.num_rows
    best = {}
    attempted = 0
    for number, key in enumerate(sorted(bykey), 1):
        for criterion, row, mz, it in sorted(bykey[key], key=lambda v: v[0]):
            attempted += 1
            tree = assign({"cand_form": row["molecular_formula"], "cand_ion": "[M+H]+", "output_tbl": {"mz": mz.tolist(), "ms2_inten": it.tolist()}}, mass_diff_thresh=20.)
            if tree["output_tbl"] is not None and len(tree["output_tbl"]["mz"]) >= 2:
                best[key] = {"criterion": criterion, "row": row, "tree": tree, "physical_hash": digest([mz.tolist(), it.tolist()]), "physical_count": len(mz)}
                break
        if number % 500 == 0:
            print(f"[independent views] {number}/{len(bykey)} assignment_attempts={attempted}", flush=True)
    selected = sorted(best, key=lambda k: order("sparse-finetune", k))[:4096]
    seen, final = set(), []
    for key in selected:
        view = best[key]
        signature = (view["row"]["molecular_formula"], view["physical_hash"])
        if signature not in seen:
            seen.add(signature)
            final.append(key)
    return best, final, attempted


def data(workers):
    destination = OUT / "peer_review_data.json"
    if destination.exists():
        raise FileExistsError(destination)
    started = time.monotonic()
    con, prepared, msg = bindings()
    assert prepared["decision"] == "PREPARED_AWAIT_REVIEW"
    proposals, reps = load(OUT / "proposals.json"), load(OUT / "representations.json")
    rows, decoys = prepared["rows"], prepared["decoys"]
    cano = pd.read_csv(CANO, sep="\t", dtype=str, keep_default_na=False)
    required = set(proposals["all_literal_variants"]) | set(cano.smiles) | {v["smiles"] for v in reps.values()} | {d[field] for group in decoys.values() for d in group for field in ("proposed_literal", "actual_literal")}
    print(f"[independent sparse identities] {len(required)} literals", flush=True)
    identities = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for number, (literal, value) in enumerate(executor.map(identity, sorted(required), chunksize=8), 1):
            identities[literal] = value
            if number % 5000 == 0:
                print(f"[independent sparse identities] {number}/{len(required)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    canraw = {identities[s]["raw"] for s in cano.smiles}
    canofficial = {identities[s]["key"] for s in cano.smiles}
    bad = np_forbidden()
    ft = set(load(FT)["official_keys"])
    excluded = bad | canofficial | ft | set(msg["all_official_keys"])
    saved_exclusions = load(OUT / "exclusions.json")
    assert set(saved_exclusions["np645"]) == bad
    assert set(saved_exclusions["canopus_all_source_raw"]) == canraw
    assert set(saved_exclusions["canopus_all_source_official"]) == canofficial
    assert set(saved_exclusions["oldFT_all_splits_official"]) == ft
    assert set(saved_exclusions["msg_all_source_official"]) == set(msg["all_official_keys"])
    sys.path.insert(0, str(REPO / "src"))
    from mist.data.featurizers import assign_subformulae
    from mist.utils import chem_utils
    views, selected, assignment_attempts = source_views(identities, proposals, excluded, canraw, bad, assign_subformulae)
    print(f"[independent source views] reconstructed={len(views)} selected={len(selected)} attempts={assignment_attempts}", flush=True)
    assert [r["key"] for r in rows] == selected
    assert prepared["dq_eligible_official_before4096"] == len(views)
    trees = load(OUT / "subformulae.json")
    with np.load(OUT / "features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    with np.load(OUT / "candidate_fingerprints.npz", allow_pickle=False) as archive:
        fps = {name: archive[name] for name in archive.files}
    print(f"[independent npz arrays] features={sum(a.nbytes for a in features.values())}B candidate_fingerprints={sum(a.nbytes for a in fps.values())}B materialized once", flush=True)
    assert list(fps["keys"]) == list(reps)
    packed_by_key = {}
    for index, (key, rep) in enumerate(reps.items()):
        v = identities[rep["smiles"]]
        assert v["valid"] and v["key"] == key and v["formula"] == rep["formula"]
        assert key not in bad and v["raw"] not in bad
        expected = np.frombuffer(bytes.fromhex(v["packed"]), dtype=np.uint8)
        np.testing.assert_array_equal(fps["fingerprints"][index], expected)
        packed_by_key[key] = int.from_bytes(expected.tobytes(), "little")
        if (index + 1) % 5000 == 0:
            print(f"[independent fingerprints] {index+1}/{len(reps)}", flush=True)
    print(f"[independent fingerprints] {len(reps)}/{len(reps)} complete", flush=True)
    pool = pd.read_parquet(POOL, columns=["canonical_smiles", "inchikey14", "molecular_formula"])
    membership = {(r.canonical_smiles, r.molecular_formula) for r in pool.itertuples() if r.inchikey14 not in bad}
    ids = {"train": set(), "val": set()}
    pair_count, recovered_nulls = 0, []
    for number, row in enumerate(rows):
        if (number + 1) % 500 == 0:
            print(f"[independent positive rows] {number+1}/{len(rows)} pairs={pair_count}", flush=True)
        key, part = row["key"], row["split"]
        view, v = views[key], identities[row["smiles"]]
        assert row["row"] == number and part == split(key)
        assert key not in excluded and v["raw"] not in bad|canraw
        assert row["source_absolute_row"] == row["source_row"] == view["row"]["source_row"]
        for saved, original in (("smiles", "normalized_smiles"), ("formula", "molecular_formula"), ("ingest_lib", "ingest_lib"), ("precursor_mz", "precursor_mz"), ("inchikey14", "inchikey14"), ("adduct", "adduct")):
            assert row[saved] == view["row"][original], (key, saved)
        original_instrument = view["row"]["instrument_type"]
        if isinstance(original_instrument, (float, np.floating)) and np.isnan(original_instrument):
            assert row["instrument_type"] is None
            assert chem_utils.get_instr_idx(original_instrument) == chem_utils.get_instr_idx(None) == int(features["instruments"][number]) == 4
            recovered_nulls.append({"positive_row":number,"source_absolute_row":row["source_absolute_row"],"key":key,"field":"instrument_type","source_type":"float NaN","replacement":None,"unchanged_model_instrument_index":4})
        else:
            assert row["instrument_type"] == original_instrument
        assert row["physical_peak_count"] == view["physical_count"]
        assert row["original_peak_arrays_sha256"] == view["row"]["original_peak_arrays_sha256"]
        assert row["physical_peaks_sha256"] == view["physical_hash"]
        assert digest(trees[row["spec"]]) == digest(view["tree"]) == row["tree_sha256"]
        tree = view["tree"]
        table = tree["output_tbl"]
        top = np.argsort(np.asarray(table["ms2_inten"], dtype=float))[::-1][:10]
        forms = [table["formula"][i] for i in top] + [row["formula"]]
        ions = [table["ions"][i] for i in top] + ["[M+H]+"]
        intensity = np.asarray([table["ms2_inten"][i] for i in top] + [1.], dtype=np.float32).astype(np.float16)
        n = len(forms)
        expected_form = np.zeros((11,18), dtype=np.int16)
        expected_form[:n] = [chem_utils.formula_to_dense(f) for f in forms]
        expected_ion = np.zeros(11, dtype=np.uint8)
        expected_ion[:n] = [chem_utils.get_ion_idx(ion) for ion in ions]
        expected_it = np.zeros(11, dtype=np.float16); expected_it[:n] = intensity
        expected_type = np.zeros(11, dtype=np.uint8); expected_type[n-1] = 3
        for name, value in (("form_vec",expected_form),("ion_vec",expected_ion),("intens",expected_it),("peak_type",expected_type),("lengths",n),("instruments",chem_utils.get_instr_idx(row["instrument_type"]))):
            np.testing.assert_array_equal(features[name][number], value, err_msg=f"{key}/{name}")
        np.testing.assert_array_equal(features["fingerprints"][number], np.frombuffer(bytes.fromhex(v["packed"]), dtype=np.uint8))
        assert features["row_index"][number] == number
        group = decoys[key]
        assert len(group) <= 16 and len({d["key"] for d in group}) == len(group)
        assert group == sorted(group, key=lambda d: (-d["actual_morgan_tanimoto"],d["actual_literal"],d["key"]))
        ids[part].add(key)
        for decoy in group:
            other = decoy["key"]
            dv, actual = identities[decoy["proposed_literal"]], identities[decoy["actual_literal"]]
            assert other != key and other == dv["key"] == actual["key"] and split(other) == part
            assert other not in bad and dv["raw"] not in bad and actual["raw"] not in bad
            assert dv["formula"] == actual["formula"] == row["formula"] == reps[other]["formula"]
            assert decoy["actual_literal"] == reps[other]["smiles"]
            assert (decoy["proposed_literal"], row["formula"]) in membership
            for name, bits in (("proposed_morgan_tanimoto",int.from_bytes(bytes.fromhex(dv["packed"]),"little")),("actual_morgan_tanimoto",packed_by_key[other])):
                positive = packed_by_key[key]
                union = (positive | bits).bit_count()
                score = (positive & bits).bit_count()/union if union else 1.
                assert abs(decoy[name]-score) <= 1e-15
            ids[part].add(other)
            pair_count += 1
    recovery = load(OUT/"preparation_recovery.json")
    assert recovery["instrument_null_corrections"] == recovered_nulls
    assert recovery["instrument_null_correction_count"] == len(recovered_nulls)
    assert prepared["instrument_counts"] == dict(Counter("unknown" if row["instrument_type"] is None else row["instrument_type"] for row in rows))
    assert Counter(map(int,features["instruments"])) == Counter(chem_utils.get_instr_idx(views[row["key"]]["row"]["instrument_type"]) for row in rows)
    assert not ids["train"] & ids["val"]
    assert not (ids["train"] | ids["val"]) & bad
    for part in ("train", "val"):
        partrows = [r for r in rows if r["split"] == part]
        counts = [len(decoys[r["key"]]) for r in partrows]
        saved = prepared["summary"][part]
        assert saved["all_structures"] == len(partrows)
        assert saved["eligible_structures"] == sum(c > 0 for c in counts) >= (2000 if part=="train" else 200)
        assert saved["zero_decoy_structures"] == counts.count(0)
        assert saved["decoy_histogram"] == dict(Counter(map(str,counts)))
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "all_checks_passed": True, "method": "Independent canonicalization of every proposal/CANOPUS/actual/proposed-decoy literal; whole metadata raw-proposal reconstruction; independent full physical stream and max-peak view selection; source re-assignment, packed Morgan and all six feature tensors; NP645 and all positive model-source exclusions; official partition for every positive and negative", "canonicalized_literals":len(identities), "fixed_raw_proposals":len(proposals["raw_keys"]), "dq_official_before4096":len(views), "view_assignment_attempts":assignment_attempts, "selected_positive_views":len(rows), "actual_representatives":len(reps), "positive_negative_pairs":pair_count, "all_train_val_identity_intersection":0, "all_used_np645_intersection":0, "positive_msg_canopus_oldFT_np_intersection":0, "summary":prepared["summary"], "implementation_sha256":IMPLEMENTATION_SHA, "preparation_recovery_sha256":sha(OUT/"preparation_recovery.json"), "recovery_source_sha256":sha(OUT/"executed_recovery.py"), "preserved_partial_sha256":sha(OUT/"prepared_failed_serialization.json"), "serialization_failure_sha256":sha(OUT/"preparation_serialization_failure.json"), "instrument_null_corrections_proven":len(recovered_nulls), "inherited_MSG_training_NP_overlap":515, "output_hashes":prepared["output_hashes"], "no_NP_parameter_selection":True, "prepared_sha256":sha(PREPARED), "contract_sha256":sha(OUT/"contract.json"), "msg_cache_sha256":MSG_SHA, "evaluation_source_sha256":sha(__file__), "unchanged_np_adapter_sha256":sha(ADAPTER), "rdkit":rdBase.rdkitVersion, "seconds":time.monotonic()-started, "limits":"Does not independently repeat the entire catalog hard-negative search; proves all accepted negatives and actual similarities. Does not erase inherited MSG pretraining or establish Kaggle performance."}
    save(destination,result)
    print(json.dumps(result,indent=2),flush=True)


def smoke():
    destination = OUT / "peer_review_smoke.json"
    if destination.exists():
        raise FileExistsError(destination)
    con, prepared, _ = bindings()
    data_receipt = load(OUT/"peer_review_data.json")
    assert data_receipt["all_checks_passed"] and data_receipt["prepared_sha256"] == sha(PREPARED)
    receipt = load(OUT/"smoke.json")
    assert sha(OUT/"executed_smoke.py") == sha(ROOT/"scripts/smoke_mist2026_sparse_encoder.py") == receipt["smoke_source_sha256"] == "f807b88017eed87ba2b673135a1c4846e60671078d43d701987f0eda8d7151ef"
    addendum = load(OUT/"memory_smoke_addendum.json")
    assert receipt["memory_smoke_addendum_sha256"] == sha(OUT/"memory_smoke_addendum.json")
    assert addendum["smoke_source_sha256"] == receipt["smoke_source_sha256"]
    assert addendum["peer_review_data_sha256"] == sha(OUT/"peer_review_data.json")
    assert addendum["contract_sha256"] == sha(OUT/"contract.json") and addendum["prepared_sha256"] == sha(PREPARED)
    assert receipt["optimizer_steps"] == 0 and receipt["model_was_updated"] is False
    assert receipt["parameters"] == 72296996 and receipt["active_gradient_parameter_count"] == 72296960
    assert receipt["structurally_inactive_parameters"] == {"encoder.instrument_embedder":36}
    assert receipt["inactive_parameter_names"] == ["encoder.instrument_embedder"] and receipt["inactive_parameter_count"] == 36
    assert receipt["all_parameters_require_grad"] is True and receipt["finite_gradients"] is True
    assert receipt["all_six_inputs_exact"] is True and receipt["frozen_forward_exact"] is True
    assert receipt["batch_size"] == 8 and receipt["precision"] == "fp32" and receipt["seed"] == SEED
    assert receipt["gpu_model_copies"] == 1 and receipt["gpu_extra_ema_copy"] is False
    assert np.isfinite(receipt["loss"]) and all(np.isfinite(v) for v in receipt["loss_parts"].values())
    assert receipt["contract_sha256"] == sha(OUT/"contract.json") and receipt["prepared_sha256"] == sha(PREPARED)
    assert receipt["checkpoint_sha256"] == "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447"
    assert receipt["adam_two_state_additional_bytes_estimate"] == 2*72296996*4
    assert receipt["adam_step_temporaries_estimate_bytes"] == 3*receipt["largest_parameter_bytes"]
    assert receipt["estimated_peak_with_adam_states_bytes"] == receipt["max_allocated_bytes"]+receipt["adam_two_state_additional_bytes_estimate"]+receipt["adam_step_temporaries_estimate_bytes"]
    assert receipt["estimated_peak_with_adam_states_bytes"] < min(receipt["gpu_total_bytes"],4*1024**3)
    assert receipt["max_reserved_bytes"] <= receipt["gpu_total_bytes"]
    result = {"created_utc":datetime.now(timezone.utc).isoformat(),"all_checks_passed":True,"scope":"Read-only reviewed frozen source/hash/data/smoke review; owner measured backward with no optimizer update. Exact36 inactive instrument exception, all72296960 active gradients finite, all6inputs/frozen forward exact, conservative peak+Adamstates+temporaries under device/4GiB.","implementation_sha256":IMPLEMENTATION_SHA,"contract_sha256":sha(OUT/"contract.json"),"prepared_sha256":sha(PREPARED),"feature_sha256":sha(OUT/"features.npz"),"output_hashes":prepared["output_hashes"],"memory_smoke_addendum_sha256":sha(OUT/"memory_smoke_addendum.json"),"data_sha256":sha(OUT/"peer_review_data.json"),"smoke_sha256":sha(OUT/"smoke.json"),"smoke_source_sha256":receipt["smoke_source_sha256"],"source_sha256":sha(__file__),"estimated_peak_with_adam_states_bytes":receipt["estimated_peak_with_adam_states_bytes"],"gpu_total_bytes":receipt["gpu_total_bytes"],"no_NP_parameter_selection":True,"inherited_MSG_training_NP_overlap":515,"limits":"Memory estimate includes Adam states and three largest-parameter temporaries; actual multi-step allocator behavior has not been measured. Optimizer training still requires separate source/contract review and lead authorization."}
    save(destination,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("data","smoke"),required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    data(args.workers) if args.stage=="data" else smoke()
