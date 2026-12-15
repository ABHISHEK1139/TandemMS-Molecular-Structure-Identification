"""Bounded measured sparse-MIST adaptation: exclusive preparation and no-step smoke.

This first revision deliberately exposes no optimizer-training or NP-export command.
Run --stage prepare using the CUDA environment (RDKit 2026.03.3 required), review
contract/prepared/peer evidence, then --stage smoke for a full-gradient memory test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "artifacts/mist2026_sparse_finetune_20261212"
OUT = PARENT / "corrected_preparation"
REPO = ROOT / "artifacts/external_models/mist2026/MIST-main"
CHECKPOINT = ROOT / "artifacts/external_models/mist2026/mist_msg_noaug.ckpt"
CHECKPOINT_SHA = "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447"
CONFIG = REPO / "configs/noaug/msg.yaml"
TRAIN = ROOT / "dataset/train.parquet"
POOL = ROOT / "artifacts/v3_clean/candidate_union.parquet"
NP_ROOT = ROOT / "artifacts/mist_np_gate_20261212"
CANOPUS = ROOT / "assets/mist2026/canopus_metadata/labels.tsv"
FT_LABELS = ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv"
FT_AUDIT = NP_ROOT / "finetune_identity_audit.json"
MSG_IDENTITIES = ROOT / "assets/mist2026/msg_metadata/official_identities_rdkit2026033.json"
MSG_AUDIT = ROOT / "artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json"
SEED = 20261212
ELEMENTS = {"C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si"}
MAX_PROPOSALS, MAX_STRUCTURES, MAX_DECOYS, MAX_FRAGMENTS = 8192, 4096, 16, 10
PROTON = 1.00727646677
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
TE = rdMolStandardize.TautomerEnumerator()
RDLogger.DisableLog("rdApp.warning")
SOURCE_FILES = [REPO / f for f in ("src/mist/models/scaled_mist.py", "src/mist/models/modules.py", "src/mist/data/featurizers.py", "src/mist/data/compact.py", "src/mist/metrics.py", "src/mist/utils/chem_utils.py", "configs/noaug/msg.yaml")]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def hash_order(tag, key):
    return hashlib.sha256(f"{SEED}|{tag}|{key}".encode()).hexdigest()


def split(key):
    return "val" if int(hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()[:16], 16) / 2**64 < .1 else "train"


def allowed_formula(formula):
    if not isinstance(formula, str):
        return False
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    return bool(tokens) and "".join(a+b for a, b in tokens) == formula and {a for a, _ in tokens} <= ELEMENTS


def fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid selected fingerprint SMILES: {smiles}")
    return FPGEN.GetFingerprint(mol)


def canonical(smiles):
    RDLogger.DisableLog("rdApp.warning")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, {"valid": False, "reason": "RDKit unparseable literal"}
    raw = Chem.MolToInchiKey(mol).split("-")[0]
    key = Chem.MolToInchiKey(TE.Canonicalize(mol)).split("-")[0]
    if not re.fullmatch("[A-Z]{14}", raw) or not re.fullmatch("[A-Z]{14}", key):
        raise ValueError(f"Invalid RDKit key: {smiles}")
    bits = np.packbits(np.asarray(FPGEN.GetFingerprint(mol), dtype=np.uint8), bitorder="little")
    return smiles, {"valid": True, "raw": raw, "key": key, "formula": rdMolDescriptors.CalcMolFormula(mol),
                    "charge": Chem.GetFormalCharge(mol), "mass": rdMolDescriptors.CalcExactMolWt(mol),
                    "fingerprint_sha256": hashlib.sha256(bits.tobytes()).hexdigest()}


def imports():
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from mist.data.featurizers import assign_subformulae, PeakFormula
    from mist.data.data import Spectra
    from mist.data.compact import collate_compact
    from mist.utils import chem_utils
    return assign_subformulae, PeakFormula, Spectra, collate_compact, chem_utils


def forbidden():
    rows = load(NP_ROOT / "primary_queries.json")["rows"]
    bad = {k for row in rows for k in (row["raw_key14"], row["official_key14"])}
    for row in load(NP_ROOT / "truth.json")["rows"]:
        bad.update(row["official_aliases"])
    if len(rows) != 613 or len({r["official_key14"] for r in rows}) != 612 or len(bad) != 645:
        raise RuntimeError("NP exclusion changed")
    return bad


def source_bindings():
    result = {}
    for path in [PARENT / "contract.json", PARENT / "executed_prepare.py", PARENT / "preparation_failure.json", TRAIN, POOL, CHECKPOINT, CANOPUS, FT_LABELS, FT_AUDIT, MSG_IDENTITIES, MSG_AUDIT, NP_ROOT / "primary_queries.json", NP_ROOT / "truth.json", *SOURCE_FILES, Path(__file__)]:
        result[str(path.relative_to(ROOT))] = sha(path)
    if result[str(CHECKPOINT.relative_to(ROOT))] != CHECKPOINT_SHA:
        raise RuntimeError("Strict MSG release hash mismatch")
    ft = load(FT_AUDIT)
    if ft["rdkit_version"] != "2026.03.3" or ft["labels_file"]["sha256"] != sha(FT_LABELS) or len(ft["official_keys"]) != 16249:
        raise RuntimeError("Legacy fine-tuning exclusion audit binding failed")
    msg = load(MSG_IDENTITIES)
    if sha(MSG_IDENTITIES) != "1ea7c5263734ab92738e74ca1ea517141413a4b10eefa35df0b214cabbff1f0b" or not msg["all_checks_passed"] or msg["rdkit"] != "2026.03.3" or msg["official_key_count"] != 28909 or len(msg["all_official_keys"]) != 28909:
        raise RuntimeError("Full released MSG official census changed")
    for path, receipt in msg["bindings"].items():
        if sha(path) != receipt["sha256"]:
            raise RuntimeError(f"MSG census source binding changed: {path}")
    return result


def contract(bindings):
    import yaml
    source_config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    weights = source_config["loss"]
    if weights != {"cosine_weight": 1., "tanimoto_weight": .1, "iterative_weight": .4}:
        raise RuntimeError("Official loss configuration changed")
    return {"schema": 1, "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "parent_preparation": {"contract_sha256": sha(PARENT / "contract.json"), "source_sha256": sha(PARENT / "executed_prepare.py"), "failure_sha256": sha(PARENT / "preparation_failure.json"), "correction": "BUGFIX: float32 PeakFormula intensities before float16 compact storage; all eligibility/proposals/views/splits/miner unchanged"},
            "seed": SEED, "rdkit": rdBase.rdkitVersion, "status": "PREPARATION_ONLY_NO_OPTIMIZER_AUTHORIZATION",
            "selection": {"metadata": "non-enveda-180, excludes explicit NP sources enveda-np-examples/masaryk, exact [M+H]+, finite precursor, num_peaks8..64, neutral150..1000, strict18 elements",
                "proposals": "first8192 raw dataset key14 by SHA256('20261212|sparse-proposal|'+rawkey); canonicalize ALL literal variants of these keys across the supplied table",
                "exclusions": "POSITIVES: NP645 dataset+computed raw and official; ENTIRE measured CANOPUS source computed raw and official; all16249 old fine-tuning official identities; all28909 released measured MSG official identities. DECOYS: NP645 dataset+computed raw and official plus same train/val identity partition; other model-source exposure allowed for negatives. No base-encoder untraining claim",
                "representative": "one DQ eligible measured spectrum per official key maximizing valid physical peak count across ALL eligible literal variants, then stable original absolute row index; selected view literal supplies fingerprint and formula",
                "quality": "literal raw matches source key; neutral formalcharge0; literal formula EXACT declared string; literal neutral exactmass150..1000; protonated literal exactmass within20ppm; physical positive finite m/z/intensity <=precursor+1; exact m/z max intensity dedup;8..64unique physical peaks; >=2official20ppm assigned fragments",
                "structures": "up4096 official keys from fixed DQ proposal pool sorted SHA256('20261212|sparse-finetune|'+officialkey); then drop exact formula+normalized physical-spectrum duplicates in that order with no refill; no adaptive proposal expansion; cache never selects",
                "known_biases": "bounded8192 raw proposals can give official identities with multiple raw aliases greater proposal probability; DQ+canonical exclusions+fixed4096official truncation; public-library redundancy and most-peaks/source-order view selection; not a uniform whole-table official sample",
                "np_used_for": "identity exclusion only; no NP scores or NP outcome-dependent choices"},
            "split": "SHA256('20261212|'+officialkey) first64bits/2^64<.1 val else train; applies positives AND every decoy",
            "decoys": {"maximum": MAX_DECOYS, "rule": "same literal formula pool candidates; radius2Morgan4096 no chirality nearest actual positive literal; stable SMILES tie order; official dedup; fixed representation per identity; nearest PROPOSED literal Morgan order; actual frozen representatives checked and resorted, no global nearest-actual guarantee; actual-representative formula+fingerprint verified; NP645 purge only for decoys, pretrained-source negatives permitted; same identity hash partition",
                        "eligibility": "at least1 surviving same-formula decoy", "minimum_train_eligible": 2000, "minimum_val_eligible": 200, "no_decoy_validation": "fixed validation denominator includes zero-decoy keys with RR=0; report eligible diagnostic separately"},
            "features": {"formula_assignment": "official assign_subformulae20ppm; relative sqrt intensities; max10assigned fragments+CLS; no extra augmentation", "intensity_storage": "float16 roundtrip then official collation float32", "all_six": ["form_vec", "ion_vec", "intens", "types", "num_peaks", "instruments"], "parity": "all selected positives use official PeakFormula; independent adapter compared with official collation all six tensors"},
            "initialization": {"checkpoint_sha256": CHECKPOINT_SHA, "state": "ema_model strict=True", "parameters": 72296996, "source_step": 12000, "model_config": source_config["model"], "loss_config_origin": "official YAML (checkpoint release config omits loss section)", "loss": weights},
            "proposed_training_NOT_IMPLEMENTED_OR_AUTHORIZED": {"all_parameters": True, "precision": "fp32", "batch_size": 8, "gradient_accumulation": 8, "optimizer": "AdamW(foreach=False,fused=False)", "learning_rate": 1e-5, "weight_decay": .01, "gradient_clip_norm": 5., "epochs_maximum": 8, "patience": 3, "extra_augmentation": None,
                    "selection": "epoch0 included; select structure-average validation MRR@25, worst ties, same frozen decoys and denominator; must STRICTLY beat epoch0 before any NP export", "validation_scope": "training-local formula-conditioned <=17candidate discrimination diagnostic; not pool-wide retrieval or Kaggle equivalent"},
            "smoke": "strict EMA fresh load, frozen-forward all6 parity, one full FP32 batch8 fingerprint_loss backward, finite gradients and GPU peak memory; NO optimizer step; reset strictEMA again before future authorized training",
            "deployment_gate_prespecified": {"np_training_selection_forbidden": True, "populations": "Original five CANOPUS sensitivity gates unchanged, plus MSG all-measured-source-absent36 and identity-stable33; DC must improve and D1 must not regress on each, neutral if no eligible query. No tuning using any NP metric.", "source_audit_sha256": bindings.get(str(MSG_AUDIT.relative_to(ROOT))), "msg_all_source_absent_keys": load(MSG_AUDIT)["all_processed_measured_source"]["np_official_absent_keys"] if MSG_AUDIT.exists() else [], "msg_stable_source_absent_keys": load(MSG_AUDIT)["identity_stable_and_absent_all_source_keys"] if MSG_AUDIT.exists() else []},
            "limitations": ["MSG strict EMA has known measured training exposure to515 of612 NP identities;32 more occur in source val and29 in test;576 any source,36 absent/33 stable. New NP-free updates cannot erase base encoder learning", "Source library labels do not establish natural-product chemistry", "Fixed same-formula decoy validation is a local discrimination diagnostic"], "hashes": bindings}


def clean_peaks(mzs, intensities, precursor):
    mz, it = np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64)
    if mz.ndim != 1 or it.shape != mz.shape:
        return None
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= precursor + 1.)
    mz, it = mz[keep], it[keep]
    groups = {}
    for m, v in zip(mz, it):
        groups[float(m)] = max(float(v), groups.get(float(m), 0.))
    pairs = sorted(groups.items())
    if not 8 <= len(pairs) <= 64:
        return None
    mz, it = np.asarray(pairs, dtype=np.float64).T
    return mz, np.sqrt(it / it.max())


def make_feature(row, tree):
    _, _, _, _, chem = imports()
    table = tree["output_tbl"]
    order = np.argsort(np.asarray(table["ms2_inten"], dtype=float))[::-1][:MAX_FRAGMENTS]
    forms = [table["formula"][i] for i in order] + [row["formula"]]
    ions = [table["ions"][i] for i in order] + ["[M+H]+"]
    intens = [table["ms2_inten"][i] for i in order] + [1.]
    length, width = len(forms), MAX_FRAGMENTS+1
    result = {"form_vec": np.zeros((width, 18), np.int16), "ion_vec": np.zeros(width, np.uint8), "intens": np.zeros(width, np.float16), "peak_type": np.zeros(width, np.uint8), "lengths": np.int16(length), "instruments": np.int16(chem.get_instr_idx(row["instrument_type"]))}
    result["form_vec"][:length] = [chem.formula_to_dense(f) for f in forms]
    result["ion_vec"][:length] = [chem.get_ion_idx(i) for i in ions]
    result["intens"][:length] = np.asarray(intens, dtype=np.float32)
    result["peak_type"][length-1] = 3
    result["fingerprints"] = np.packbits(np.asarray(fingerprint(row["smiles"]), dtype=np.uint8), bitorder="little")
    result["row_index"] = np.int64(row["row"])
    if np.any(result["form_vec"] < 0) or np.any(result["form_vec"] >= 255):
        raise ValueError("Feature formula exceeds official adapter range")
    return result


def reference_parity(row, tree, feature):
    _, PeakFormula, Spectra, collate, _ = imports()
    class Store:
        def read(self, key):
            return json.dumps(tree)
    official = object.__new__(PeakFormula)
    official.max_peaks = MAX_FRAGMENTS
    official.subformula_ppm = 20.
    official.merge_collision_energies = False
    official.spectrum_store = Store()
    value = official.featurize(Spectra(spectra_name=row["spec"], spectra_formula=row["formula"], instrument=row["instrument_type"], ionization="[M+H]+"))
    n = len(value["ion_vec"])
    ref = {k: np.zeros_like(feature[k]) for k in ("form_vec", "ion_vec", "intens", "peak_type")}
    ref["form_vec"][:n] = value["form_vec"]
    ref["ion_vec"][:n] = value["ion_vec"]
    ref["intens"][:n] = value["frag_intens"]
    ref["peak_type"][:n] = value["peak_type"]
    ref.update(lengths=np.int16(n), instruments=np.int16(value["instrument"]), fingerprints=feature["fingerprints"], row_index=feature["row_index"])
    actual, expected = collate([feature]), collate([ref])
    for name in ("form_vec", "ion_vec", "intens", "types", "num_peaks", "instruments"):
        np.testing.assert_array_equal(actual[name].numpy(), expected[name].numpy(), err_msg=f"official input parity {row['spec']}/{name}")
    np.testing.assert_array_equal(actual["targets"].numpy()[0], np.asarray(fingerprint(row["smiles"]), dtype=np.float32))
    return ref


def prepare(workers):
    if OUT.exists():
        raise FileExistsError(f"Exclusive output directory already exists: {OUT}")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Official RDKit2026.03.3 required")
    started = time.monotonic()
    bindings = source_bindings()
    con = contract(bindings)
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "contract.json", con)
    with (OUT / "executed_prepare.py").open("xb") as snapshot:
        snapshot.write(Path(__file__).read_bytes())
    print("[prepare] immutable contract frozen", flush=True)
    bad = forbidden()
    ft = set(load(FT_AUDIT)["official_keys"])
    labels = pd.read_csv(CANOPUS, sep="\t", dtype=str, keep_default_na=False)
    # Every identity used here is recomputed; cache membership cannot alter selection.
    cache = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for smi, val in executor.map(canonical, sorted(set(labels.smiles)), chunksize=8):
            cache[smi] = val
        if any(not cache[s]["valid"] for s in set(labels.smiles)):
            raise RuntimeError("Entire CANOPUS source contains unparseable exclusion literal")
        canraw = {cache[s]["raw"] for s in labels.smiles}
        canofficial = {cache[s]["key"] for s in labels.smiles}
        msgofficial = set(load(MSG_IDENTITIES)["all_official_keys"])
        excluded = bad | ft | canofficial | msgofficial
        save(OUT / "exclusions.json", {"np645": sorted(bad), "canopus_all_source_raw": sorted(canraw), "canopus_all_source_official": sorted(canofficial), "msg_all_source_official": sorted(msgofficial), "oldFT_all_splits_official": sorted(ft), "scope": "NP applies positives and decoys; CANOPUS/MSG/oldFT applies positives only"})
        columns = ["ingest_lib", "instrument_type", "adduct", "inchikey14", "normalized_smiles", "molecular_formula", "num_peaks", "precursor_mz"]
        df = pd.read_parquet(TRAIN, columns=columns)
        df["source_row"] = np.arange(len(df), dtype=np.int64)
        fm = {f for f in df.molecular_formula.dropna().unique() if allowed_formula(f)}
        neutral = df.precursor_mz - PROTON
        metadata = df[(df.adduct == "[M+H]+") & ~df.ingest_lib.isin(["enveda-180", "enveda-np-examples", "masaryk"]) & df.num_peaks.between(8,64) & np.isfinite(df.precursor_mz) & neutral.between(150,1000) & df.molecular_formula.isin(fm)].copy()
        proposals = sorted(set(metadata.inchikey14), key=lambda k: (hash_order("sparse-proposal", k), k))[:MAX_PROPOSALS]
        variants = sorted(set(df.loc[df.inchikey14.isin(proposals), "normalized_smiles"]))
        need = [s for s in variants if s not in cache]
        print(f"[prepare] fixed raw proposals={len(proposals)} all-table variants={len(variants)} fresh canonical={len(need)}", flush=True)
        for index, (smi, val) in enumerate(executor.map(canonical, need, chunksize=4)):
            cache[smi] = val
            if index % 1000 == 0:
                print(f"[prepare] proposal identities {index+1}/{len(need)} elapsed={time.monotonic()-started:.1f}s", flush=True)
        save(OUT / "proposals.json", {"raw_keys": proposals, "all_literal_variants": variants, "metadata_rows": len(metadata), "metadata_raw_keys": int(metadata.inchikey14.nunique())})
        proposed = metadata[metadata.inchikey14.isin(proposals)].copy()
        reject = Counter()
        eligible = []
        for r in proposed.to_dict("records"):
            identity = cache[r["normalized_smiles"]]
            if not identity["valid"]:
                reject["invalid_literal"] += 1; continue
            if identity["raw"] != r["inchikey14"]:
                reject["literal_source_raw_mismatch"] += 1; continue
            if r["inchikey14"] in bad | canraw or identity["raw"] in bad | canraw or identity["key"] in excluded:
                reject["excluded_identity"] += 1; continue
            if identity["charge"] != 0 or identity["formula"] != r["molecular_formula"] or not 150 <= identity["mass"] <= 1000:
                reject["literal_formula_or_charge"] += 1; continue
            error = abs(r["precursor_mz"] - (identity["mass"] + PROTON)) / (identity["mass"]+PROTON) * 1e6
            if error > 20.:
                reject["precursor_literal_mass_20ppm"] += 1; continue
            r.update(key=identity["key"], smiles=r["normalized_smiles"], formula=r["molecular_formula"], split=split(identity["key"]), precursor_error_abs_ppm=float(error))
            eligible.append(r)
        if not eligible:
            save(OUT / "rejected.json", {"reason": "no structural DQ eligible rows", "counts": dict(reject)})
            return
        byrow = {r["source_row"]: r for r in eligible}
        assign, _, _, _, _ = imports()
        views = {}
        physical_views = defaultdict(list)
        needed = set(byrow)
        offset = 0
        physical = Counter()
        for batch in pq.ParquetFile(TRAIN).iter_batches(batch_size=16384, columns=["ms2_mzs", "ms2_normalized_intensities"]):
            stop = offset + batch.num_rows
            selected = sorted(i for i in needed if offset <= i < stop)
            if selected:
                for original in selected:
                    r = byrow[original]
                    original_mz = batch.column(0)[original-offset].as_py()
                    original_it = batch.column(1)[original-offset].as_py()
                    raw_peak_sha = hashlib.sha256(np.asarray(original_mz,dtype=np.float64).tobytes()+np.asarray(original_it,dtype=np.float64).tobytes()).hexdigest()
                    peaks = clean_peaks(original_mz, original_it, r["precursor_mz"])
                    if peaks is None:
                        reject["physical_peaks"] += 1; continue
                    mz, it = peaks
                    r = dict(r)
                    r.update(original_peak_arrays_sha256=raw_peak_sha, physical_peak_count=len(mz), physical_peaks_sha256=digest_json([mz.tolist(), it.tolist()]))
                    physical[r["ingest_lib"]] += 1
                    criterion = (-r["physical_peak_count"], original, r["smiles"])
                    physical_views[r["key"]].append((criterion, r, mz, it))
            offset = stop
        assignment_attempts = 0
        for index, key in enumerate(sorted(physical_views)):
            for criterion, r, mz, it in sorted(physical_views[key], key=lambda v: v[0]):
                assignment_attempts += 1
                tree = assign({"cand_form": r["formula"], "cand_ion": "[M+H]+", "output_tbl": {"mz": mz.tolist(), "ms2_inten": it.tolist()}}, mass_diff_thresh=20.)
                if tree["output_tbl"] is None or len(tree["output_tbl"]["mz"]) < 2:
                    reject["fewer_than2_assigned_attempts"] += 1; continue
                r.update(assigned_fragment_count=len(tree["output_tbl"]["mz"]), tree_sha256=digest_json(tree))
                views[key] = (criterion, r, tree)
                break
            if index % 500 == 0:
                print(f"[prepare] ordered-view formula DQ {index+1}/{len(physical_views)} attempts={assignment_attempts} elapsed={time.monotonic()-started:.1f}s", flush=True)
        # Lazy assignment above is exactly min eligible criterion after assigning every view.
        # Assignment has no effect on selection order or the fixed raw proposal population.
        physical_views.clear()
        keys = sorted(views, key=lambda k: (hash_order("sparse-finetune", k), k))[:MAX_STRUCTURES]
        if len(keys) < 2000:
            save(OUT / "rejected.json", {"reason": "fixed proposal pool gives fewer than2000 DQ official structures", "official_structures": len(keys), "rejections": dict(reject)})
            return
        rows, trees, reps, features = [], {}, {}, []
        seen_spectra = set()
        for key in keys:
            _, r, tree = views[key]
            signature = (r["formula"], r["physical_peaks_sha256"])
            if signature in seen_spectra:
                reject["exact_positive_spectrum_duplicate"] += 1; continue
            seen_spectra.add(signature)
            row = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items() if k not in ("normalized_smiles", "molecular_formula")}
            row.update(row=len(rows), spec=f"sparse_{key}", source_part="dataset/train.parquet", source_absolute_row=int(r["source_row"]))
            reps[key] = {"smiles": row["smiles"], "formula": row["formula"]}
            feature = make_feature(row, tree)
            reference_parity(row, tree, feature)
            features.append(feature); rows.append(row); trees[row["spec"]] = tree
        print(f"[prepare] selected DQ structures={len(rows)} sources={dict(Counter(r['ingest_lib'] for r in rows))}", flush=True)
        pool = pd.read_parquet(POOL, columns=["canonical_smiles", "inchikey14", "molecular_formula"])
        pool = pool[pool.molecular_formula.isin({r["formula"] for r in rows}) & ~pool.inchikey14.isin(bad)]
        pool = pool.sort_values(["molecular_formula", "canonical_smiles", "inchikey14"]).drop_duplicates("canonical_smiles")
        groups = {}
        for formula, group in pool.groupby("molecular_formula", sort=True):
            smis = group.canonical_smiles.tolist()
            fps = []
            keep = []
            for s in smis:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    keep.append(s); fps.append(FPGEN.GetFingerprint(m))
            groups[formula] = (keep, fps)
        selected_decoys = {}
        for index, row in enumerate(rows):
            key, formula = row["key"], row["formula"]
            smis, fps = groups.get(formula, ([], []))
            similarity = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint(row["smiles"]), fps))
            order = np.argsort(-similarity, kind="stable")
            accepted, considered = [], 0
            while len(accepted) < MAX_DECOYS and considered < len(order):
                take = order[considered:considered+32]
                fresh = sorted({smis[j] for j in take} - set(cache))
                for s, identity in executor.map(canonical, fresh, chunksize=4):
                    cache[s] = identity
                for j in take:
                    smi = smis[j]; identity = cache[smi]
                    if not identity["valid"] or identity["formula"] != formula or identity["charge"] != 0:
                        continue
                    other = identity["key"]
                    if identity["raw"] in bad or other in bad or other == key or split(other) != row["split"] or other in {d["key"] for d in accepted}:
                        continue
                    if other not in reps:
                        reps[other] = {"smiles": smi, "formula": formula}
                    actual = reps[other]
                    if actual["formula"] != formula or cache[actual["smiles"]]["key"] != other:
                        continue
                    actual_sim = float(DataStructs.TanimotoSimilarity(fingerprint(row["smiles"]), fingerprint(actual["smiles"])))
                    accepted.append({"key": other, "proposed_literal": smi, "actual_literal": actual["smiles"], "proposed_morgan_tanimoto": float(similarity[j]), "actual_morgan_tanimoto": actual_sim})
                    if len(accepted) == MAX_DECOYS:
                        break
                considered += len(take)
            # Freeze actual-representative similarities and deterministic tie order.
            accepted.sort(key=lambda d: (-d["actual_morgan_tanimoto"], d["actual_literal"], d["key"]))
            selected_decoys[key] = accepted
            if index % 200 == 0:
                print(f"[prepare] hard decoys {index+1}/{len(rows)} identities={len(cache)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    summary = {}
    ids = {}
    for part in ("train", "val"):
        rr = [r for r in rows if r["split"] == part]
        ids[part] = {v for r in rr for v in [r["key"], *[d["key"] for d in selected_decoys[r["key"]]]]}
        counts = [len(selected_decoys[r["key"]]) for r in rr]
        summary[part] = {"all_structures": len(rr), "eligible_structures": sum(c > 0 for c in counts), "zero_decoy_structures": counts.count(0), "decoy_histogram": dict(Counter(map(str, counts))), "sources": dict(Counter(r["ingest_lib"] for r in rr))}
    positive_ids = {r["key"] for r in rows}
    if ids["train"] & ids["val"] or (ids["train"] | ids["val"]) & bad or positive_ids & excluded:
        raise RuntimeError("Train/validation identity or scoped exclusion proof failed")
    used = ids["train"] | ids["val"]
    reps = {k: reps[k] for k in sorted(used)}
    bits = np.stack([np.packbits(np.asarray(fingerprint(reps[k]["smiles"]), dtype=np.uint8), bitorder="little") for k in reps])
    for i, (key, rep) in enumerate(reps.items()):
        identity = cache[rep["smiles"]]
        if identity["key"] != key or identity["raw"] in bad or identity["key"] in bad or identity["formula"] != rep["formula"] or identity["fingerprint_sha256"] != hashlib.sha256(bits[i].tobytes()).hexdigest():
            raise RuntimeError("Actual representation formula/fingerprint/exclusion proof failed")
    save(OUT / "representations.json", reps)
    save(OUT / "subformulae.json", trees)
    save(OUT / "identities.json", cache)
    np.savez_compressed(OUT / "features.npz", **{name: np.stack([f[name] for f in features]) for name in features[0]})
    np.savez_compressed(OUT / "candidate_fingerprints.npz", keys=np.asarray(list(reps)), fingerprints=bits)
    prepared = {"contract_sha256": sha(OUT / "contract.json"), "rows": rows, "decoys": selected_decoys, "summary": summary,
        "proposal_count": len(proposals), "proposal_literal_count": len(variants), "dq_eligible_official_before4096": len(views), "assignment_attempts": assignment_attempts, "physical_DQ_rows_by_source": dict(physical), "rejections": dict(reject),
        "exclusions_counts": {"np_aliases": len(bad), "canopus_all_source_official": len(canofficial), "canopus_all_source_raw": len(canraw), "msg_all_source_official": len(msgofficial), "oldFT_all_splits_official": len(ft)},
        "source_counts": dict(Counter(r["ingest_lib"] for r in rows)), "instrument_counts": dict(Counter(r["instrument_type"] for r in rows)), "feature_parity_checked_rows": len(rows), "feature_parity_failures": 0,
        "all_identity_train_val_intersection": 0, "all_used_identity_np_intersection": 0, "positive_identity_np_canopus_msg_oldFT_intersection": 0,
        "permitted_decoy_source_overlap": {"canopus": len((used - positive_ids) & canofficial), "msg": len((used - positive_ids) & msgofficial), "oldFT": len((used - positive_ids) & ft)},
        "output_hashes": {f: sha(OUT / f) for f in ("representations.json", "subformulae.json", "identities.json", "features.npz", "candidate_fingerprints.npz", "exclusions.json", "proposals.json", "executed_prepare.py")},
        "seconds": time.monotonic()-started, "model_tested": False, "optimizer_steps": 0,
        "decision": "PREPARED_AWAIT_REVIEW" if summary["train"]["eligible_structures"] >= 2000 and summary["val"]["eligible_structures"] >= 200 else "REJECT_INSUFFICIENT_FIXED_DECOYS"}
    save(OUT / "prepared.json", prepared)
    print(json.dumps({k: v for k, v in prepared.items() if k not in ("rows", "decoys")}, indent=2), flush=True)


def setup_model():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    imports()
    from mist.models.scaled_mist import ScaledMIST
    if not torch.cuda.is_available() or sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError("Strict checkpoint or CUDA unavailable")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = ScaledMIST(**ck["config"]["model"])
    model.load_state_dict(ck["ema_model"], strict=True)
    if sum(p.numel() for p in model.parameters()) != 72296996:
        raise RuntimeError("Unexpected MSG parameter count")
    return torch, model.float().cuda(), ck["config"]


def smoke():
    if (OUT / "smoke.json").exists():
        raise FileExistsError("Immutable smoke evidence already exists")
    prepared, con = load(OUT / "prepared.json"), load(OUT / "contract.json")
    if prepared["decision"] != "PREPARED_AWAIT_REVIEW" or prepared["contract_sha256"] != sha(OUT / "contract.json"):
        raise RuntimeError("Preparation is not eligible or contract binding failed")
    if sha(Path(__file__)) != con["hashes"][str(Path(__file__).relative_to(ROOT))]:
        raise RuntimeError("Script changed after contract freeze; preserve evidence and review explicitly")
    for path, value in con["hashes"].items():
        if sha(ROOT / path) != value:
            raise RuntimeError(f"Source binding changed: {path}")
    for path, value in prepared["output_hashes"].items():
        if sha(OUT / path) != value:
            raise RuntimeError(f"Prepared output changed: {path}")
    torch, model, config = setup_model()
    from mist.metrics import fingerprint_loss
    _, _, _, collate, _ = imports()
    arrays = np.load(OUT / "features.npz", allow_pickle=False)
    ids = [r["row"] for r in prepared["rows"] if r["split"] == "train" and prepared["decoys"][r["key"]]][:8]
    records = [{name: arrays[name][i] for name in arrays.files} for i in ids]
    batch = {k: v.cuda() for k, v in collate(records).items()}
    # Compare direct adapter collation to source tensors before the frozen forward.
    mapping = {"form_vec": "form_vec", "ion_vec": "ion_vec", "intens": "intens", "peak_type": "types", "lengths": "num_peaks", "instruments": "instruments"}
    manual = {dst: torch.from_numpy(arrays[src][ids].astype(np.float32 if src in ("form_vec", "intens") else np.int64)).cuda() for src, dst in mapping.items()}
    for name in mapping.values():
        torch.testing.assert_close(manual[name], batch[name], rtol=0, atol=0)
    model.eval()
    with torch.inference_mode():
        first, _ = model(batch)
        second, _ = model(manual)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        if not torch.isfinite(first).all() or first.shape != (8, 4096):
            raise RuntimeError("Frozen forward parity failed")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model.train().requires_grad_(True)
    prediction, auxiliary = model(batch)
    loss, parts = fingerprint_loss(prediction, batch["targets"], auxiliary["intermediate_predictions"], **con["initialization"]["loss"])
    (loss / 8).backward()
    torch.cuda.synchronize()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if not torch.isfinite(loss) or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Full FP32 gradient smoke failed")
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    optimizer_estimate = 2 * sum(p.numel()*p.element_size() for p in model.parameters())
    free, total = torch.cuda.mem_get_info()
    result = {"stage": "NO_OPTIMIZER_FULL_GRADIENT_SMOKE", "optimizer_steps": 0, "seed": SEED, "device": torch.cuda.get_device_name(), "torch": torch.__version__, "model_config": config["model"], "parameters": sum(p.numel() for p in model.parameters()), "batch_size": len(ids), "precision": "fp32", "all_six_inputs_exact": True, "frozen_forward_exact": True, "finite_gradients": True, "gradient_tensors": len(gradients), "loss": float(loss), "loss_parts": {k: float(v) for k,v in parts.items()}, "seconds": time.monotonic()-started, "max_allocated_bytes": allocated, "max_reserved_bytes": reserved, "adam_two_state_additional_bytes_estimate": optimizer_estimate, "gpu_total_bytes": total, "gpu_free_after_backward_bytes": free, "estimated_peak_with_adam_states_bytes": allocated + optimizer_estimate, "contract_sha256": sha(OUT / "contract.json"), "prepared_sha256": sha(OUT / "prepared.json"), "checkpoint_sha256": CHECKPOINT_SHA, "model_was_updated": False, "next": "Lead must approve contract and memory evidence; future training reloads strict EMA from scratch"}
    save(OUT / "smoke.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "smoke"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.workers)
    else:
        smoke()


if __name__ == "__main__":
    main()
