"""Run an isolated pure-natural-product legacy baseline and export a paired MIST gate.

This is the local 31-feature / 12-ranker baseline with TWO local FPNet checkpoints.
It is not the 0.524 v156 frontier. Retrieval and spectrum selection deliberately
mirror build_np_holdout_benchmark, including its truth-assisted mass agreement
selection, so this is a mechanism gate rather than deployment-parity evidence.
Only this script and artifacts/mist_np_gate_20261212/ are written.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from scripts import build_np_holdout_benchmark as benchmark

OUT = ROOT / "artifacts/mist_np_gate_20261212"
LIBS = ["enveda-np-examples", "masaryk"]
TIERS = ["DC", "D1", "D2"]
COVERAGE = 0.528
MAX_SPECTRA = 4
ENUMERATOR = rdMolStandardize.TautomerEnumerator()
OFFICIAL_KEY_HINTS = {}
OFFICIAL_KEY_HINT_STATS = Counter()
BASELINE_LABEL = "legacy_31feature_12ranker_2FPNet_local_not_v156"
RDLogger.DisableLog("rdApp.*")


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def file_info(path: Path, hash_content: bool = False):
    stat = path.stat()
    info = {"path": str(path.relative_to(ROOT)), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}
    if hash_content:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        info["sha256"] = digest.hexdigest()
    return info


@lru_cache(maxsize=None)
def official_key(smiles: str):
    if smiles in OFFICIAL_KEY_HINTS:
        OFFICIAL_KEY_HINT_STATS["hint_hits"] += 1
        return OFFICIAL_KEY_HINTS[smiles]
    OFFICIAL_KEY_HINT_STATS["rdkit_cache_misses"] += 1
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Unparseable SMILES: {smiles!r}")
    key = Chem.MolToInchiKey(ENUMERATOR.Canonicalize(molecule))[:14]
    if len(key) != 14:
        raise ValueError(f"Official canonicalization produced invalid key: {smiles!r}, {key!r}")
    return key


@lru_cache(maxsize=None)
def raw_key(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Unparseable SMILES: {smiles!r}")
    return Chem.MolToInchiKey(molecule)[:14]


def metric_summary(rows):
    ranks = np.array([r["baseline_rank"] for r in rows], dtype=np.int64)
    reciprocal = np.zeros(len(ranks), dtype=np.float64)
    valid = (ranks >= 1) & (ranks <= 25)
    reciprocal[valid] = 1.0 / ranks[valid]
    out = {"n": len(rows), "MRR@25": float(reciprocal.mean()) if len(rows) else 0.0,
           "truth_in_pool": float(np.mean(ranks >= 1)) if len(rows) else 0.0,
           "unsupported_protonated_input": sum(not r["mist_supported"] for r in rows)}
    for k in [1, 5, 10, 25, 100, 500]:
        out[f"Recall@{k}"] = float(np.mean((ranks >= 1) & (ranks <= k))) if len(rows) else 0.0
    out["rank_distribution"] = dict(Counter(
        "absent" if r < 1 else "1" if r == 1 else "2-5" if r <= 5 else
        "6-25" if r <= 25 else "26-100" if r <= 100 else "101-500" if r <= 500 else ">500"
        for r in ranks))
    return out


def measured_spectrum(spectrum):
    return {"mz": np.asarray(spectrum["mzs"], dtype=np.float64).tolist(),
            "intensity": np.asarray(spectrum["ints"], dtype=np.float64).tolist(),
            "precursor_mz": float(spectrum["p_mz"]),
            "adduct": str(spectrum["adduct"])}


def candidates_for(pool, molecule, tier):
    anchor = float(molecule["spectra"][0]["m0"])
    error = np.abs(pool["mass"] - anchor) / anchor * 1e6
    indices = np.flatnonzero(error <= benchmark.POOL_PPM)
    if not len(indices):
        indices = np.flatnonzero(error <= benchmark.POOL_FALLBACK_PPM)
    dropped = tier == "DC" and benchmark.stable_fraction(molecule["key14"]) < COVERAGE
    if dropped:
        indices = indices[pool["key14"][indices] != molecule["key14"]]
    return indices, dropped


def select_population():
    spectra = benchmark.load_np_spectra(LIBS)
    molecules = benchmark.build_molecules(spectra, MAX_SPECTRA)[:613]
    if len(molecules) != 613:
        raise AssertionError(f"Expected 613 raw pure-NP molecules, found {len(molecules)}")
    groups = defaultdict(list)
    for molecule in molecules:
        molecule["official_key14"] = official_key(molecule["smiles"])
        groups[molecule["official_key14"]].append(molecule)
    representatives = {key: group[0]["key14"] for key, group in groups.items()}
    for molecule in molecules:
        molecule["is_official_representative"] = (
            representatives[molecule["official_key14"]] == molecule["key14"])
        molecule["official_aliases"] = [m["key14"] for m in groups[molecule["official_key14"]]]
    if len(groups) != 612:
        raise AssertionError(f"Expected 612 official pure-NP identities, found {len(groups)}")
    return spectra, molecules, groups


def pool_arrays():
    frame = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet",
                            columns=["inchikey14", "canonical_smiles", "exact_mass"])
    return {"key14": frame.inchikey14.astype(str).to_numpy(),
            "smiles": frame.canonical_smiles.astype(str).to_numpy(),
            "mass": frame.exact_mass.to_numpy(dtype=np.float64)}


def prepare_exports(out: Path, molecules, pool):
    specs, candidate_lists, truths, primary, windows = [], [], [], [], {}
    for molecule in molecules:
        key = molecule["key14"]
        protonated = [s for s in molecule["spectra"] if s["adduct"] == "[M+H]+"]
        richest = max(protonated, key=lambda s: len(s["mzs"])) if protonated else None
        primary.append({"raw_key14": key, "official_key14": molecule["official_key14"],
                        "included_in_primary_metrics": molecule["is_official_representative"],
                        "all_positive": all(str(s["mode"]).lower().startswith("positive") for s in molecule["spectra"]),
                        "spectra": [measured_spectrum(s) for s in molecule["spectra"]],
                        "mist_supported": richest is not None,
                        "richest_protonated_npeaks": len(richest["mzs"]) if richest else 0})
        for tier in TIERS:
            mid = f"{key}_{tier}"
            indices, dropped = candidates_for(pool, molecule, tier)
            windows[mid] = indices
            if not molecule["is_official_representative"]:
                continue
            truths.append({"mid": mid, "tier": tier, "raw_truth_key14": key,
                           "truth_official_key14": molecule["official_key14"],
                           "truth_smiles": molecule["smiles"], "truth_formula": molecule["formula"],
                           "official_aliases": molecule["official_aliases"],
                           "raw_truth_dropped": bool(dropped),
                           "n_candidates_raw": len(indices), "mist_supported": richest is not None})
            if richest is not None:
                specs.append({"mid": mid, **measured_spectrum(richest)})
                candidate_lists.append(pool["smiles"][indices].tolist())
    write_json(out / "primary_queries.json", {"rows": primary})
    write_json(out / "truth.json", {"rows": truths, "n_official_identities": 612,
                                    "n_raw_identities": 613})
    write_json(out / "mist_inputs_unordered.json", {"specs": specs, "cand_lists": candidate_lists})
    print(f"[EXPORT] raw-window inputs ready: {len(specs)} supported tier rows; "
          f"{len(truths)} total tier rows", flush=True)
    return windows, {s["mid"]: s for s in specs}, truths


def check_leakage(out: Path, molecules):
    labels_path = ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv"
    cache_path = out / "finetune_identity_audit.json"
    label_fingerprint = file_info(labels_path, hash_content=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    if cache.get("labels_file") == label_fingerprint and cache.get("rdkit_version") == rdkit.__version__:
        ft_raw = set(cache["raw_keys"])
        ft_official = set(cache["official_keys"])
    else:
        labels = pd.read_csv(labels_path, sep="\t")
        smiles = labels.smiles.unique().tolist()
        print(f"[LEAKAGE] canonicalizing {len(smiles)} fine-tuning structures", flush=True)
        ft_raw = {raw_key(s) for s in smiles}
        ft_official = {official_key(s) for s in smiles}
        write_json(cache_path, {"labels_file": label_fingerprint, "rdkit_version": rdkit.__version__,
                               "raw_keys": sorted(ft_raw), "official_keys": sorted(ft_official)})
    overlap_raw = sorted(ft_raw & {m["key14"] for m in molecules})
    overlap_official = sorted(ft_official & {m["official_key14"] for m in molecules})
    if overlap_raw or overlap_official:
        raise AssertionError(f"Fine-tuning leakage: raw={overlap_raw}, official={overlap_official}")
    result = {"finetune_structures_raw": len(ft_raw), "finetune_structures_official": len(ft_official),
              "raw_overlap": overlap_raw, "official_overlap": overlap_official,
              "pretrained_overlap": "not_audited"}
    print(f"[LEAKAGE] raw and official overlap both zero; fine-tune identities {len(ft_official)}", flush=True)
    return result


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def invoke_baseline(directory: Path, logfile_path: Path, limit: int):
    directory.mkdir(parents=True, exist_ok=True)
    saved_argv, saved_outdir = sys.argv, benchmark.OUTDIR
    benchmark.OUTDIR = directory
    sys.argv = [str(ROOT / "scripts/build_np_holdout_benchmark.py"), "--libs", ",".join(LIBS),
                "--tiers", ",".join(TIERS), "--limit", str(limit), "--max-spectra", str(MAX_SPECTRA),
                "--coverage", str(COVERAGE)]
    started = time.perf_counter()
    try:
        with logfile_path.open("w", encoding="utf-8", buffering=1) as logfile:
            with contextlib.redirect_stdout(Tee(sys.stdout, logfile)), contextlib.redirect_stderr(Tee(sys.stderr, logfile)):
                print(f"[BASELINE] {BASELINE_LABEL}; argv={sys.argv!r}", flush=True)
                benchmark.main()
    finally:
        sys.argv, benchmark.OUTDIR = saved_argv, saved_outdir
    return time.perf_counter() - started


def verify_acceleration(reference: Path, accelerated: Path):
    before_records = [json.loads(s) for s in (reference / "np_holdout_records.jsonl").read_text().splitlines()]
    after_records = [json.loads(s) for s in (accelerated / "np_holdout_records.jsonl").read_text().splitlines()]
    before = np.load(reference / "np_holdout_evidence.npz", allow_pickle=True)
    after = np.load(accelerated / "np_holdout_evidence.npz", allow_pickle=True)
    if len(before_records) != len(after_records):
        raise AssertionError("Acceleration changed record count")
    for a, b in zip(before_records, after_records):
        for field in ["tier", "key14", "n_cands", "truth_in_pool", "truth_dropped", "truth_rank"]:
            if a[field] != b[field]:
                raise AssertionError(f"Acceleration changed {field}: {a[field]!r} != {b[field]!r}")
    tolerances = {"p_max": (1e-5, 1e-7), "p_mean": (1e-5, 1e-7),
                  "fpnet_max": (1e-5, 1e-3), "direct_max": (0.0, 0.0),
                  "analog_max": (0.0, 0.0), "support": (0.0, 0.0), "direct_any": (0.0, 0.0)}
    differences = {}
    for name, (relative, absolute) in tolerances.items():
        if before[name].shape != after[name].shape:
            raise AssertionError(f"Acceleration changed {name} shape")
        delta = float(np.max(np.abs(before[name] - after[name]))) if before[name].size else 0.0
        differences[name] = {"max_absolute_difference": delta, "rtol": relative, "atol": absolute}
        np.testing.assert_allclose(after[name], before[name], rtol=relative, atol=absolute,
                                   err_msg=f"Acceleration changed {name} evidence")
    np.testing.assert_array_equal(after["offsets"], before["offsets"])
    np.testing.assert_array_equal(after["tier"], before["tier"])
    # Matching truth ranks alone can hide a changed order of decoys. Require the
    # complete score ordering to agree for all nine first-three-molecule tier rows.
    for i, (a, b) in enumerate(zip(before["offsets"][:-1], before["offsets"][1:])):
        orders = []
        for evidence in (before, after):
            score = .5 * evidence["p_max"][a:b] + .5 * evidence["p_mean"][a:b]
            direct = evidence["direct_max"][a:b]
            if len(score):
                top = int(np.argmax(direct))
                score[top] += 10.0 if direct[top] >= .85 else 1.5 if direct[top] >= .70 else 0.0
            orders.append(np.argsort(-score, kind="mergesort"))
        np.testing.assert_array_equal(orders[0], orders[1], err_msg=f"Acceleration changed full order at row{i}")
    return {"passed": True, "molecules": 3, "tier_rows": len(before_records),
            "exact_truth_ranks": True, "exact_complete_candidate_orders": True,
            "evidence_differences": differences}


def run_baseline(out: Path):
    import torch
    from threadpoolctl import ThreadpoolController, threadpool_info

    baseline = out / "baseline_fast"
    expected = [baseline / name for name in ["np_holdout_metrics.json", "np_holdout_records.jsonl",
                                             "np_holdout_evidence.npz"]]
    if all(path.exists() for path in expected):
        audit = json.loads((out / "acceleration_audit.json").read_text())
        if not audit.get("equivalence", {}).get("passed"):
            raise AssertionError("Cannot reuse accelerated baseline without equivalence audit")
        print("[BASELINE] existing accelerated baseline found; reconstructing and asserting it", flush=True)
        return baseline
    if any(path.exists() for path in expected):
        raise RuntimeError("Partial accelerated baseline outputs found; inspect them before rerunning")

    original_fit = benchmark.fit_ranker
    original_fp_class = benchmark.FPNetEnsemble
    fitted = []
    fit_seconds = []
    fp_models = []
    controller = ThreadpoolController()
    audit = {"status": "equivalence_running", "original_job": "pwsh-880b7791749b489b",
             "original_job_cancelled_at_request_of": "lead",
             "original_log_preserved": "baseline.log",
             "original_partial_scope_preserved": "baseline_raw613/",
             "original_progress": "20/613 molecules at303s after196sassetfit; no completed evidence files",
             "cache_contents": "FPNet query fingerprint logits keyed by exact spectrum arrays and every inference argument",
             "cache_excludes": ["tier", "library matches", "library blinding masks", "candidate lists",
                                "analog scores", "fragment scores", "ranker input features", "ranker posterior evidence"],
             "fit_reuse": "Same twelve fitted legacy models reused for reference3, accelerated3, and full613",
             "threads_before": threadpool_info(), "torch_threads_before": torch.get_num_threads()}
    write_json(out / "acceleration_audit.json", audit)

    def fixed_fit():
        if not fitted:
            started = time.perf_counter()
            fitted.extend(original_fit())
            fit_seconds.append(time.perf_counter() - started)
        return fitted

    def fp_source(*args, **kwargs):
        if not fp_models:
            fp_models.append(original_fp_class(*args, **kwargs))
        return fp_models[0]

    class LimitedRanker:
        def __init__(self, model):
            self.model = model

        def predict_proba(self, features):
            with controller.limit(limits=1):
                return self.model.predict_proba(features)

    class CachedFP:
        def __init__(self, model):
            self.model = model
            self.cache = {}
            self.hits = 0
            self.misses = 0

        def predict_logits(self, mz_list, int_list, prec_mz, adduct, instrument_type=None,
                           ce_ev=25.0, ionization_mode="positive"):
            arrays = tuple((np.asarray(x).dtype.str, np.asarray(x).shape, np.asarray(x).tobytes())
                           for collection in (mz_list, int_list) for x in collection)
            key = (len(mz_list), len(int_list), arrays, float(prec_mz), str(adduct),
                   instrument_type, float(ce_ev), str(ionization_mode))
            if key not in self.cache:
                self.misses += 1
                value = self.model.predict_logits(mz_list, int_list, prec_mz, adduct,
                                                  instrument_type, ce_ev, ionization_mode)
                self.cache[key] = np.array(value, copy=True)
            else:
                self.hits += 1
            # Return a copy so downstream code cannot mutate the shared cache.
            return self.cache[key].copy()

    benchmark.fit_ranker = fixed_fit
    benchmark.FPNetEnsemble = fp_source
    try:
        reference = out / "equivalence_reference3"
        reference_seconds = invoke_baseline(reference, out / "equivalence_reference3.log", 3)
        torch.set_num_threads(4)
        cached_fp = CachedFP(fp_models[0])
        proxies = [LimitedRanker(model) for model in fitted]
        benchmark.fit_ranker = lambda: proxies
        benchmark.FPNetEnsemble = lambda *args, **kwargs: cached_fp
        accelerated = out / "equivalence_fast3"
        fast_seconds = invoke_baseline(accelerated, out / "equivalence_fast3.log", 3)
        equivalence = verify_acceleration(reference, accelerated)
        audit.update({"equivalence": equivalence, "reference_seconds_including_fit": reference_seconds,
                      "fit_seconds": fit_seconds[0], "fast3_seconds": fast_seconds,
                      "reference_seconds_excluding_fit": reference_seconds - fit_seconds[0],
                      "first3_runtime_speedup_excluding_fit": (reference_seconds - fit_seconds[0]) / fast_seconds,
                      "torch_threads_fast": torch.get_num_threads(), "threads_between_predict_calls": threadpool_info(),
                      "equivalence_cache_hits": cached_fp.hits, "equivalence_cache_misses": cached_fp.misses,
                      "status": "full_baseline_running"})
        write_json(out / "acceleration_audit.json", audit)
        print(f"[EQUIVALENCE] exact ranks and full candidate orders passed; {json.dumps(equivalence)}", flush=True)
        full_seconds = invoke_baseline(baseline, out / "baseline_fast.log", 613)
        audit.update({"status": "complete", "full_baseline_seconds": full_seconds,
                      "cache_hits_total": cached_fp.hits, "cache_misses_total": cached_fp.misses,
                      "candidate_or_library_evidence_cache_used": False})
        write_json(out / "acceleration_audit.json", audit)
    except Exception as error:
        audit.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        write_json(out / "acceleration_audit.json", audit)
        raise
    finally:
        benchmark.fit_ranker = original_fit
        benchmark.FPNetEnsemble = original_fp_class
    return baseline


def load_official_identity_hints(out: Path):
    plan_path = out / "inference/candidate_plan.json"
    if not plan_path.exists():
        return {"used": False, "reason": "candidate_plan.json is unavailable"}
    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError("Identity plan reuse requires official RDKit2026.03.3")
    entries = json.loads(plan_path.read_text())
    hints = {}
    for entry in entries:
        for key, smiles in entry["smiles_by_key"].items():
            if len(key) != 14 or not key.isalpha() or key != key.upper():
                raise ValueError(f"Invalid official identity in root inference plan: {key!r}")
            if smiles in hints and hints[smiles] != key:
                raise AssertionError(f"Root inference plan identity conflict for {smiles!r}")
            hints[smiles] = key
    ordered = sorted(hints)
    indices = sorted(set(np.linspace(0, len(ordered) - 1, min(32, len(ordered)), dtype=int).tolist())) if ordered else []
    for index in indices:
        smiles = ordered[index]
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES in root inference identity plan: {smiles!r}")
        measured_key = Chem.MolToInchiKey(ENUMERATOR.Canonicalize(molecule))[:14]
        if measured_key != hints[smiles]:
            raise AssertionError(f"Root plan is incompatible with official identity: {smiles!r}")
    OFFICIAL_KEY_HINTS.update(hints)
    OFFICIAL_KEY_HINT_STATS.clear()
    audit = {"used": True, "source": file_info(plan_path, hash_content=True),
             "source_module": file_info(ROOT / "src/inference/mist_channel.py", hash_content=True),
             "rdkit_version": rdkit.__version__, "unique_smiles": len(hints),
             "deterministic_identity_spot_checks": len(indices),
             "spot_checks_passed": True,
             "scope": "Root scorer's supported measured-spectrum candidate representatives; all absent SMILES use official RDKit canonicalization"}
    write_json(out / "identity_cache_reuse_audit.json", audit)
    return audit


def annotate_identity_flags(out: Path, molecules, rows):
    by_key = {m["key14"]: m for m in molecules}
    relevant = {value for m in molecules for value in (m["key14"], m["official_key14"])}
    frame = pd.read_parquet(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet",
                            columns=["inchikey14", "normalized_smiles"],
                            filters=[("inchikey14", "in", sorted(relevant))]).drop_duplicates()
    aliases = defaultdict(set)
    for entry in frame.itertuples():
        aliases[official_key(entry.normalized_smiles)].add(str(entry.inchikey14))
    flags = {}
    for key, molecule in by_key.items():
        official = molecule["official_key14"]
        known_remaining = sorted(aliases.get(official, set()) - {key})
        flags[key] = {"all_positive": all(str(s["mode"]).lower().startswith("positive") for s in molecule["spectra"]),
                      "raw_identity_changed": key != official,
                      "known_alias_reference_leak": bool(known_remaining),
                      "known_remaining_reference_raw_keys": known_remaining,
                      "known_alias_audit_scope": "reference rows whose raw key equals a query raw or official key; not exhaustive"}
    for row in rows:
        row.update(flags[row["raw_truth_key14"]])
    primary_path = out / "primary_queries.json"
    primary = json.loads(primary_path.read_text())
    for row in primary["rows"]:
        row.update(flags[row["raw_key14"]])
    write_json(primary_path, primary)
    representative = [m for m in molecules if m["is_official_representative"]]
    audit = {"scope": "known raw/official query keys only; no full-pool or full-reference canonicalization",
             "official_denominator": len(representative),
             "raw_identity_changed": sum(flags[m["key14"]]["raw_identity_changed"] for m in representative),
             "known_alias_reference_leak": sum(flags[m["key14"]]["known_alias_reference_leak"] for m in representative),
             "clean_identity_denominator": sum(not flags[m["key14"]]["raw_identity_changed"] for m in representative),
             "flags_by_raw_key": flags}
    write_json(out / "known_alias_identity_audit.json", audit)
    return audit


def reconstruct_exports(out: Path, baseline: Path, molecules, pool, windows, specs_by_mid):
    identity_cache_audit = load_official_identity_hints(out)
    records = [json.loads(line) for line in (baseline / "np_holdout_records.jsonl").read_text().splitlines()]
    evidence = np.load(baseline / "np_holdout_evidence.npz", allow_pickle=True)
    by_key = {m["key14"]: m for m in molecules}
    seen, result_rows = set(), []
    ordered_specs, ordered_lists, original_orders = [], [], []
    offset = evidence["offsets"]
    if len(offset) != len(records) + 1:
        raise AssertionError("Evidence offsets and record counts disagree")
    for row_number, record in enumerate(records):
        key, tier = record["key14"], record["tier"]
        mid = f"{key}_{tier}"
        if mid in seen:
            raise AssertionError(f"Duplicate baseline record: {mid}")
        seen.add(mid)
        molecule = by_key[key]
        indices = windows[mid]
        begin, end = map(int, offset[row_number:row_number + 2])
        if len(indices) != record["n_cands"] or len(indices) != end - begin:
            raise AssertionError(f"Candidate/evidence count mismatch at {mid}")
        score = .5 * evidence["p_max"][begin:end] + .5 * evidence["p_mean"][begin:end]
        direct = evidence["direct_max"][begin:end]
        if len(score):
            strongest = int(np.argmax(direct))
            if direct[strongest] >= benchmark.SHIELD_HI and direct[strongest] >= benchmark.MS2DEEP_SHIELD_MIN:
                score[strongest] += 10.0
            elif direct[strongest] >= benchmark.SHIELD_SOFT:
                score[strongest] += 1.5
        order = np.argsort(-score, kind="mergesort")
        ordered_indices = indices[order]
        raw_keys = pool["key14"][ordered_indices].tolist()
        # The benchmark defines truth_local as the FIRST matching row in the
        # unsorted mass window. Duplicate raw keys can have different features,
        # so searching the ranked KEY list asserts a different quantity.
        # Preserve the unchanged complete order and validate that exact row.
        truth_rows = np.flatnonzero(pool["key14"][indices] == key)
        raw_rank = (int(np.flatnonzero(order == truth_rows[0])[0]) + 1
                    if len(truth_rows) else -1)
        if raw_rank != record["truth_rank"]:
            raise AssertionError(f"Raw baseline rank mismatch at {mid}: {raw_rank} != {record['truth_rank']}")
        raw_smiles = pool["smiles"][ordered_indices].tolist()
        official_keys, official_smiles, used = [], [], set()
        for smiles in raw_smiles:
            canonical = official_key(smiles)
            if canonical not in used:
                used.add(canonical)
                official_keys.append(canonical)
                official_smiles.append(smiles)
        truth = molecule["official_key14"]
        canonical_rank = official_keys.index(truth) + 1 if truth in used else -1
        if not molecule["is_official_representative"]:
            continue
        row = {"mid": mid, "tier": tier, "raw_truth_key14": key,
               "truth_official_key14": truth, "truth_smiles": molecule["smiles"],
               "baseline_rank_raw": raw_rank, "baseline_rank": canonical_rank,
               "d_max": float(direct.max()) if len(direct) else 0.0,
               "n_candidates_raw": len(indices), "n_candidates_official": len(official_keys),
               "mist_supported": mid in specs_by_mid,
               "all_positive": all(str(s["mode"]).lower().startswith("positive") for s in molecule["spectra"]),
               "raw_truth_dropped": record["truth_dropped"],
               "official_truth_present_despite_drop": bool(record["truth_dropped"] and truth in used),
               "official_alias_query": len(molecule["official_aliases"]) > 1,
               "raw_identity_changed": key != truth,
               "official_aliases": molecule["official_aliases"],
               "ordered_smiles": official_smiles, "ordered_official_keys": official_keys}
        result_rows.append(row)
        original_orders.append({"mid": mid, "raw_ordered_smiles": raw_smiles,
                                "raw_ordered_keys": raw_keys, "raw_rank": raw_rank,
                                "ordered_smiles": official_smiles, "baseline_rank": canonical_rank})
        if mid in specs_by_mid:
            ordered_specs.append(specs_by_mid[mid])
            ordered_lists.append(official_smiles)
    # Empty candidate windows are skipped by the legacy writer. Keep them as zeros.
    for molecule in molecules:
        if not molecule["is_official_representative"]:
            continue
        for tier in TIERS:
            mid = f"{molecule['key14']}_{tier}"
            if mid in seen:
                continue
            if len(windows[mid]):
                raise AssertionError(f"Missing nonempty baseline row {mid}")
            dropped = tier == "DC" and benchmark.stable_fraction(molecule["key14"]) < COVERAGE
            result_rows.append({"mid": mid, "tier": tier, "raw_truth_key14": molecule["key14"],
                                "truth_official_key14": molecule["official_key14"],
                                "truth_smiles": molecule["smiles"], "baseline_rank_raw": -1,
                                "baseline_rank": -1, "d_max": 0.0, "n_candidates_raw": 0,
                                "n_candidates_official": 0, "mist_supported": mid in specs_by_mid,
                                "all_positive": all(str(s["mode"]).lower().startswith("positive") for s in molecule["spectra"]),
                                "raw_truth_dropped": bool(dropped),
                                "official_truth_present_despite_drop": False,
                                "official_alias_query": len(molecule["official_aliases"]) > 1,
                                "raw_identity_changed": molecule["key14"] != molecule["official_key14"],
                                "official_aliases": molecule["official_aliases"],
                                "ordered_smiles": [], "ordered_official_keys": []})
            original_orders.append({"mid": mid, "raw_ordered_smiles": [], "raw_ordered_keys": [],
                                    "raw_rank": -1, "ordered_smiles": [], "baseline_rank": -1})
            if mid in specs_by_mid:
                ordered_specs.append(specs_by_mid[mid])
                ordered_lists.append([])
    if len(result_rows) != 612 * len(TIERS):
        raise AssertionError(f"Expected 1836 official tier rows, found {len(result_rows)}")
    identity_audit = annotate_identity_flags(out, molecules, result_rows)
    write_json(out / "baseline_ordered_candidates.json", {"baseline": BASELINE_LABEL, "rows": original_orders})
    write_json(out / "baseline_rows.json", {"baseline": BASELINE_LABEL, "rows": result_rows})
    write_json(out / "mist_inputs.json", {"specs": ordered_specs, "cand_lists": ordered_lists})
    metrics = {tier: metric_summary([r for r in result_rows if r["tier"] == tier]) for tier in TIERS}
    clean_metrics = {tier: metric_summary([r for r in result_rows if r["tier"] == tier and not r["official_alias_query"]]) for tier in TIERS}
    clean580_metrics = {tier: metric_summary([r for r in result_rows if r["tier"] == tier and not r["raw_identity_changed"]]) for tier in TIERS}
    write_json(out / "baseline_official_metrics.json", {"baseline": BASELINE_LABEL,
               "all_official_identities": metrics, "excluding_raw_tautomer_alias_group": clean_metrics,
               "excluding_all_raw_identity_changes": clean580_metrics,
               "identity_audit_counts": {k: identity_audit[k] for k in ["official_denominator", "raw_identity_changed", "known_alias_reference_leak", "clean_identity_denominator"]},
               "raw_rank_assertions_passed": len(records), "empty_window_rows_added": len(result_rows) - sum(
                   by_key[r["key14"]]["is_official_representative"] for r in records)})
    print(f"[VERIFY] raw candidate counts and original truth ranks asserted for {len(records)} rows", flush=True)
    print(f"[METRICS] {json.dumps(metrics)}", flush=True)
    identity_cache_audit["lookup_statistics"] = dict(OFFICIAL_KEY_HINT_STATS)
    identity_cache_audit["lru_cache"] = str(official_key.cache_info())
    write_json(out / "identity_cache_reuse_audit.json", identity_cache_audit)
    return {"raw_rank_assertions_passed": len(records), "official_tier_rows": len(result_rows),
            "identity_cache_reuse": identity_cache_audit,
            "supported_tier_rows": len(ordered_specs), "baseline_metrics": metrics,
            "metrics_excluding_alias_group": clean_metrics,
            "metrics_excluding_all_raw_identity_changes": clean580_metrics,
            "known_alias_identity_audit": {k: identity_audit[k] for k in ["official_denominator", "raw_identity_changed", "known_alias_reference_leak", "clean_identity_denominator"]},
            "truth_present_despite_raw_drop": sum(r["official_truth_present_despite_drop"] for r in result_rows)}


def finalize_existing(out: Path):
    _, molecules, _ = select_population()
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    baseline_path = out / "baseline_fast"
    if not (out / "baseline_rows.json").exists():
        pool = pool_arrays()
        windows, specs, _ = prepare_exports(out, molecules, pool)
        manifest.update(reconstruct_exports(out, baseline_path, molecules, pool, windows, specs))
    path = out / "baseline_rows.json"
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    audit = annotate_identity_flags(out, molecules, rows)
    write_json(path, payload)
    metrics = {tier: metric_summary([r for r in rows if r["tier"] == tier]) for tier in TIERS}
    alias_metrics = {tier: metric_summary([r for r in rows if r["tier"] == tier and not r["official_alias_query"]]) for tier in TIERS}
    clean_metrics = {tier: metric_summary([r for r in rows if r["tier"] == tier and not r["raw_identity_changed"]]) for tier in TIERS}
    counts = {k: audit[k] for k in ["official_denominator", "raw_identity_changed", "known_alias_reference_leak", "clean_identity_denominator"]}
    metric_path = out / "baseline_official_metrics.json"
    metric_payload = json.loads(metric_path.read_text())
    metric_payload.update({"all_official_identities": metrics,
                          "excluding_raw_tautomer_alias_group": alias_metrics,
                          "excluding_all_raw_identity_changes": clean_metrics,
                          "identity_audit_counts": counts})
    write_json(metric_path, metric_payload)
    manifest.update({"baseline_metrics": metrics, "metrics_excluding_alias_group": alias_metrics,
                     "metrics_excluding_all_raw_identity_changes": clean_metrics,
                     "known_alias_identity_audit": counts,
                     "source_files_at_finalization": [file_info(ROOT / p, hash_content=True) for p in [
                        "scripts/experiment_mist_np_gate.py", "scripts/build_np_holdout_benchmark.py",
                        "scripts/build_hard_holdout_benchmark.py", "kaggle_submission_kernel/submission_script.py",
                        "src/models/fpnet.py"]],
                     "metadata_finalized_utc": datetime.now(timezone.utc).isoformat()})
    acceleration = out / "acceleration_audit.json"
    if acceleration.exists():
        manifest["runtime_acceleration"] = json.loads(acceleration.read_text())
    manifest["status"] = "complete"
    manifest.setdefault("completed_utc", datetime.now(timezone.utc).isoformat())
    note = "Known raw/official reference-key audit finds30 identities with tautomer evidence surviving legacy raw masks; exclude all32 raw-key changes for580 identity sensitivity; absence of other aliases is not globally certified."
    if note not in manifest["caveats"]:
        manifest["caveats"].append(note)
    manifest["final_output_files"] = [file_info(out / name, hash_content=True) for name in [
        "baseline_rows.json", "baseline_ordered_candidates.json", "mist_inputs.json", "baseline_official_metrics.json",
        "primary_queries.json", "known_alias_identity_audit.json", "acceleration_audit.json",
        "baseline_fast/np_holdout_metrics.json", "baseline_fast/np_holdout_records.jsonl", "baseline_fast/np_holdout_evidence.npz"]]
    write_json(manifest_path, manifest)
    print(f"[FINALIZE] known alias audit counts {counts}; clean580 metrics {json.dumps(clean_metrics)}", flush=True)


def audit_reconstruction(out: Path):
    """Certify saved-row alignment and bound precision without changing orders."""
    _, molecules, _ = select_population()
    by_key = {m["key14"]: m for m in molecules}
    pool = pool_arrays()
    baseline = out / "baseline_fast"
    records_path = baseline / "np_holdout_records.jsonl"
    evidence_path = baseline / "np_holdout_evidence.npz"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    evidence = np.load(evidence_path, allow_pickle=True)
    exports = json.loads((out / "baseline_rows.json").read_text())["rows"]
    exported = {r["mid"]: r for r in exports}
    local_mismatches, explained_duplicates, ambiguous = [], [], []
    cast_order_differences = 0
    for row_number, record in enumerate(records):
        key, tier = record["key14"], record["tier"]
        mid = f"{key}_{tier}"
        indices, _ = candidates_for(pool, by_key[key], tier)
        begin, end = map(int, evidence["offsets"][row_number:row_number + 2])
        if len(indices) != end - begin or len(indices) != record["n_cands"]:
            raise AssertionError(f"Evidence window alignment changed: {mid}")
        x, y = evidence["p_max"][begin:end], evidence["p_mean"][begin:end]
        direct = evidence["direct_max"][begin:end]
        top = int(np.argmax(direct))
        shield = (10.0 if direct[top] >= benchmark.SHIELD_HI and direct[top] >= benchmark.MS2DEEP_SHIELD_MIN
                  else 1.5 if direct[top] >= benchmark.SHIELD_SOFT else 0.0)
        score32 = .5 * x + .5 * y
        score64 = .5 * x.astype(float) + .5 * y.astype(float)
        score32[top] += shield
        score64[top] += shield
        order = np.argsort(-score32, kind="mergesort")
        order64 = np.argsort(-score64, kind="mergesort")
        cast_order_differences += not np.array_equal(order, order64)
        truth_rows = np.flatnonzero(pool["key14"][indices] == key)
        row_rank = (int(np.flatnonzero(order == truth_rows[0])[0]) + 1
                    if len(truth_rows) else -1)
        keys = pool["key14"][indices[order]].tolist()
        first_key_rank = keys.index(key) + 1 if key in keys else -1
        if row_rank != record["truth_rank"]:
            local_mismatches.append({"mid": mid, "stored": record["truth_rank"], "reconstructed": row_rank})
        if first_key_rank != row_rank:
            explained_duplicates.append({"mid": mid, "benchmark_first_pool_row_rank": row_rank,
                                         "first_matching_identity_rank": first_key_rank,
                                         "matching_pool_indices": indices[truth_rows].tolist()})
        # Original float64 posterior values lie between adjacent float32 midpoints.
        lower = .25 * (x.astype(float) + np.nextafter(x, np.float32(-np.inf)).astype(float)
                       + y.astype(float) + np.nextafter(y, np.float32(-np.inf)).astype(float))
        upper = .25 * (x.astype(float) + np.nextafter(x, np.float32(np.inf)).astype(float)
                       + y.astype(float) + np.nextafter(y, np.float32(np.inf)).astype(float))
        lower[top] += shield
        upper[top] += shield
        lower = np.nextafter(lower, -np.inf)
        upper = np.nextafter(upper, np.inf)
        overlaps = np.flatnonzero(lower[order64[:-1]] <= upper[order64[1:]])
        for rank in overlaps:
            left, right = map(int, order64[rank:rank + 2])
            smiles = pool["smiles"][indices[[left, right]]].tolist()
            canonical = [official_key(s) for s in smiles]
            official_order = exported.get(mid, {}).get("ordered_official_keys", [])
            canonical_ranks = [official_order.index(k) + 1 if k in official_order else None for k in canonical]
            ambiguous.append({"mid": mid, "raw_ranks": [int(rank) + 1, int(rank) + 2],
                              "pool_indices": indices[[left, right]].tolist(),
                              "raw_keys": pool["key14"][indices[[left, right]]].tolist(),
                              "official_keys": canonical, "official_ranks": canonical_ranks,
                              "is_official_truth": [k == by_key[key]["official_key14"] for k in canonical]})
    if local_mismatches:
        raise AssertionError(f"Saved baseline still has {len(local_mismatches)} exact-row mismatches")
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "source_files": [file_info(p, True) for p in [Path(__file__), records_path, evidence_path,
                                                            out / "baseline_rows.json"]],
              "baseline": BASELINE_LABEL, "records_checked": len(records),
              "raw_truth_row_assertions_passed": len(records),
              "raw_truth_row_mismatches": local_mismatches,
              "duplicate_raw_pool_rows": len(pool["key14"]) - len(set(pool["key14"])),
              "previous_rank_mismatches_explained_by_duplicate_rows": len(explained_duplicates),
              "duplicate_rank_examples": explained_duplicates,
              "float32_vs_cast_float64_full_order_differences": cast_order_differences,
              "precision_interval_ambiguous_adjacent_pairs": ambiguous,
              "precision_ambiguous_pairs_in_official_top25": sum(
                  any(r is not None and r <= 25 for r in p["official_ranks"]) for p in ambiguous),
              "precision_ambiguous_pairs_involving_truth": sum(any(p["is_official_truth"]) for p in ambiguous),
              "correction_to_initial_precision_audit": "All85 apparent truth-rank mismatches came from using first ranked identity instead of benchmark first unsorted pool row. No truth-based tie resolution or order change was made.",
              "precision_scope": "Original float64 scores were not saved. Adjacent score intervals certify ordering except the explicitly listed pairs; official top25 and truth ranks are checked separately.",
              "official_export_rows": len(exports), "tier_counts": dict(Counter(r["tier"] for r in exports))}
    target = out / "reconstruction_integrity_audit.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"[INTEGRITY] {json.dumps({k: report[k] for k in ['records_checked', 'previous_rank_mismatches_explained_by_duplicate_rows', 'float32_vs_cast_float64_full_order_differences', 'precision_ambiguous_pairs_in_official_top25', 'precision_ambiguous_pairs_involving_truth', 'official_export_rows', 'tier_counts']})}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-reconstruction", action="store_true", help="Audit saved candidate-row ranks and score precision after export")
    parser.add_argument("--prepare-only", action="store_true", help="Export raw-window inputs without running baseline")
    parser.add_argument("--finalize-existing", action="store_true", help="Refresh mechanical flags and source hashes without recomputing rankings")
    args = parser.parse_args()
    if args.audit_reconstruction:
        audit_reconstruction(OUT)
        return
    if args.finalize_existing:
        finalize_existing(OUT)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = {"status": "preparing", "created_utc": datetime.now(timezone.utc).isoformat(),
                "baseline": BASELINE_LABEL, "rdkit_version": rdkit.__version__,
                "population_libraries": LIBS, "tiers": TIERS, "raw_limit": 613,
                "official_query_denominator_per_tier": 612, "max_spectra_per_raw_molecule": MAX_SPECTRA,
                "coverage_deletion_fraction": COVERAGE,
                "baseline_ranker": {"n_features": benchmark.N_FEAT, "n_models": 12,
                                    "w1_priors": list(benchmark.W1_PRIORS), "seeds": list(benchmark.SEEDS),
                                    "gbm": benchmark.GBM},
                "fpnet_checkpoints": ["artifacts/fp_models/fp_single_aug.pt", "artifacts/fp_models/fp_merged_m1.pt"],
                "caveats": [
                    "This legacy baseline is not the 0.524 v156 frontier and has no current leaderboard claim.",
                    "Legacy build_molecules uses labeled structure mass to select spectra and filter agreement<=30ppm.",
                    "Legacy candidate geometry uses first selected measured neutral mass; no median/PPM_OFFSET correction.",
                    "DC deletes truths by a fixed raw-key hash; its coverage ceiling does not estimate hidden-test coverage.",
                    "D1 includes reference spectra of query structures and is a guard, not generalization evidence.",
                    "Pure NP613 contains one raw-key tautomer alias group; raw-key D2/DC blinding can retain sibling evidence.",
                    "Primary metrics deduplicate query and candidate identities with official RDKit tautomer canonicalization.",
                    "MIST receives richest actual [M+H]+ spectrum among legacy-selected maximum4; unsupported queries stay in denominator.",
                    "No pretrained-MIST training-set overlap audit was performed."],
                "source_files": [file_info(ROOT / p, hash_content=True) for p in [
                    "scripts/experiment_mist_np_gate.py", "scripts/build_np_holdout_benchmark.py",
                    "scripts/build_hard_holdout_benchmark.py", "kaggle_submission_kernel/submission_script.py",
                    "src/models/fpnet.py"]],
                "asset_files": [file_info(ROOT / p) for p in ["dataset/train.parquet",
                    "artifacts/v3_clean/candidate_union.parquet", "artifacts/ranker_public/rank_train.npz",
                    "artifacts/v3_clean/clean_v4_reference_library.parquet",
                    "artifacts/fp_models/fp_single_aug.pt", "artifacts/fp_models/fp_merged_m1.pt"]]}
    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError(f"Official metric requires RDKit2026.03.3, found {rdkit.__version__}")
    if benchmark.N_FEAT != 31 or len(benchmark.W1_PRIORS) * len(benchmark.SEEDS) != 12:
        raise AssertionError("Legacy ranker configuration changed")
    write_json(manifest_path, manifest)
    try:
        spectra, molecules, groups = select_population()
        pool = pool_arrays()
        windows, specs, truths = prepare_exports(OUT, molecules, pool)
        manifest.update({"status": "inputs_ready", "raw_molecules": len(molecules),
                         "official_molecules": len(groups), "input_spectra": len(spectra),
                         "selected_spectra": sum(len(m["spectra"]) for m in molecules),
                         "pool_rows": len(pool["key14"]), "supported_primary_tier_rows": len(specs),
                         "raw_truth_key_changes": sum(m["key14"] != m["official_key14"] for m in molecules),
                         "official_alias_groups": {key: [m["key14"] for m in group]
                                                   for key, group in groups.items() if len(group) > 1}})
        write_json(manifest_path, manifest)
        manifest["leakage"] = check_leakage(OUT, molecules)
        write_json(manifest_path, manifest)
        if args.prepare_only:
            return
        manifest["status"] = "baseline_running"
        write_json(manifest_path, manifest)
        baseline = run_baseline(OUT)
        manifest["status"] = "reconstructing"
        write_json(manifest_path, manifest)
        manifest.update(reconstruct_exports(OUT, baseline, molecules, pool, windows, specs))
        manifest["status"] = "complete"
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        finalize_existing(OUT)
        print(f"[DONE] {manifest_path}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
