"""Read-only target-instrument / new measured-spectra training feasibility audit.

Only the exclusive JSON output is created. No training or NP model selection.
All metadata counts are exact for the byte-hashed local parquet. Official IDs
are bounded to previously verified cache representations and selected SMILES;
raw/literal exclusions never certify canonical disjointness of the whole table.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
NP = ROOT / "artifacts/mist_np_gate_20261212"
PROJECTION = ROOT / "artifacts/mist2026_projection_20261212"
CANOPUS = ROOT / "assets/mist2026/canopus_metadata"
OUTPUT = ROOT / "artifacts/validation/timstof_training_feasibility_20261212.json"
TE = rdMolStandardize.TautomerEnumerator()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(smiles):
    RDLogger.DisableLog("rdApp.warning")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparseable selected SMILES: {smiles}")
    return smiles, {"raw": Chem.MolToInchiKey(mol).split("-")[0],
                    "key": Chem.MolToInchiKey(TE.Canonicalize(mol)).split("-")[0]}


def summary(frame):
    return {"spectra": len(frame), "raw_key14": int(frame.inchikey14.nunique()),
            "full_inchikey": int(frame.inchikey.nunique()),
            "literal_smiles": int(frame.normalized_smiles.nunique()),
            "num_peaks_median": float(frame.num_peaks.median()) if len(frame) else None,
            "num_peaks_at_least8": int((frame.num_peaks >= 8).sum())}


def grouped(frame, columns):
    result = []
    for labels, sub in frame.groupby(columns, sort=True, dropna=False):
        labels = labels if isinstance(labels, tuple) else (labels,)
        result.append({**{k: None if pd.isna(v) else v for k, v in zip(columns, labels)}, **summary(sub)})
    return result


def identity_sets():
    primary = load(NP / "primary_queries.json")["rows"]
    truths = load(NP / "truth.json")["rows"]
    raw = {r["raw_key14"] for r in primary}
    official = {r["official_key14"] for r in primary}
    bad = raw | official
    for row in truths:
        bad.update(row["official_aliases"])
    assert len(primary) == len(raw) == 613 and len(official) == 612 and len(bad) == 645
    return bad, raw, official, {r["truth_smiles"] for r in truths}


def verified_cache():
    peer = load(PROJECTION / "peer_review_data.json")
    assert peer["all_checks_passed"] and peer["rdkit"] == "2026.03.3"
    assert peer["prepared_sha256"] == sha(PROJECTION / "prepared.json")
    assert peer["representations_sha256"] == sha(PROJECTION / "representations.json")
    expected = {v["smiles"]: k for k, v in load(PROJECTION / "representations.json").items()}
    for row in load(PROJECTION / "prepared.json")["rows"]:
        previous = expected.setdefault(row["smiles"], row["key"])
        assert previous == row["key"]
    cache = {}
    for line in (PROJECTION / "identity_cache.jsonl").read_text(encoding="utf-8").splitlines():
        smiles, identity = json.loads(line)
        cache[smiles] = identity
    verified = {}
    for smiles, key in expected.items():
        assert cache[smiles]["key"] == key
        verified[smiles] = cache[smiles]
    return cache, verified, peer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample-per-library", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Official RDKit 2026.03.3 required")
    started = time.monotonic()
    train_path = ROOT / "dataset/train.parquet"
    cols = ["instrument_type", "ingest_lib", "adduct", "ionization_mode", "inchikey14", "inchikey",
            "normalized_smiles", "molecular_formula", "num_peaks", "precursor_error_ppm", "precursor_mz"]
    df = pd.read_parquet(train_path, columns=cols)
    bad, np_raw, np_official, truth_smiles = identity_sets()
    cache, verified, peer = verified_cache()
    labs = pd.read_csv(CANOPUS / "labels.tsv", sep="\t", dtype=str, keep_default_na=False)
    names = np.load(CANOPUS / "official_train_names.npy", allow_pickle=False)
    source_names = {str(n).rsplit("_collision ", 1)[0] for n in names}
    can = labs[labs.spec.isin(source_names)]
    assert len(names) == len(can) == len(source_names) == 6810
    can_raw = set(can.inchikey.str.split("-").str[0])
    can_smiles = set(can.smiles)
    assert can_smiles <= set(cache)
    can_official = {cache[s]["key"] for s in can_smiles}
    assert len(can_raw) == len(can_smiles) == 6092 and len(can_official) == 6085
    can_all_raw = set(labs.inchikey.str.split("-").str[0])
    can_all_smiles = set(labs.smiles)
    ft_labels = pd.read_csv(ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv", sep="\t")
    ft_split = pd.read_csv(ROOT / "temp_probe/mist/train_set/split_pos.tsv", sep="\t")
    ft = ft_labels.merge(ft_split, left_on="spec", right_on="name", validate="one_to_one")
    ft_train = ft[ft["split"].eq("train")]
    assert len(ft_train) == 28345 and ft_train.smiles.nunique() == 14624
    old_train_smiles = set(ft_train.smiles)
    old_train_raw = set(df.loc[df.normalized_smiles.isin(old_train_smiles), "inchikey14"])
    ft_identity = load(NP / "finetune_identity_audit.json")
    assert ft_identity["rdkit_version"] == "2026.03.3"
    assert ft_identity["labels_file"]["sha256"] == sha(ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv")
    ft_all_official = set(ft_identity["official_keys"])
    t = df[df.instrument_type.eq("timsTOF")]
    public_h = df[df.adduct.eq("[M+H]+") & ~df.ingest_lib.eq("enveda-180")]
    raw_excluded = public_h[~public_h.inchikey14.isin(bad)]
    fresh = raw_excluded[~raw_excluded.inchikey14.isin(can_raw) & ~raw_excluded.normalized_smiles.isin(can_smiles)]
    allowed = {"C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si"}
    def formula_allowed(formula):
        if not isinstance(formula, str) or not formula:
            return False
        tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
        return bool(tokens) and "".join(e + n for e, n in tokens) == formula and {e for e, _ in tokens} <= allowed
    formula_mask = fresh.molecular_formula.map(formula_allowed)
    neutral = fresh.precursor_mz - 1.00727646677
    sparse = fresh[fresh.num_peaks.between(8, 64) & neutral.between(150, 1000) & formula_mask]
    fresh_all_source = raw_excluded[~raw_excluded.inchikey14.isin(can_all_raw)
                                     & ~raw_excluded.normalized_smiles.isin(can_all_smiles)]
    distinct = fresh[~fresh.normalized_smiles.isin(old_train_smiles) & ~fresh.inchikey14.isin(old_train_raw)]
    cached = distinct[distinct.normalized_smiles.isin(verified)].copy()
    cached["official_key14"] = cached.normalized_smiles.map(lambda s: verified[s]["key"])
    cached["computed_raw_key14"] = cached.normalized_smiles.map(lambda s: verified[s]["raw"])
    cached_clean = cached[~cached.official_key14.isin(bad | can_official)
                          & ~cached.computed_raw_key14.isin(bad | can_raw)]
    sparse_cached = sparse[sparse.normalized_smiles.isin(verified)].copy()
    sparse_cached["official_key14"] = sparse_cached.normalized_smiles.map(lambda s: verified[s]["key"])
    sparse_cached["computed_raw_key14"] = sparse_cached.normalized_smiles.map(lambda s: verified[s]["raw"])
    sparse_cached_clean = sparse_cached[~sparse_cached.official_key14.isin(bad | can_official)
                                       & ~sparse_cached.computed_raw_key14.isin(bad | can_raw)]
    hold = pd.DataFrame([json.loads(line) for line in
                        (ROOT / "artifacts/timstoof_holdout/records.jsonl").read_text().splitlines()])
    source_pairs = df[df.inchikey14.isin(set(hold.key14))][["inchikey14", "normalized_smiles", "ingest_lib"]].drop_duplicates()
    hold_origin = hold.merge(source_pairs, left_on=["key14", "smiles"],
                             right_on=["inchikey14", "normalized_smiles"], how="left", validate="one_to_one")
    assert len(hold) == len(hold_origin) == 400 and hold_origin.ingest_lib.notna().all()
    # No whole-pool enumeration: 400 holdout SMILES, at most32 per public library,
    # and16 CANOPUS cache checks. Official cache counts describe only its coverage.
    selected = set(hold.smiles)
    for _, library in distinct.groupby("ingest_lib", sort=True):
        selected.update(sorted(set(library.normalized_smiles), key=lambda s: hashlib.sha256(s.encode()).hexdigest())[:args.sample_per_library])
    selected.update(sorted(can_smiles)[:16])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        identities = dict(executor.map(canonical, sorted(selected), chunksize=1))
    for smiles, identity in identities.items():
        if smiles in cache:
            assert identity["key"] == cache[smiles]["key"] and identity["raw"] == cache[smiles]["raw"]
    hold["official_key14"] = hold.smiles.map(lambda s: identities[s]["key"])
    sampled = distinct[distinct.normalized_smiles.isin(identities)].copy()
    sampled["official_key14"] = sampled.normalized_smiles.map(lambda s: identities[s]["key"])
    sampled["computed_raw_key14"] = sampled.normalized_smiles.map(lambda s: identities[s]["raw"])
    sampled_clean = sampled[~sampled.official_key14.isin(bad | can_official)
                            & ~sampled.computed_raw_key14.isin(bad | can_raw)]
    hqueries = pd.read_parquet(ROOT / "artifacts/timstoof_holdout/queries.parquet")
    hsource = df[df.inchikey14.isin(set(hold.key14)) & df.normalized_smiles.isin(set(hold.smiles))]
    e180 = t[t.ingest_lib.eq("enveda-180")]
    e180_post = e180[~e180.inchikey14.isin(bad | can_raw | old_train_raw)
                       & ~e180.normalized_smiles.isin(can_smiles | old_train_smiles | truth_smiles)]
    def stage(frame):
        return {"total": summary(frame), "by_library": grouped(frame, ["ingest_lib"]),
                "by_library_instrument": grouped(frame, ["ingest_lib", "instrument_type"])}
    files = [train_path, NP / "primary_queries.json", NP / "truth.json", NP / "finetune_identity_audit.json", CANOPUS / "labels.tsv",
             CANOPUS / "official_train_names.npy", PROJECTION / "identity_cache.jsonl",
             PROJECTION / "prepared.json", PROJECTION / "representations.json", PROJECTION / "peer_review_data.json",
             ROOT / "artifacts/timstoof_holdout/records.jsonl", ROOT / "artifacts/timstoof_holdout/queries.parquet",
             ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv", ROOT / "temp_probe/mist/train_set/split_pos.tsv",
             ROOT / "scripts/build_timstoof_ordering_holdout.py", ROOT / "scripts/mist_build_finetune_set.py",
             ROOT / "scripts/mist_filter_adducts.py", Path(__file__)]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "rdkit": rdBase.rdkitVersion,
        "scope": "Read-only metadata and selected identity feasibility; no model training, NP tuning or performance claim",
        "method": "Full11column metadata pass; exact raw/literal counts, existing independently verified representation identities, bounded fresh canonicalization. No peak-array validation or whole-table official canonicalization.",
        "np_exclusion": {"raw": len(np_raw), "official": len(np_official), "alias_union": len(bad), "forbidden": sorted(bad)},
        "canopus_membership": {"compact_train_spectra": len(names), "raw_structures": len(can_raw),
                                "literal_smiles": len(can_smiles), "official_structures": len(can_official),
                                "all_source_rows": len(labs), "all_source_raw": len(can_all_raw), "all_source_literal": len(can_all_smiles),
                                "limitation": "Compact6810 membership differs from published9181 training rows; measured source and synthetic pretraining are incomplete lineage, so absence is not full checkpoint disjointness."},
        "full_train": summary(df), "instrument_library_adduct": grouped(df, ["instrument_type", "ingest_lib", "adduct"]),
        "all_libraries": grouped(df, ["ingest_lib"]),
        "timsTOF": {"all": summary(t), "by_library": grouped(t, ["ingest_lib"]),
                    "library_adduct": grouped(t, ["ingest_lib", "adduct"]),
                    "after_NP_raw645_exclusion": grouped(t[~t.inchikey14.isin(bad)], ["ingest_lib"]),
                    "after_NP_raw645_exclusion_outside_enveda180": summary(t[~t.inchikey14.isin(bad) & ~t.ingest_lib.eq("enveda-180")]),
                    "enveda180_after_NP_CANOPUS_and_oldFT_raw_literal_exclusions": summary(e180_post)},
        "public_non_enveda180_Hplus": {"all": stage(public_h), "NP_raw645_excluded": stage(raw_excluded),
                                      "NP_raw645_and_CANOPUS_train_raw_or_literal_excluded": stage(fresh),
                                      "NP_raw645_and_CANOPUS_entire_source_raw_or_literal_excluded": stage(fresh_all_source),
                                      "also_oldFT28345_train_raw_or_literal_excluded": stage(distinct)},
        "sparse_Hplus_feasibility": {"filters": "Nonenveda180,H+,NP645raw and compactCANOPUSraw/literal purged,num_peaks8..64,measured precursor minus proton150..1000Da,strict formula only C,H,As,B,Br,Cl,Co,F,Fe,I,K,N,Na,O,P,S,Se,Si",
                                     "metadata_bound": stage(sparse),
                                     "also_oldFT_gradient_raw_literal_excluded": stage(sparse[~sparse.inchikey14.isin(old_train_raw) & ~sparse.normalized_smiles.isin(old_train_smiles)]),
                                     "verified_cached_metadata": summary(sparse_cached),
                                     "verified_cached_after_NP_CANOPUS_official_exclusion": summary(sparse_cached_clean),
                                     "verified_cached_official_keys_after": int(sparse_cached_clean.official_key14.nunique()),
                                     "cached_clean_official_by_library": [{**r, "official_keys": int(sparse_cached_clean[sparse_cached_clean.ingest_lib.eq(r["ingest_lib"])].official_key14.nunique())} for r in grouped(sparse_cached_clean, ["ingest_lib"])],
                                     "limit": "Counts are feasibility bounds, not a selected train/validation manifest; metadata num_peaks differs from validated positive finite model peaks. Canonicalize and validate all actual selected representatives before fitting."},
        "cached_official_subset": {"independent_cache_basis": "peer_review_data verified actual representations/positive aliases; hashes checked before use; unrelated cache entries not counted",
                                  "verified_literal_cache_size": len(verified), "peer": peer,
                                  "metadata_covered": summary(cached), "before_official_exclusion_keys": int(cached.official_key14.nunique()),
                                  "after_NP_and_CANOPUS_official_exclusion": summary(cached_clean),
                                  "after_official_exclusion_keys": int(cached_clean.official_key14.nunique()),
                                  "by_library": [{**r, "official_keys": int(cached_clean[cached_clean.ingest_lib.eq(r["ingest_lib"])].official_key14.nunique())}
                                                 for r in grouped(cached_clean, ["ingest_lib"])],
                                  "limitation": "Partial, selected cache coverage is not a random sample or whole-table canonical split certificate; oldFT official alias exclusion remains incomplete."},
        "bounded_fresh_official_check": {"canonicalized_literals": len(identities),
                                         "public_sample_before": summary(sampled), "public_sample_after_NP_CANOPUS_official_exclusion": summary(sampled_clean),
                                         "sample_official_keys_after": int(sampled_clean.official_key14.nunique()),
                                         "identities": identities},
        "timstoof_holdout400": {"records": len(hold), "raw_keys": int(hold.key14.nunique()),
                                "official_keys": int(hold.official_key14.nunique()), "query_spectra": len(hqueries),
                                "joined_source_counts": hold_origin.ingest_lib.value_counts().to_dict(),
                                "source_spectra_all_views": grouped(hsource, ["ingest_lib", "adduct"]),
                                "query_adducts": hqueries.adduct.value_counts().to_dict(),
                                "NP_raw645_overlap": int(hold.key14.isin(bad).sum()),
                                "NP_official_overlap": int(hold.official_key14.isin(bad).sum()),
                                "CANOPUS_train_raw_overlap": int(hold.key14.isin(can_raw).sum()),
                                "CANOPUS_train_official_overlap": int(hold.official_key14.isin(can_official).sum()),
                                "legacy_FT_gradient_train_literal_overlap": int(hold.smiles.isin(old_train_smiles).sum()),
                                "legacy_FT_gradient_train_raw_overlap": int(hold.key14.isin(old_train_raw).sum()),
                                "legacy_FT_all_splits_literal_overlap": int(hold.smiles.isin(set(ft.smiles)).sum()),
                                "legacy_FT_all_splits_official_overlap": int(hold.official_key14.isin(ft_all_official).sum()),
                                "legacy_FT_gradient_official_overlap_lower_bound": int(hold.smiles.isin(old_train_smiles).sum()),
                                "legacy_FT_gradient_official_overlap_upper_bound": int(hold.official_key14.isin(ft_all_official).sum()),
                                "legacy_FT_official_cache_limit": "All31505/16249label cache has exact official membership but no SMILES-to-official or split membership map. Literal gradient matches are lower bound; all-split official matches are upper bound. No large FT recanonicalization.",
                                "selection": "Builder filters ANY timsTOF+five adducts+finite labeled precursor_error_ppm+truth in pool, shuffles tuple(key,SMILES,formula), takes first4 source spectra, retains40-260 candidate crowding; no ingest-library, NP identity or model-training exclusion; hardcodes lib=TIMSTOOF_TRAIN, erasing provenance.",
                                "interpretation": "Drug-like measured instrument ordering diagnostic only, not NP gate; possible structure memorization for models trained on competition spectra. Crowding and known-truth/pool selection shift distribution; no blanket leakage-free model certificate."},
        "legacy_FT_selection": {"gradient_rows": len(ft_train), "gradient_literal_smiles": len(old_train_smiles),
                                "raw_keys_matching_gradient_literals": len(old_train_raw),
                                "all_split_literal_smiles": int(ft.smiles.nunique()),
                                "code_evidence": "mist_build_finetune_set filters timsTOF then groupby rawkey head2 then head60000 in existing row order, excluding only legacy60 raw validation keys; no ingest stratification or full613raw/612official exclusions. mist_filter_adducts splits by literal SMILES, not official identity.",
                                "source_composition": "Earlier reconstructed actual selection was entirely enveda-180. A literal join alone is ambiguous for shared public structures and cannot prove acquisition origin."},
        "provenance": [
            {"url": "https://zenodo.org/records/21211983", "record": "Enveda-180 v2, published2026-07-06",
             "primary_evidence": "High-throughput pooled LC-MS/MS profiling of Enamine HLL-200; Bruker timsTOF Pro2 PASEF; nominal20/40/60eV both polarities. Source reports1175202 spectra/184088 connectivity blocks.",
             "correction": "Synthetic/drug-like chemical collection does not mean simulated spectra. Earlier blanket synthetic enveda-180 spectra wording is unsupported and should be corrected to measured spectra of drug-like compounds.",
             "version_limit": "Local enveda-1801153785 rows/182941rawkeys differ from v2; no downloaded source digest or exact row manifest binds local ingest to that release."},
            {"url": "https://zenodo.org/records/21105617", "record": "MSnLib v8, published2026-07-01",
             "primary_evidence": "Flow injection Orbitrap ID-X acquired libraries; standard MS2 and merged ALL_MSN_TO_PSEUDO_MS2 may coexist; includes NIHNP/TargetMolNPHTS as well as drug/diversity compounds.",
             "version_limit": "pluskal_ms2 label+Orbitrap is consistent with MSnLib but local schema lacks original accession/SPECTYPE/subcollection, so exact version and NP subset provenance are not certified. Aggregated pseudoMS2 from measured stages is not a simulated spectrum, yet differs from direct MS2."},
            {"url": "https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data",
             "local_evidence": "The immutable competition parquet has source ingest labels and instrument/adduct/CE/peak metadata, not acquisition accessions. Public source labels support candidate corpus assembly; per-record measured/NP lineage needs the original library manifests.",
             "workspace_reference": "artifacts/ref_datasets/dmitriigluzdov_benchmark/README.md identifies NP250/1184 as measured timsTOF and notes frozen models' training exposure changes panel accuracy."},
        ],
        "recommendation": {"new_disjoint_measured_timsTOF_NP_population": "NOT_PRESENT: all non-enveda180 timsTOF rows are reserved NP examples and disappear under NP raw645 exclusion.",
                           "new_public_measured_encoder_adaptation": "DATA_FEASIBLE: many H+ raw/literal structures remain beyond CANOPUS6810 and oldFT28345. This can justify one prespecified encoder adaptation with sparse-spectrum augmentation, after official identity exclusion/splits and source/peak checks; no gain is established.",
                           "do_not": "Do not reuse old400 as NP promotion gate or describe all enveda180 spectra as simulated; do not relabel a frozen CANOPUS head as new-domain encoder learning.",
                           "required_before_fit": "Create exact source-row manifest; canonicalize actual selected train/validation representatives under RDKit2026.03.3 and reject both raw+official NP645 identities; canonical identity split including negatives; remove cross-source duplicates, precursor/intensity invalid peaks and distinguish pseudoMS2; fix augmentation/selection on non-NP validation only; evaluate NP once with unconditional stable/source-absent DC/D1/D2."},
        "model_tested": False, "kernel_version": None, "submission_ref": None, "kaggle_score": None,
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in files],
        "seconds": time.monotonic() - started,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output),
                      "timsTOF": report["timsTOF"],
                      "public_Hplus_stages": {k: v["total"] for k, v in report["public_non_enveda180_Hplus"].items()},
                      "public_final_by_library": report["public_non_enveda180_Hplus"]["also_oldFT28345_train_raw_or_literal_excluded"]["by_library"],
                      "cached_official_clean_keys": report["cached_official_subset"]["after_official_exclusion_keys"],
                      "holdout400": {k: v for k, v in report["timstoof_holdout400"].items()
                                     if k not in ("source_spectra_all_views",)},
                      "seconds": report["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
