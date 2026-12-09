"""Prepare leak-free, scaffold-disjoint streaming training dataset for Spec2Mol-NP.

Combines:
1. Competition train.parquet (2.54M spectra, 277,566 structures)
2. MassBank spectra.parquet (139,744 spectra, 7,915 new structures beyond train)
3. External MoNA + GNPS spectra (545,148 spectra, 648 new structures beyond train)

Strict leakage controls:
- Uses casmi26-identity-disjoint-validation-folds/structures.parquet (RDKit 2026.03.3 scorer_key & fold_scaffold)
- Holds out ALL enveda-np-examples (250 structures) AND ALL fold_scaffold == 0 structures AND their Bemis-Murcko generic scaffolds across BOTH internal and external libraries!
- Streams spectra to flat memory-mapped binary files so peak RAM stays < 2.0 GB.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "training_code"))
from engine_v6_casmi import chem, fpnet  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "spec2mol_data"
BITS_PATH = ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy"
ELEMS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]

ADDUCT_MAP = {
    "[M+H]+": "[M+H]+",
    "M+H": "[M+H]+",
    "[M-H]-": "[M-H]-",
    "M-H": "[M-H]-",
    "[M+Na]+": "[M+Na]+",
    "M+Na": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "M+K": "[M+K]+",
    "[M+NH4]+": "[M+NH4]+",
    "M+NH4": "[M+NH4]+",
    "[M+Cl]-": "[M+Cl]-",
    "M+Cl": "[M+Cl]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+CH2O2-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-2H2O+H]+",
    "[M-H2O-H]-": "[M-H2O-H]-",
}


def _norm_adduct(ad: str, mode: int) -> str:
    s = str(ad or "").strip()
    if s in ADDUCT_MAP:
        return ADDUCT_MAP[s]
    if s in chem.ADDUCT_IX:
        return s
    return "[M+H]+" if mode > 0 else "[M-H]-"


def _parse_ce(val) -> tuple[float, float, int]:
    if val is None:
        return 0.0, 0.0, 1
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return (v, 1.0, 1) if np.isfinite(v) else (0.0, 0.0, 1)
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.atleast_1d(np.asarray(val, dtype=np.float64)).ravel()
        arr = arr[np.isfinite(arr)]
        if len(arr):
            return float(arr.mean()), 1.0, max(1, len(arr))
        return 0.0, 0.0, 1
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return 0.0, 0.0, 1
    nums = []
    for tok in s.replace(",", " ").replace(";", " ").split():
        try:
            v = float(tok.rstrip("eEvV"))
            if np.isfinite(v):
                nums.append(v)
        except Exception:
            pass
    if nums:
        return float(np.mean(nums)), 1.0, len(nums)
    return 0.0, 0.0, 1


def _fp_worker(args):
    smiles_list, bits = args
    n = len(smiles_list)
    nbytes = (len(bits) + 7) // 8
    out_fp = np.zeros((n, nbytes), dtype=np.uint8)
    out_el = np.zeros((n, len(ELEMS)), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        raw = chem.raw_fingerprint(s)
        if raw is None:
            continue
        out_fp[i] = np.packbits(raw[bits])
        f = rdMolDescriptors.CalcMolFormula(mol)
        c = chem.parse_formula(f)
        if c:
            for j, e in enumerate(ELEMS):
                out_el[i, j] = math.log1p(c.get(e, 0))
        valid[i] = True
    return out_fp, out_el, valid


def _ext_struct_worker(smiles_list):
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(None)
            continue
        try:
            Chem.RemoveStereochemistry(m)
            cm = taut.Canonicalize(m)
            ik = Chem.MolToInchiKey(cm)
            if not ik or len(ik) < 14:
                out.append(None)
                continue
            sc = MurckoScaffold.GetScaffoldForMol(cm)
            gen_sc = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc))
            form = rdMolDescriptors.CalcMolFormula(cm)
            mass = float(Descriptors.ExactMolWt(cm))
            can = Chem.MolToSmiles(cm)
            out.append((ik[:14], can, form, mass, gen_sc))
        except Exception:
            out.append(None)
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bits = np.load(BITS_PATH)
    print(f"Loaded fp_bits: {len(bits)} bits", flush=True)

    # 1. Load identity/scaffold folds for competition train structures
    folds = pd.read_parquet(
        ROOT / "artifacts" / "ref_datasets" / "dmitriigluzdov_benchmark" / "casmi26-identity-disjoint-validation-folds" / "structures.parquet"
    )
    folds["is_np"] = folds["libs"].astype(str).str.contains("enveda-np-examples", regex=False)
    # Generic scaffold for holdout check
    hold_keys = set(folds.loc[folds["is_np"] | (folds["fold_scaffold"] == 0), "scorer_key"].astype(str))
    hold_keys |= set(folds.loc[folds["is_np"] | (folds["fold_scaffold"] == 0), "inchikey14"].astype(str))
    hold_scaffs = set(folds.loc[folds["is_np"] | (folds["fold_scaffold"] == 0), "scaffold"].astype(str)) - {""}

    # Canonical train structures grouped by scorer_key
    tr_dedup = folds.drop_duplicates("scorer_key").reset_index(drop=True)
    ik14_to_sk = dict(zip(folds["inchikey14"].astype(str), folds["scorer_key"].astype(str)))

    struct_rows = {}
    for r in tr_dedup.itertuples():
        sk = str(r.scorer_key)
        is_hold = (sk in hold_keys) or (str(r.scaffold) in hold_scaffs) or bool(r.is_np) or (int(r.fold_scaffold) == 0)
        struct_rows[sk] = {
            "scorer_key": sk,
            "smiles": str(r.smiles),
            "formula": str(r.formula),
            "mass": float(r.mono_mass),
            "scaffold": str(r.scaffold),
            "is_np_example": bool(r.is_np),
            "is_holdout": bool(is_hold),
            "in_train": True,
        }
    print(f"Base competition structures: {len(struct_rows):,} (holdout: {sum(v['is_holdout'] for v in struct_rows.values()):,})", flush=True)

    # 2. Collect unique external SMILES from MassBank + External MoNA/GNPS not already known
    ext_cache_path = OUT_DIR / "ext_struct_cache.json"
    if ext_cache_path.exists():
        ext_cache = json.loads(ext_cache_path.read_text(encoding="utf-8"))
        ext_smi_to_sk = ext_cache["ext_smi_to_sk"]
        for sk, rec in ext_cache["new_structs"].items():
            if sk not in struct_rows:
                struct_rows[sk] = rec
        print(f"Loaded cached external resolution ({len(ext_smi_to_sk):,} mappings)", flush=True)
    else:
        ext_smiles = set()
        mb = pq.read_table(ROOT / "artifacts" / "ref_datasets" / "massbank" / "spectra.parquet", columns=["smiles", "precursor_mz"]).to_pandas()
        mb = mb[np.isfinite(mb["precursor_mz"]) & (mb["precursor_mz"] > 50.0)]
        ext_smiles.update(mb["smiles"].dropna().astype(str).tolist())
        del mb

        ext_pf_tmp = pq.ParquetFile(ROOT / "artifacts" / "external" / "external_spectra.parquet")
        for b in ext_pf_tmp.iter_batches(batch_size=100000, columns=["canonical_smiles", "precursor_mz"]):
            df = b.to_pandas()
            df = df[np.isfinite(df["precursor_mz"]) & (df["precursor_mz"] > 50.0)]
            ext_smiles.update(df["canonical_smiles"].dropna().astype(str).tolist())

        ext_smiles_list = sorted(ext_smiles)
        print(f"Resolving {len(ext_smiles_list):,} unique external SMILES...", flush=True)
        n_workers = min(8, os.cpu_count() or 4)
        chunk_sz = (len(ext_smiles_list) + n_workers - 1) // n_workers
        chunks = [ext_smiles_list[i:i + chunk_sz] for i in range(0, len(ext_smiles_list), chunk_sz)]
        ext_smi_to_sk = {}
        new_structs = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for smi_chunk, res_chunk in zip(chunks, ex.map(_ext_struct_worker, chunks)):
                for raw_smi, parsed in zip(smi_chunk, res_chunk):
                    if parsed is None:
                        continue
                    sk, can, form, mass, gen_sc = parsed
                    if not (50.0 <= mass <= 1500.0):
                        continue
                    ext_smi_to_sk[raw_smi] = sk
                    if sk not in struct_rows:
                        is_hold = (sk in hold_keys) or (gen_sc in hold_scaffs and gen_sc != "")
                        rec = {
                            "scorer_key": sk,
                            "smiles": can,
                            "formula": form,
                            "mass": mass,
                            "scaffold": gen_sc,
                            "is_np_example": False,
                            "is_holdout": bool(is_hold),
                            "in_train": False,
                        }
                        struct_rows[sk] = rec
                        new_structs[sk] = rec
        ext_cache_path.write_text(json.dumps({"ext_smi_to_sk": ext_smi_to_sk, "new_structs": new_structs}), encoding="utf-8")
    ext_pf = pq.ParquetFile(ROOT / "artifacts" / "external" / "external_spectra.parquet")
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Total unique structures (train + MassBank + MoNA/GNPS): {len(struct_rows):,} ({time.time()-t0:.1f}s)", flush=True)

    # Sort structures by mass (for +-10ppm mass-window negative sampling!)
    st_df = pd.DataFrame(list(struct_rows.values()))
    st_df = st_df.sort_values("mass", kind="mergesort").reset_index(drop=True)
    st_df["mol_id"] = np.arange(len(st_df), dtype=np.int32)
    sk_to_mid = dict(zip(st_df["scorer_key"], st_df["mol_id"]))

    # 3. Compute 10,226-bit packed FPs + element vectors in parallel
    print(f"Computing 10,226-bit FPs for {len(st_df):,} structures...", flush=True)
    all_smis = st_df["smiles"].tolist()
    n_s = len(all_smis)
    nbytes = (len(bits) + 7) // 8
    fp_arr = np.zeros((n_s, nbytes), dtype=np.uint8)
    el_arr = np.zeros((n_s, len(ELEMS)), dtype=np.float32)
    valid_arr = np.zeros(n_s, dtype=bool)
    chunk_sz = (n_s + n_workers - 1) // n_workers
    fp_chunks = [(all_smis[i:i + chunk_sz], bits) for i in range(0, n_s, chunk_sz)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        off = 0
        for c_fp, c_el, c_ok in ex.map(_fp_worker, fp_chunks):
            m = len(c_ok)
            fp_arr[off:off + m] = c_fp
            el_arr[off:off + m] = c_el
            valid_arr[off:off + m] = c_ok
            off += m
            if off % 70000 < chunk_sz or off == n_s:
                print(f"  FP {off:,}/{n_s:,} ({time.time()-t0:.1f}s)", flush=True)

    st_df["fp_valid"] = valid_arr
    st_df.to_parquet(OUT_DIR / "structs.parquet", index=False)
    np.save(OUT_DIR / "struct_fp10k.npy", fp_arr)
    np.save(OUT_DIR / "struct_elem.npy", el_arr)
    del fp_arr, el_arr

    # 4. Stream spectra to flat binary files
    print("Streaming spectra to spec_mz.bin / spec_it.bin...", flush=True)
    mz_f = open(OUT_DIR / "spec_mz.bin", "wb")
    it_f = open(OUT_DIR / "spec_it.bin", "wb")
    offs = [0]
    cur_off = 0
    meta_rows = []
    seen_spec = set()

    is_hold_arr = st_df["is_holdout"].values
    valid_mol_arr = st_df["fp_valid"].values

    def _emit_spec(mol_id: int, mz_raw, it_raw, prec: float, adduct_s: str, mode: int, ce_raw, src_id: int):
        nonlocal cur_off
        if mol_id < 0 or not valid_mol_arr[mol_id]:
            return
        if not np.isfinite(prec) or prec <= 50.0:
            return
        pm, pi = fpnet.prep_peaks(mz_raw, it_raw, prec, max_peaks=120, floor=1e-3)
        if len(pm) < 3:
            return
        ad = _norm_adduct(adduct_s, mode)
        ad_ix = chem.adduct_index(ad)
        ce_val, ce_kn, ce_n = _parse_ce(ce_raw)
        # Lightweight dedup per (mol_id, mode, prec_round, npeaks, top_mz)
        sig = (mol_id, mode, round(prec, 2), len(pm), round(float(pm[np.argmax(pi)]), 2))
        if src_id > 0 and sig in seen_spec:
            return
        seen_spec.add(sig)
        pm.astype(np.float32).tofile(mz_f)
        pi.astype(np.float32).tofile(it_f)
        cur_off += len(pm)
        offs.append(cur_off)
        meta_rows.append((
            mol_id, ad_ix, mode, float(prec), float(ce_val), float(ce_kn),
            min(int(ce_n), 8), src_id, bool(is_hold_arr[mol_id])
        ))

    # Source 0: Competition train.parquet
    pf = pq.ParquetFile(ROOT / "dataset" / "train.parquet")
    t_cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=t_cols).to_pandas()
        for r in df.itertuples(index=False):
            sk = ik14_to_sk.get(str(r.inchikey14))
            if sk is None:
                continue
            mid = sk_to_mid.get(sk, -1)
            md = 1 if "pos" in str(r.ionization_mode).lower() else -1
            _emit_spec(mid, r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), str(r.adduct), md, r.collision_energy_ev, 0)
        if (rg + 1) % 5 == 0 or rg + 1 == pf.num_row_groups:
            print(f"  train rg {rg+1}/{pf.num_row_groups}: {len(meta_rows):,} spectra ({time.time()-t0:.1f}s)", flush=True)

    # Source 1: MassBank
    mb_df = pq.read_table(
        ROOT / "artifacts" / "ref_datasets" / "massbank" / "spectra.parquet",
        columns=["smiles", "adduct", "ion_mode", "precursor_mz", "collision_energy", "mzs", "intensities"],
    ).to_pandas()
    for r in mb_df.itertuples(index=False):
        sk = ext_smi_to_sk.get(str(r.smiles))
        if sk is None:
            continue
        mid = sk_to_mid.get(sk, -1)
        md = 1 if "pos" in str(r.ion_mode).lower() else -1
        _emit_spec(mid, r.mzs, r.intensities, float(r.precursor_mz), str(r.adduct), md, r.collision_energy, 1)
    del mb_df
    print(f"  + MassBank -> {len(meta_rows):,} spectra ({time.time()-t0:.1f}s)", flush=True)

    # Source 2: External MoNA / GNPS
    for b in ext_pf.iter_batches(
        batch_size=100000,
        columns=["canonical_smiles", "precursor_type", "ion_mode", "precursor_mz", "collision_energy", "peaks_mz", "peaks_intensity"],
    ):
        df = b.to_pandas()
        for r in df.itertuples(index=False):
            sk = ext_smi_to_sk.get(str(r.canonical_smiles))
            if sk is None:
                continue
            mid = sk_to_mid.get(sk, -1)
            md = 1 if "pos" in str(r.ion_mode).lower() else -1
            _emit_spec(mid, r.peaks_mz, r.peaks_intensity, float(r.precursor_mz), str(r.precursor_type), md, r.collision_energy, 2)
    print(f"  + MoNA/GNPS -> {len(meta_rows):,} total spectra ({time.time()-t0:.1f}s)", flush=True)

    mz_f.close()
    it_f.close()
    np.save(OUT_DIR / "spec_off.npy", np.asarray(offs, dtype=np.int64))
    spec_df = pd.DataFrame(
        meta_rows,
        columns=["mol_id", "adduct_ix", "mode", "prec", "ce", "ce_known", "ce_n", "source_id", "is_holdout"],
    )
    spec_df.to_parquet(OUT_DIR / "spec_meta.parquet", index=False)

    summary = {
        "n_structs": int(len(st_df)),
        "n_valid_structs": int(valid_arr.sum()),
        "n_train_structs": int((~st_df["is_holdout"] & st_df["fp_valid"]).sum()),
        "n_holdout_structs": int(st_df["is_holdout"].sum()),
        "n_spectra": int(len(spec_df)),
        "n_train_spectra": int((~spec_df["is_holdout"]).sum()),
        "n_holdout_spectra": int(spec_df["is_holdout"].sum()),
        "by_source": spec_df["source_id"].value_counts().to_dict(),
        "total_peaks": int(cur_off),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
