"""Score DreamsFP D2, scorer_x1full, scorer_v2, scorer_v80, fpnet_fold0, spec2mol_np
across ALL unique full-pool slates in the frozen NP gate (1,836 tier rows / 36,445 unique SMILES).
Also exports NP prior lookups from dmitriigluzdov_np_table and popularity.
Run with venv_gpu\\Scripts\\python.exe.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "v4b" / "code"))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2"))

from casmi import chem as v4b_chem  # noqa: E402


def _fp_worker(args):
    smis, bits = args
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)
    gen2k = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    n = len(smis)
    n10_bytes = (len(bits) + 7) // 8
    fp10k = np.zeros((n, n10_bytes), dtype=np.uint8)
    fp2k = np.zeros((n, 256), dtype=np.uint8)
    ok10k = np.zeros(n, dtype=bool)
    ok2k = np.zeros(n, dtype=bool)

    for i, s in enumerate(smis):
        rf = v4b_chem.raw_fingerprint(s)
        if rf is not None:
            fp10k[i] = np.packbits(rf[bits].astype(np.uint8))
            ok10k[i] = True
        m = Chem.MolFromSmiles(s)
        if m is not None:
            try:
                Chem.RemoveStereochemistry(m)
                m = taut.Canonicalize(m)
                fp2k[i] = np.packbits(gen2k.GetFingerprintAsNumPy(m).astype(np.uint8))
                ok2k[i] = True
            except Exception:
                pass
    return fp10k, ok10k, fp2k, ok2k


def main():
    t0 = time.time()

    rows = json.loads((ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    specs_raw = json.loads((ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_text(encoding="utf-8"))["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}

    slates_by_uid = {}
    key_by_uid = {}
    uid_by_mid = {}
    token_to_uid = {}
    all_smis = set()
    all_keys = set()
    for r in rows:
        qk = r["mid"].rsplit("_", 1)[0]
        tok = (qk, tuple(r["ordered_smiles"]))
        if tok not in token_to_uid:
            uid = f"u{len(token_to_uid)}"
            token_to_uid[tok] = uid
            slates_by_uid[uid] = list(r["ordered_smiles"])
            key_by_uid[uid] = qk
            all_smis.update(r["ordered_smiles"])
        uid_by_mid[r["mid"]] = token_to_uid[tok]
        all_keys.update(r["ordered_official_keys"])

    uniq_smis = sorted(all_smis)
    smi2i = {s: i for i, s in enumerate(uniq_smis)}
    print(f"Rows: {len(rows)}, unique full slates: {len(slates_by_uid)}, unique SMILES: {len(uniq_smis)}", flush=True)

    bits = np.load(ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    n_u = len(uniq_smis)
    n10_bits = len(bits)
    n10_bytes = (n10_bits + 7) // 8
    fp10k = np.zeros((n_u, n10_bytes), dtype=np.uint8)
    fp2k = np.zeros((n_u, 256), dtype=np.uint8)
    ok10k = np.zeros(n_u, dtype=bool)
    ok2k = np.zeros(n_u, dtype=bool)

    fp_cache = ROOT / "artifacts/scratch/np_fp36k_cache.npz"
    if fp_cache.is_file():
        d_fp = np.load(fp_cache)
        if len(d_fp["fp10k"]) == n_u:
            fp10k, ok10k, fp2k, ok2k = d_fp["fp10k"], d_fp["ok10k"], d_fp["fp2k"], d_fp["ok2k"]
            print(f"Loaded FP cache for {n_u} SMILES", flush=True)
        else:
            fp_cache = None
    if not (fp_cache and fp_cache.is_file()):
        print(f"Building FPs single-process for {n_u} SMILES...", flush=True)
        for st in range(0, n_u, 5000):
            c10, cok10, c2, cok2 = _fp_worker((uniq_smis[st:st + 5000], bits))
            m = len(c10)
            fp10k[st:st + m] = c10
            ok10k[st:st + m] = cok10
            fp2k[st:st + m] = c2
            ok2k[st:st + m] = cok2
            print(f"  FPs {min(st + m, n_u)}/{n_u} ({time.time()-t0:.1f}s)", flush=True)
        np.savez(ROOT / "artifacts/scratch/np_fp36k_cache.npz", fp10k=fp10k, ok10k=ok10k, fp2k=fp2k, ok2k=ok2k)
        print(f"Built FPs for {n_u} SMILES in {time.time()-t0:.1f}s (ok10k={ok10k.sum()}, ok2k={ok2k.sum()})", flush=True)

    def _unpack10(idxs):
        return np.unpackbits(fp10k[idxs], axis=1)[:, :n10_bits].astype(np.float32)

    def _unpack2(idxs):
        return np.unpackbits(fp2k[idxs], axis=1)[:, :2048].astype(np.float32)

    fsum10 = np.zeros(n_u, dtype=np.float64)
    for st in range(0, n_u, 4096):
        fsum10[st:st + 4096] = _unpack10(slice(st, st + 4096)).sum(axis=1)
    fnorm10 = np.sqrt(np.maximum(1.0, fsum10))

    import torch
    from casmi import fpnet as v4b_fpnet, spectra as v4b_spmod
    import spec2mol_runtime as dreams_rt
    sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "scorer_x1full"))
    import features as kit_feat
    from model import SpectrumCandidateModel
    from spec2mol_np import Spec2MolNP

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)

    # Build FPNet-style inputs per query key
    uniq_qkeys = sorted(set(key_by_uid.values()))
    items_s, map_s, items_m, map_m = [], [], [], []
    for qk in uniq_qkeys:
        sps = spectra[qk][:16]
        for sp in sps:
            pm, pi = v4b_fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(
                mz=pm, it=pi, prec=float(sp["precursor_mz"]),
                adduct_ix=v4b_chem.adduct_index(ad), ce=0.0, ce_known=0.0, n_merged=1, mode=md,
            ))
            map_s.append(qk)
        for md in (1.0, -1.0):
            grp = [x for x in sps if (1.0 if x["adduct"].endswith("+") else -1.0) == md]
            if not grp:
                continue
            mm, ii = v4b_spmod.merge_spectra([(x["mz"], x["intensity"]) for x in grp])
            prec = float(np.median([x["precursor_mz"] for x in grp]))
            pm, pi = v4b_fpnet.prep_peaks(mm, ii, prec)
            ads = [x["adduct"] for x in grp]
            ad = max(ads, key=ads.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=v4b_chem.adduct_index(ad),
                ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=md,
            ))
            map_m.append(qk)

    def _run_fp_model(forward_fn):
        with torch.inference_mode():
            sz = np.concatenate([forward_fn(items_s[st:st + 64]) for st in range(0, len(items_s), 64)], 0)
            mz = np.concatenate([forward_fn(items_m[st:st + 64]) for st in range(0, len(items_m), 64)], 0)
        by_s, by_m = collections.defaultdict(list), collections.defaultdict(list)
        for k, v in zip(map_s, sz):
            by_s[k].append(v)
        for k, v in zip(map_m, mz):
            by_m[k].append(v)
        return {k: 0.5 * (np.mean(by_s[k], axis=0) + np.mean(by_m[k], axis=0)) for k in by_s}

    def _score_fp_tancos(z_by_qk):
        out = {}
        for uid, ss in slates_by_uid.items():
            if not ss:
                out[uid] = np.zeros(0, dtype=np.float32)
                continue
            z64 = z_by_qk[key_by_uid[uid]].astype(np.float64)
            idxs = np.asarray([smi2i[s] for s in ss], dtype=np.int64)
            F = _unpack10(idxs).astype(np.float64)
            ok = ok10k[idxs]
            p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
            p2 = float((p * p).sum())
            fp_dot = F @ p
            dot = F @ z64
            tan = fp_dot / np.maximum(1e-9, fsum10[idxs] + p2 - fp_dot)
            cos = dot / fnorm10[idxs]
            tan[~ok] = np.nan
            cos[~ok] = np.nan
            # Store raw 0.5*z(tan)+0.5*z(cos) on full slate? Better store tan and cos separately so top25 vs full-pool z-scoring is exact!
            out[uid] = (tan.astype(np.float32), cos.astype(np.float32))
        return out

    scores_by_model = {}

    # 1. DreamsFP D2
    t1 = time.time()
    d2_m = dreams_rt.load_dreams_fp_safe(ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt", device=device)
    d2_z = _run_fp_model(lambda batch: d2_m(*v4b_fpnet.collate(batch, device))[0].float().cpu().numpy())
    del d2_m
    torch.cuda.empty_cache()
    scores_by_model["dreamsfp_d2"] = _score_fp_tancos(d2_z)
    print(f"dreamsfp_d2 done in {time.time()-t1:.1f}s", flush=True)

    # 2. fpnet_fold0
    t1 = time.time()
    f0_bank = v4b_fpnet.ModelBank([str(ROOT / "artifacts/external_models/fold_safe_fpnet/fpnet_fold0.pt")], device=device)
    f0_z = _run_fp_model(lambda batch: f0_bank.logits_el(batch, bs=64)[0])
    del f0_bank
    torch.cuda.empty_cache()
    scores_by_model["fpnet_fold0"] = _score_fp_tancos(f0_z)
    print(f"fpnet_fold0 done in {time.time()-t1:.1f}s", flush=True)

    # 3. Spec2Mol-NP (fp + contrastive)
    t1 = time.time()
    ck_s2m = torch.load(ROOT / "artifacts/spec2mol_np/best.pt", map_location="cpu", weights_only=False)
    cfg_s2m = ck_s2m.get("cfg", {"nbits": 10226, "d": 320, "layers": 6, "heads": 8, "embed_dim": 256})
    s2m_m = Spec2MolNP(**cfg_s2m).to(device).eval()
    s2m_m.load_state_dict(ck_s2m["model"])

    with torch.inference_mode():
        def _s2m_batch(batch):
            inp = v4b_fpnet.collate(batch, device)
            fl, zsp, _ = s2m_m.encode_spectra(*inp)
            return fl.float().cpu().numpy(), zsp.float().cpu().numpy()

        sz_l, sz_z = [], []
        for st in range(0, len(items_s), 64):
            a, b = _s2m_batch(items_s[st:st + 64])
            sz_l.append(a); sz_z.append(b)
        mz_l, mz_z = [], []
        for st in range(0, len(items_m), 64):
            a, b = _s2m_batch(items_m[st:st + 64])
            mz_l.append(a); mz_z.append(b)
        sz_l, sz_z = np.concatenate(sz_l, 0), np.concatenate(sz_z, 0)
        mz_l, mz_z = np.concatenate(mz_l, 0), np.concatenate(mz_z, 0)

        by_sl, by_sz, by_ml, by_mz = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        for k, a, b in zip(map_s, sz_l, sz_z):
            by_sl[k].append(a); by_sz[k].append(b)
        for k, a, b in zip(map_m, mz_l, mz_z):
            by_ml[k].append(a); by_mz[k].append(b)
        s2m_fp = {k: 0.5 * (np.mean(by_sl[k], axis=0) + np.mean(by_ml[k], axis=0)) for k in by_sl}
        s2m_zv = {}
        for k in by_sz:
            zv = 0.5 * (np.mean(by_sz[k], axis=0) + np.mean(by_mz[k], axis=0))
            s2m_zv[k] = zv / max(1e-8, float(np.linalg.norm(zv)))

        m_embs = []
        for st in range(0, n_u, 2048):
            Ft = torch.as_tensor(_unpack10(slice(st, st + 2048)), device=device)
            m_embs.append(s2m_m.encode_molecules(Ft).float().cpu().numpy())
        M_S2M = np.concatenate(m_embs, 0)
    del s2m_m
    torch.cuda.empty_cache()

    s2m_fp_scores = {}
    s2m_ct_scores = {}
    for uid, ss in slates_by_uid.items():
        if not ss:
            s2m_fp_scores[uid] = np.zeros(0, dtype=np.float32)
            s2m_ct_scores[uid] = np.zeros(0, dtype=np.float32)
            continue
        idxs = np.asarray([smi2i[s] for s in ss], dtype=np.int64)
        ok = ok10k[idxs]
        sc_fp = (_unpack10(idxs).astype(np.float64) @ s2m_fp[key_by_uid[uid]].astype(np.float64))
        sc_ct = (M_S2M[idxs].astype(np.float64) @ s2m_zv[key_by_uid[uid]].astype(np.float64))
        sc_fp[~ok] = np.nan
        sc_ct[~ok] = np.nan
        s2m_fp_scores[uid] = sc_fp.astype(np.float32)
        s2m_ct_scores[uid] = sc_ct.astype(np.float32)
    scores_by_model["spec2mol_fp"] = s2m_fp_scores
    scores_by_model["spec2mol_ct"] = s2m_ct_scores
    print(f"spec2mol_np done in {time.time()-t1:.1f}s", flush=True)

    # 4. SpectrumCandidateModel scorers: x1full, v2, v80
    kit_bundles = {
        "scorer_x1full": ROOT / "artifacts/ref_datasets/scorer_x1full",
        "scorer_v2": ROOT / "artifacts/ref_datasets/scorer_v2",
        "scorer_v80": ROOT / "artifacts/v117_out/ours_bundle",
    }
    for bname, bdir in kit_bundles.items():
        t1 = time.time()
        cfg_p = bdir / "config_used.json"
        if not cfg_p.exists():
            cfg_p = bdir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        model = SpectrumCandidateModel(cfg).to(device)
        ck = torch.load(bdir / "final_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        vecs = {}
        with torch.inference_mode():
            for qk in uniq_qkeys:
                recs = []
                for sp in spectra[qk]:
                    try:
                        pk, n = kit_feat.peaks(sp["mz"], sp["intensity"], sp["precursor_mz"], cfg["max_peaks"])
                        if n < cfg["min_peaks"]:
                            continue
                        ad = sp["adduct"]
                        mode_s = "positive" if ad.endswith("+") else "negative"
                        m, a = kit_feat.metadata(sp["precursor_mz"], ad, mode_s, [])
                        recs.append((pk, n, m, a))
                    except Exception:
                        continue
                if recs:
                    T = [torch.as_tensor(np.array([r[j] for r in recs]), device=device) for j in range(4)]
                    zq, pq = model.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())
                    vecs[qk] = (zq.mean(0).cpu().numpy(), pq.mean(0).cpu().numpy())

            m_embs = []
            for st in range(0, n_u, 2048):
                Ft = torch.as_tensor(_unpack2(slice(st, st + 2048)), device=device)
                m_embs.append(model.encode_molecules(Ft).cpu().numpy())
            M_EMB = np.concatenate(m_embs, 0)

        temp = float(cfg["temperature"])
        fp_w = float(cfg["fp_score_weight"])
        nb = float(cfg["fp_bits"])
        out_b = {}
        for uid, ss in slates_by_uid.items():
            if not ss:
                out_b[uid] = np.zeros(0, dtype=np.float32)
                continue
            vp = vecs.get(key_by_uid[uid])
            if vp is None:
                out_b[uid] = np.full(len(ss), np.nan, dtype=np.float32)
                continue
            zq, pq = vp
            idxs = np.asarray([smi2i[s] for s in ss], dtype=np.int64)
            ok = ok2k[idxs]
            sc = (M_EMB[idxs] @ zq) / temp + fp_w * (_unpack2(idxs) @ pq) / nb
            sc = sc.astype(np.float32)
            sc[~ok] = np.nan
            out_b[uid] = sc
        scores_by_model[bname] = out_b
        del model
        torch.cuda.empty_cache()
        print(f"{bname} done in {time.time()-t1:.1f}s (vecs={len(vecs)}/{len(uniq_qkeys)})", flush=True)

    # 5. Prior lookups (np_table & popularity) keyed by official_key14
    np_df = pd.read_parquet(
        ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet",
        columns=["scorer_key", "in_lotus", "in_npatlas", "n_organisms", "n_references", "pubchem_substances", "pubmed_articles", "patents"],
    )
    np_df = np_df[np_df["scorer_key"].isin(all_keys)].drop_duplicates("scorer_key")
    def _safe_int(v):
        return 0 if pd.isna(v) else int(v)

    np_prior = {}
    for r in np_df.itertuples():
        np_prior[str(r.scorer_key)] = {
            "in_lotus": _safe_int(r.in_lotus),
            "in_npatlas": _safe_int(r.in_npatlas),
            "n_organisms": _safe_int(r.n_organisms),
            "n_references": _safe_int(r.n_references),
            "pubchem_substances": _safe_int(r.pubchem_substances),
            "pubmed_articles": _safe_int(r.pubmed_articles),
        }

    pop_df = pd.read_csv(
        ROOT / "artifacts/ref_datasets/popularity/pool_popularity.csv",
        usecols=["inchikey14", "pop", "np_coconut", "np_lotus", "np_npatlas"],
    )
    pop_df = pop_df[pop_df["inchikey14"].isin(all_keys)].drop_duplicates("inchikey14")
    pop_prior = {str(r.inchikey14): (0.0 if pd.isna(r.pop) else float(r.pop)) for r in pop_df.itertuples()}

    out_path = ROOT / "artifacts/scratch/np_extra_scores_20261214.pkl"
    with out_path.open("wb") as f:
        pickle.dump({
            "uid_by_mid": uid_by_mid,
            "slates_by_uid": slates_by_uid,
            "key_by_uid": key_by_uid,
            "scores_by_model": scores_by_model,
            "np_prior": np_prior,
            "pop_prior": pop_prior,
        }, f)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
