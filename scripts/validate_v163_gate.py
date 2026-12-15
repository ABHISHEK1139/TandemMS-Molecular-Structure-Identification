"""Validate v163 (C2a direct_swap + 13-arch w/ SSL DreamsFP D2 w_d2=0.15, alpha_jn=0.65, w_log=0.45) on frozen NP tiers."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "v4b" / "code"))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2"))

from casmi import chem, fpnet, spectra as spmod  # noqa: E402
import spec2mol_runtime as rt  # noqa: E402

from scripts.evaluate_iter17_np import COVERED, TIERS, challenger  # noqa: E402
from scripts.evaluate_iter17_swap import swap  # noqa: E402
from scripts.evaluate_iter17_tail import EIGHT, FOUR  # noqa: E402
from scripts.evaluate_mist_np_pair import paired  # noqa: E402
from scripts.score_iter17_np import ASSETS, KIT_SHA, ROWS_SHA, SPEC_SHA, checked, digest, inputs  # noqa: E402


def z(x):
    a = np.asarray(x, dtype=float)
    fin = np.isfinite(a)
    out = np.zeros(len(a))
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def compute_d2_uid_scores(slates_by_uid: dict, key_by_uid: dict, spectra: dict, device: str) -> dict[str, np.ndarray]:
    uniq_smis = sorted({s for ss in slates_by_uid.values() for s in ss})
    smi2i = {s: i for i, s in enumerate(uniq_smis)}
    bits = np.load(ROOT / "artifacts/ref_datasets/v2_pool/fp_bits.npy")
    cache_fp = ROOT / "artifacts/cache/np1097_fp_cache.npz"
    if cache_fp.is_file():
        d_c = np.load(cache_fp)
        fp_mat, fp_ok = d_c["fp_mat"], d_c["fp_ok"]
        if len(fp_mat) != len(uniq_smis):
            cache_fp = None
    if not (cache_fp and cache_fp.is_file()):
        fp_mat = np.zeros((len(uniq_smis), len(bits)), dtype=np.float32)
        fp_ok = np.zeros(len(uniq_smis), dtype=bool)
        for i, s in enumerate(uniq_smis):
            rf = chem.raw_fingerprint(s)
            if rf is not None:
                fp_mat[i] = rf[bits].astype(np.float32)
                fp_ok[i] = True
    fsum = fp_mat.sum(axis=1).astype(np.float64)
    fnorm = np.sqrt(np.maximum(1.0, fsum))

    d2_m = rt.load_dreams_fp_safe(ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt", device=device)
    uniq_qkeys = sorted(set(key_by_uid.values()))
    items_s, map_s, items_m, map_m = [], [], [], []
    for qk in uniq_qkeys:
        sps = spectra[qk][:16]
        for sp in sps:
            pm, pi = fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(mz=pm, it=pi, prec=float(sp["precursor_mz"]), adduct_ix=chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=1, mode=md))
            map_s.append(qk)
        for md in (1.0, -1.0):
            grp = [x for x in sps if (1.0 if x["adduct"].endswith("+") else -1.0) == md]
            if not grp:
                continue
            mm, ii = spmod.merge_spectra([(x["mz"], x["intensity"]) for x in grp])
            prec = float(np.median([x["precursor_mz"] for x in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ads = [x["adduct"] for x in grp]
            ad = max(ads, key=ads.count)
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=md))
            map_m.append(qk)

    with torch.inference_mode():
        sz = np.concatenate([d2_m(*fpnet.collate(items_s[st:st+64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_s), 64)], 0)
        mz = np.concatenate([d2_m(*fpnet.collate(items_m[st:st+64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_m), 64)], 0)
    by_s, by_m = {}, {}
    for k, v in zip(map_s, sz):
        by_s.setdefault(k, []).append(v)
    for k, v in zip(map_m, mz):
        by_m.setdefault(k, []).append(v)
    d2_z = {k: 0.5 * (np.mean(by_s[k], axis=0) + np.mean(by_m[k], axis=0)) for k in by_s}
    del d2_m
    torch.cuda.empty_cache()

    out = {}
    for uid, ss in slates_by_uid.items():
        z64 = d2_z[key_by_uid[uid]].astype(np.float64)
        idxs = np.asarray([smi2i[s] for s in ss], np.int64)
        F = fp_mat[idxs].astype(np.float64)
        ok = fp_ok[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fp_dot = F @ p
        dot = F @ z64
        tan = fp_dot / np.maximum(1e-9, fsum[idxs] + p2 - fp_dot)
        cos = dot / fnorm[idxs]
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        out[uid] = z(0.5 * z(tan) + 0.5 * z(cos))
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, spectra = inputs()
    tail_res = json.loads((ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    four_orig = checked(ASSETS / "scores.json", "bc8a2fd9775f68e827c1527c6156b3b7a8a491611d3e9a6a3b860943613cc3b4")
    four_ext = checked(ASSETS / "tail_extension.json", "845caed5fa8c4b6b4438ed859ebba1c7ffcf06f382ad4e59be1113543bf73927")
    ov = json.loads((ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    slates_by_uid, key_by_uid = {}, {}
    for mid, uid in tail_res["mapping"].items():
        if uid not in slates_by_uid:
            r = next(rr for rr in rows if rr["mid"] == mid)
            slates_by_uid[uid] = r["ordered_smiles"][:25]
            key_by_uid[uid] = mid.rsplit("_", 1)[0]

    d2_scores = compute_d2_uid_scores(slates_by_uid, key_by_uid, spectra, dev)
    by_tier = {t: [r for r in rows if r["tier"] == t] for t in TIERS}

    def build_sig(alpha_jn: float, w_d2: float, rrf_alpha: float = 0.25):
        out = {}
        for uid, rec in tail_res["recorded"].items():
            ch = rec["channels"]
            mat = np.asarray([ch[m] for m in EIGHT], dtype=float)
            first_z = z((mat.T @ np.array(list(EIGHT.values()))).ravel())
            mid_ex = next(m for m, u in tail_res["mapping"].items() if u == uid)
            src = four_orig if mid_ex in four_orig["mapping"] else four_ext
            raw4 = src["scores"][src["mapping"][mid_ex]]
            norm4, w4 = [], []
            for wt, col in zip(FOUR, np.asarray(raw4, float).T):
                fin = np.isfinite(col)
                if fin.sum() >= 2 and col[fin].std() >= 1e-9:
                    zc = np.zeros_like(col)
                    zc[fin] = (col[fin] - col[fin].mean()) / col[fin].std()
                    norm4.append(zc); w4.append(wt)
            sec_z = z(np.average(norm4, weights=w4, axis=0)) if w4 else first_z
            lin_12 = z((1.0 - alpha_jn) * first_z + alpha_jn * sec_z)
            lin = z((1.0 - w_d2) * lin_12 + w_d2 * d2_scores[uid]) if w_d2 > 0 else lin_12
            extra = [d2_scores[uid]] if w_d2 > 0 else []
            full_mat = np.vstack([mat] + ([norm4] if w4 else []) + ([np.asarray(extra)] if extra else []))
            ranks = (-full_mat).argsort(kind="stable", axis=1).argsort(axis=1)
            rrf_z = z((1.0 / (4.0 + ranks)).sum(axis=0))
            out[uid] = z((1.0 - rrf_alpha) * lin + rrf_alpha * rrf_z)
        return out

    def evaluate_arm(sig_map: dict, r1_mode: str, w_log: float) -> dict:
        tiers_out = {}
        for t in TIERS:
            cohort = by_tier[t]
            contenders = []
            for r in cohort:
                mid = r["mid"]
                if mid not in four_orig["mapping"]:
                    continue
                idx = four_orig["mapping"][mid]
                if not any(sp["adduct"] in COVERED for sp in spectra[mid.rsplit("_", 1)[0]]):
                    pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                    if pick is not None:
                        contenders.append((pick[0], pick[1], mid, pick[2]))
            contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
            chosen = {mid: ci for _, _, mid, ci in contenders[:15]}

            eval_rows = []
            for r in cohort:
                mid = r["mid"]
                keys = list(r["ordered_official_keys"])
                top = list(r["ordered_smiles"][:25])
                if mid in chosen:
                    ci = chosen[mid]
                    if r1_mode == "swap":
                        keys[:25] = swap(keys[:25], ci); top = swap(top, ci)
                    elif r1_mode == "move_to_front":
                        keys = [keys[ci], *keys[:ci], *keys[ci+1:]]
                        top = [top[ci], *top[:ci], *top[ci+1:]]
                if mid in tail_res["mapping"]:
                    uid = tail_res["mapping"][mid]
                    orig_top = r["ordered_smiles"][:25]
                    s2i = {s: ii for ii, s in enumerate(orig_top)}
                    sig_cur = np.asarray([sig_map[uid][s2i[s]] for s in top], float)
                    sc = w_log * sig_cur - np.log(np.arange(1, len(top) + 1))
                    new_ord = [0] + sorted(range(1, len(top)), key=lambda ii: -sc[ii])
                    keys[:len(top)] = [keys[ii] for ii in new_ord]
                truth = r["truth_official_key14"]
                rk = keys.index(truth) + 1 if truth in keys else -1
                eval_rows.append(dict(
                    mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk, changed=True, eligible=True,
                    stable=not r["raw_identity_changed"], absent=truth in absent_212,
                ))
            tiers_out[t] = {
                "all": paired(eval_rows),
                "identity_stable": paired([x for x in eval_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in eval_rows if x["absent"]]),
                "canopus_absent_stable_199": paired([x for x in eval_rows if x["absent"] and x["stable"]]),
            }
        return tiers_out

    v162_sig = build_sig(0.45, 0.0, 0.25)
    v163_sig = build_sig(0.65, 0.15, 0.25)
    v162_res = evaluate_arm(v162_sig, "move_to_front", 0.31)
    v163_res = evaluate_arm(v163_sig, "swap", 0.45)

    dc, d1 = v163_res["DC"], v163_res["D1"]
    gate_pass = all(
        dc[c]["delta_MRR@25"] > 0 and d1[c]["delta_MRR@25"] >= 0
        for c in ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")
    )
    beats_v162 = all(
        v163_res[t][c]["delta_MRR@25"] >= v162_res[t][c]["delta_MRR@25"]
        for t in ("DC", "D1", "D2")
        for c in ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199")
    )
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        experiment="v163_iter17_direct_swap_ssl_d2_calibrated",
        baseline="frozen 31 features / 12 rankers / 2 FPNet",
        baseline_sha256=ROWS_SHA,
        spectra_sha256=SPEC_SHA,
        d2_checkpoint_sha256=digest(ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt" if False else (ROOT / "artifacts/ref_datasets/dreamsfp_d2/dreamsfp_d2.pt").read_bytes()),
        changes=[
            "Cell 40 _c2_swap: true in-place Rank-1 <-> Challenger swap instead of move-to-front displacement.",
            "Cell 41 neon17: add SSL DreamsFP D2 (tan+cos, w_d2=0.15) as 13th orthogonal channel with alpha_jn=0.65, w_log=0.45, KEEP1=True.",
        ],
        limitations=[
            "Frozen local baseline (0.372394 DC) differs from live V66AG+STRAT stack (0.524).",
            "8 cosmorin + 4 jnliang training overlap with NP identities cannot be excluded; DreamsFP D2 SSL weights use GeMS spectra only (neg mode unseen).",
            "D2 spectra selection uses known precursor mass without collision_energy_ev.",
        ],
        local_gate_pass=gate_pass,
        beats_v162_across_all_12_slices=beats_v162,
        v162_control=v162_res,
        v163_variant=v163_res,
    )
    out_p = ROOT / "artifacts/validation/v163_d2_swap_gate_20261214.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {out_p} | local_gate_pass={gate_pass} beats_v162_all_12={beats_v162}")
    for t in TIERS:
        for c in ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199"):
            r2 = v162_res[t][c]
            r3 = v163_res[t][c]
            print(f"  {t:2s} {c:25s}: v162={r2['delta_MRR@25']:+.5f} -> v163={r3['delta_MRR@25']:+.5f} (diff={r3['delta_MRR@25']-r2['delta_MRR@25']:+.5f}, CI={r3['paired_bootstrap_95pct_delta_MRR@25']}, r1_dmg={r3['rank1_damage']})")


if __name__ == "__main__":
    main()
