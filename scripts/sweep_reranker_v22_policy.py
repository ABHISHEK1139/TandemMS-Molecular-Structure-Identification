"""Sweep fusion prior, lambda, and margin_gate for Reranker v2.2 on timsTOF holdout.

Matches validate_reranker_v22.py blinding and scoring 1:1, then evaluates
fusion priors (recip, rrf3, logrank), lambdas, and margin gates cleanly.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from src.data.mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder
from scripts.measure_timstoof_ordering import (
    blind_library,
    enable_local_fpnet,
    load_cached,
    load_kernel,
)


def make_fallback_graph() -> Data:
    x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
    x[0, 2] = 1.0
    return Data(x=x, edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, BOND_FDIM), dtype=torch.float32))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = load_kernel()
    CFG = K.CFG
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)

    holdout_dir = ROOT / "artifacts" / "timstoof_holdout"
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")
    recs = [json.loads(line) for line in (holdout_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    truth_by_mid = {r["key14"]: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(L, rep, rep_key, rep_nm, [r["key14"] for r in recs])

    bundle_path = ROOT / "artifacts" / "datasets" / "casmi26-reranker-v22" / "reranker_v22_bundle.pt"
    ckpt = torch.load(bundle_path, map_location=device, weights_only=False)
    spec_encoder = SpectrumEncoder(embed_dim=256).to(device).eval()
    spec_encoder.load_state_dict(ckpt["spec_encoder_state_dict"])
    mol_encoder = MoleculeGNN(embed_dim=256, hidden_dim=128, dropout=0.25).to(device).eval()
    mol_encoder.load_state_dict(ckpt["mol_encoder_state_dict"])
    reranker = CrossModalRerankerV2(embed_dim=256, hidden_dim=256, dropout=0.25).to(device).eval()
    reranker.load_state_dict(ckpt["reranker_state_dict"])

    q_df["nm"] = K.neutral_mass(q_df["precursor_mz"].values.astype(np.float64), q_df["adduct"].values)
    mols = list(q_df.groupby("molecule_id"))[:400]

    graph_cache: dict[str, Data] = {}
    query_results = []

    for mid, sub in mols:
        clean_key = mid.rsplit("_", 1)[0]
        rec = truth_by_mid.get(clean_key)
        if rec is None:
            continue
        tk = rec["key14"]
        nms = sub["nm"].values[np.isfinite(sub["nm"].values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        target_cal = target * (1.0 - CFG.PPM_OFFSET / 1e6)
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in analog_hits:
            i = pool.k2i.get(kk, -1)
            if i >= 0:
                ids.append(i)
                sims_l.append(ss)
        afp = pool.fps(np.array(ids)) if ids else None
        sims = np.array(sims_l, np.float32)

        cand = pool.window(target_cal, CFG.PPM_WIN)
        if not len(cand):
            cand = pool.window(target_cal, CFG.PPM_FALLBACK)
        if not len(cand):
            query_results.append({"tk": tk, "keys": [], "scores": np.array([]), "lib_max": 0.0})
            continue

        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        d_max = float(lv.max()) if len(lv) else 0.0
        mass_ch = -np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9) * 1e6 / 100.0 + K.source_prior(pool.sources[cand])
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        base_p = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        base_order = np.argsort(-base_p, kind="mergesort")
        ordered_cand_idx = cand[base_order]
        ordered_keys = [str(x) for x in pool.keys[ordered_cand_idx]]
        ordered_smis = [str(x) for x in pool.smiles[ordered_cand_idx]]

        r0 = sub.iloc[0]
        prec_mz = float(r0["precursor_mz"])
        ce_raw = r0.get("collision_energy_ev", 30.0)
        ce_val = float(np.mean(ce_raw)) if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0 else 30.0
        binned = spectrum_to_coarse_bins(np.asarray(r0["ms2_mzs"], dtype=np.float32), np.asarray(r0["ms2_normalized_intensities"], dtype=np.float32))
        ion_val = 1.0 if "pos" in str(r0["ionization_mode"]).lower() else -1.0
        meta = np.array([prec_mz / 1000.0, ion_val, ce_val / 100.0], dtype=np.float32)
        spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)
        with torch.no_grad():
            z_spec = spec_encoder(spec_t)

        top_k = min(25, len(ordered_smis))
        graphs, ev_list = [], []
        for c_idx, c_smi in enumerate(ordered_smis[:top_k]):
            if c_smi not in graph_cache:
                try:
                    g = smiles_to_graph(c_smi)
                    graph_cache[c_smi] = g if g is not None else make_fallback_graph()
                except Exception:
                    graph_cache[c_smi] = make_fallback_graph()
            graphs.append(graph_cache[c_smi])
            c_mass = float(pool.mass[ordered_cand_idx[c_idx]])
            ppm_err = abs(prec_mz - (c_mass + (1.007276 if ion_val > 0 else -1.007276))) / max(1.0, c_mass) * 1e6
            ev = np.zeros(10, dtype=np.float32)
            ev[3] = 0.60
            ev[6] = min(1.0, max(0.0, ppm_err / 20.0))
            ev[7] = 1.0 if ppm_err <= 20.0 else 0.5
            ev[8] = prec_mz / 1000.0
            ev[9] = 1.0 if (abs(c_mass - target_cal) / max(1.0, target_cal) * 1e6 <= 5.0) else 0.0
            ev_list.append(torch.from_numpy(ev))

        batched = Batch.from_data_list(graphs).to(device)
        morgans_t = torch.zeros((top_k, 1), dtype=torch.float32, device=device)
        ev_t = torch.stack(ev_list, dim=0).to(device)
        with torch.no_grad():
            z_mols = mol_encoder(batched)
            v22_scores = reranker(z_spec.expand(top_k, -1), z_mols, morgans_t, ev_t).cpu().numpy()

        query_results.append({"tk": tk, "keys": ordered_keys, "scores": v22_scores, "lib_max": d_max})

    base_ranks = [q["keys"].index(q["tk"]) + 1 if q["tk"] in q["keys"] else -1 for q in query_results]
    base_mrr = float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in base_ranks]))
    print(f"Scored {len(query_results)} queries in {time.time()-t0:.1f}s | Baseline MRR@25 = {base_mrr:.4f}", flush=True)

    arms = []
    for prior_mode in ("recip", "rrf3", "logrank"):
        for lam in [0.35, 0.50, 0.75, 1.00, 1.25]:
            for mg in [1.0, 0.5, 0.25, 0.0]:
                ranks, c1, c2 = [], [], []
                res_1, dmg_1 = 0, 0
                for q in query_results:
                    tk, keys, r_s = q["tk"], q["keys"], q["scores"]
                    if not keys:
                        ranks.append(-1)
                        continue
                    top_n = len(r_s)
                    if prior_mode == "recip":
                        b_s = np.array([1.0 / (i + 1) for i in range(top_n)], dtype=np.float32)
                    elif prior_mode == "rrf3":
                        b_s = np.array([1.0 / (i + 3) for i in range(top_n)], dtype=np.float32)
                    else:
                        b_s = np.array([1.0 / np.log2(i + 2) for i in range(top_n)], dtype=np.float32)
                    z_b = (b_s - float(np.mean(b_s))) / max(float(np.std(b_s)), 1e-6)
                    z_r = (r_s - float(np.mean(r_s))) / max(float(np.std(r_s)), 1e-6)
                    fused = z_b + lam * z_r
                    shield = q["lib_max"] >= 0.825
                    if shield:
                        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                    else:
                        best_c = int(np.argmax(fused))
                        if best_c != 0 and (fused[best_c] - fused[0] > mg):
                            perm = [best_c] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_c]
                        else:
                            perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                    new_k = [keys[i] for i in perm] + keys[top_n:]
                    rk = new_k.index(tk) + 1 if tk in new_k else -1
                    b_rk = keys.index(tk) + 1 if tk in keys else -1
                    if b_rk > 1 and rk == 1:
                        res_1 += 1
                    if b_rk == 1 and rk > 1:
                        dmg_1 += 1
                    ranks.append(rk)
                    (c1 if shield else c2).append(rk)
                mrr = float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in ranks]))
                c2_mrr = float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in c2])) if c2 else 0.0
                arms.append({
                    "prior": prior_mode, "lambda": lam, "margin_gate": mg,
                    "mrr25": round(mrr, 4), "delta": round(mrr - base_mrr, 4),
                    "c2_mrr25": round(c2_mrr, 4), "rescues_1": res_1, "damages_1": dmg_1,
                })
    arms.sort(key=lambda x: (-x["mrr25"], x["damages_1"]))
    for a in arms[:15]:
        print(a)
    out = {"baseline_mrr25": round(base_mrr, 4), "arms": arms}
    (ROOT / "artifacts" / "validation" / "reranker_v22_policy_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
