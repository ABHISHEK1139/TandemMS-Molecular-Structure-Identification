"""Evaluate trained v23 Peak-Token Transformer + 2D GINE Graph checkpoint on 400 blinded timsTOF holdout molecules.

Strictly zero leakage: `v23_best_holdout_safe.pt` excluded all 400 holdout keys from training.
Evaluates:
  - Standalone v23 (cosine only, raw cos+fp, top-25 AND top-50->25 tail recall rescue)
  - Parallax -> v22 (fixed MZ_BIN_MIN=20) + Frag25 + v23 fusion sweep
  - Exact rescue (2->1, 3->1, >25->top25) and Rank-1 damage accounting
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_frag25_v22_synergy import (
    CrossModalRerankerV2,
    PureMoleculeGNN,
    SpectrumEncoder,
    eval_perm,
    score_v22,
    sim_parallax_order,
    z_vec,
)
from src.models.v23_peak_graph import (
    FP_TOTAL_BITS,
    PeakGraphScorerV23,
    featurize_metadata,
    featurize_peaks,
    featurize_structure_v23,
    unpack_bits,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "artifacts" / "kernel_out_v23" / "v23_best_holdout_safe.pt",
    )
    args = parser.parse_args()
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = ckpt["cfg"]
    model = PeakGraphScorerV23(cfg).to(dev).eval()
    model.load_state_dict(ckpt["state_dict"])
    print(
        f"Loaded v23 ckpt epoch={ckpt.get('epoch')} val_mrr25={ckpt.get('val_mrr25'):.4f} "
        f"graph_gate={float(model.graph_gate.item()):.4f} on {dev}"
    )

    holdout_dir = ROOT / "artifacts" / "timstoof_holdout"
    with open(holdout_dir / "cand_top50_cache.pkl", "rb") as f:
        rows = pickle.load(f)
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")
    q_groups = {str(k): g for k, g in q_df.groupby("molecule_id", sort=False)}

    # Fixed MZ_BIN_MIN=20.0 v22 scorer for clean stacking test
    b_v22 = torch.load(
        ROOT / "artifacts" / "datasets" / "casmi26-reranker-v22" / "reranker_v22_bundle.pt",
        map_location=dev,
        weights_only=False,
    )
    se22 = SpectrumEncoder(embed_dim=256).to(dev).eval()
    se22.load_state_dict(b_v22["spec_encoder_state_dict"])
    me22 = PureMoleculeGNN(embed_dim=256, hidden_dim=128, dropout=0.25).to(dev).eval()
    me22.load_state_dict(b_v22["mol_encoder_state_dict"])
    rr22 = CrossModalRerankerV2(embed_dim=256, hidden_dim=256, dropout=0.25).to(dev).eval()
    rr22.load_state_dict(b_v22["reranker_state_dict"])

    smi_cache: dict = {}

    def _featurize_smis(smis: list[str]):
        fps, nms, eus, evs, ems, bvecs = [], [], [], [], [], []
        off = 0
        for g_idx, smi in enumerate(smis):
            if smi not in smi_cache:
                try:
                    smi_cache[smi] = featurize_structure_v23(smi)
                except Exception:
                    smi_cache[smi] = featurize_structure_v23("C")
            _, _, _, _, fp_p, nm, eu, ev, em = smi_cache[smi]
            fps.append(unpack_bits(fp_p, FP_TOTAL_BITS))
            n_a = len(nm)
            nms.append(nm)
            bvecs.append(np.full(n_a, g_idx, dtype=np.int64))
            if len(eu):
                eus.append(eu.astype(np.int64) + off)
                evs.append(ev.astype(np.int64) + off)
                ems.append(em.astype(np.int32))
            off += n_a
        fp_t = torch.from_numpy(np.stack(fps, axis=0)).to(dev)
        nm_t = torch.from_numpy(np.concatenate(nms)).to(dev)
        if eus:
            ei_t = torch.from_numpy(np.stack([np.concatenate(eus), np.concatenate(evs)], axis=0)).to(dev)
            em_t = torch.from_numpy(np.concatenate(ems)).to(dev)
        else:
            ei_t = torch.empty((2, 0), device=dev, dtype=torch.long)
            em_t = torch.empty((0,), device=dev, dtype=torch.int32)
        b_t = torch.from_numpy(np.concatenate(bvecs)).to(dev)
        return fp_t, nm_t, ei_t, em_t, b_t

    temp = float(cfg.get("temperature", 0.08))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    with torch.inference_mode():
        for r in rows:
            n25 = min(25, len(r["smis"]))
            n50 = min(50, len(r["smis"]))
            r["parallax_perm"] = sim_parallax_order(r)
            if n50 <= 1 or r["mid"] not in q_groups:
                r["v22"] = np.zeros(n25, dtype=np.float32)
                r["v23_cos"] = np.zeros(n50, dtype=np.float32)
                r["v23_comb"] = np.zeros(n50, dtype=np.float32)
                continue

            qg = q_groups[r["mid"]]
            r["v22"] = score_v22(se22, me22, rr22, qg, r["smis"][:n25], dev)

            pks, lens, metas, adds = [], [], [], []
            for qrow in qg.itertuples(index=False):
                try:
                    pk, ln = featurize_peaks(qrow.ms2_mzs, qrow.ms2_normalized_intensities, float(qrow.precursor_mz), int(cfg["max_peaks"]))
                    if ln < int(cfg.get("min_peaks", 3)):
                        continue
                    mt, ai = featurize_metadata(
                        float(qrow.precursor_mz),
                        str(getattr(qrow, "adduct", "")),
                        str(getattr(qrow, "ionization_mode", "")),
                        getattr(qrow, "collision_energy_ev", None),
                        str(getattr(qrow, "instrument_type", "timsTOF")),
                    )
                    pks.append(pk); lens.append(ln); metas.append(mt); adds.append(ai)
                except Exception:
                    continue
            if not pks:
                r["v23_cos"] = np.zeros(n50, dtype=np.float32)
                r["v23_comb"] = np.zeros(n50, dtype=np.float32)
                continue

            xt = torch.from_numpy(np.stack(pks, axis=0)).to(dev)
            lt = torch.tensor(lens, device=dev, dtype=torch.long)
            mtt = torch.from_numpy(np.stack(metas, axis=0)).to(dev)
            adt = torch.tensor(adds, device=dev, dtype=torch.long)
            z_s, fp_s = model.encode_spectra(xt, lt, mtt, adt)
            z_mean = z_s.mean(dim=0)
            p_mean = fp_s.mean(dim=0)

            fp_t, nm_t, ei_t, em_t, b_t = _featurize_smis(r["smis"][:n50])
            gx, gea = model.unpack_graph_masks(nm_t, em_t)
            zm = model.encode_molecules(fp_t, gx, ei_t, gea, b_t)
            cos_sc = (zm @ z_mean).cpu().numpy()
            comb_sc = ((zm @ z_mean) / temp + fp_w * (fp_t @ p_mean) / FP_TOTAL_BITS).cpu().numpy()
            r["v23_cos"] = cos_sc.astype(np.float32)
            r["v23_comb"] = comb_sc.astype(np.float32)

    base = eval_perm(rows, lambda r: list(range(min(25, len(r["keys"])))), "Baseline (top-25)")
    bmrr = base["mrr25"]
    arms = [base]

    # Reference v97 arm (Parallax -> v22 + Frag25 dual_1.00)
    def fn_v97(r):
        perm0 = r["parallax_perm"]
        n = len(perm0)
        if n <= 1: return perm0
        pr = np.array([1.0 / (3.0 + i) for i in range(n)], np.float32)
        v22o = r["v22"][perm0]
        fo = np.asarray(r["frag25"], np.float32)[perm0]
        fused = z_vec(pr) + 0.75 * z_vec(v22o) + 0.75 * z_vec(fo)
        if r.get("d_max", 0.0) >= 0.825:
            sub = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
        else:
            best = int(np.argmax(fused))
            if (best != 0 and (fused[best] - fused[0] > 1.0)
                and np.isfinite(fo[best]) and np.isfinite(fo[0])
                and float(fo[best]) >= 0.30 and (float(fo[best]) - float(fo[0]) >= 0.05)
                and float(v22o[best]) > float(v22o[0])):
                sub = [best] + [i for i in np.argsort(-fused, kind="mergesort") if i != best]
            else:
                sub = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
        return [perm0[i] for i in sub]

    arms.append(eval_perm(rows, fn_v97, "Ref_v97 (Parallax->v22+Frag25, dual_1.0)", bmrr))

    # Standalone v23
    arms.append(eval_perm(rows, lambda r: list(np.argsort(-r["v23_comb"][:min(25, len(r["keys"]))], kind="mergesort")), "v23_standalone (top-25)", bmrr))
    arms.append(eval_perm(rows, lambda r: list(np.argsort(-r["v23_comb"], kind="mergesort"))[:25], "v23_standalone (top-50->25)", bmrr))
    arms.append(eval_perm(rows, lambda r: list(np.argsort(-r["v23_cos"][:min(25, len(r["keys"]))], kind="mergesort")), "v23_cos_only (top-25)", bmrr))

    # Stack v23 on top-25 with Parallax -> v22 + Frag25
    for w_23 in (0.50, 0.75, 1.00, 1.25, 1.50, 2.00):
        for mg in (None, 1.50, 1.25, 1.00):
            def make_stack(w23=w_23, mg=mg):
                def _fn(r):
                    perm0 = r["parallax_perm"]
                    n = len(perm0)
                    if n <= 1: return perm0
                    pr = np.array([1.0 / (3.0 + i) for i in range(n)], np.float32)
                    v22o = r["v22"][perm0]
                    fo = np.asarray(r["frag25"], np.float32)[perm0]
                    v23o = r["v23_comb"][perm0]
                    fused = z_vec(pr) + 0.75 * z_vec(v22o) + 0.75 * z_vec(fo) + w23 * z_vec(v23o)
                    if mg is None or r.get("d_max", 0.0) >= 0.825:
                        sub = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                    else:
                        best = int(np.argmax(fused))
                        if best != 0 and (fused[best] - fused[0] > mg):
                            sub = [best] + [i for i in np.argsort(-fused, kind="mergesort") if i != best]
                        else:
                            sub = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
                    return [perm0[i] for i in sub]
                return _fn
            tag = "r2_25" if mg is None else f"mg={mg}"
            arms.append(eval_perm(rows, make_stack(), f"Stack_v97+v23(w={w_23}, {tag})", bmrr))

    # Top-50 -> Top-25 pool rescue (allow strong v23 candidates in 25..49 into tail slots 18..24)
    for k_tail in (2, 4, 6):
        def make_tail(kt=k_tail):
            def _fn(r):
                base25 = fn_v97(r)
                if len(r["keys"]) <= 25:
                    return base25
                rest_idx = list(range(25, len(r["keys"])))
                rest_sorted = sorted(rest_idx, key=lambda i: -float(r["v23_comb"][i]))
                return base25[: 25 - kt] + rest_sorted[:kt]
            return _fn
        arms.append(eval_perm(rows, make_tail(), f"Stack_v97+v23_tail50(k={k_tail})", bmrr))

    for a in arms:
        print(a)
    out = ROOT / "artifacts" / "validation" / "v23_holdout_eval.json"
    out.write_text(json.dumps({"ckpt": str(args.ckpt), "epoch": ckpt.get("epoch"), "val_mrr25": ckpt.get("val_mrr25"), "elapsed_s": round(time.monotonic() - t0, 1), "arms": arms}, indent=2))
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
