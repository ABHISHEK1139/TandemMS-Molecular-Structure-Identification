"""Train Spec2Mol-NP on train.parquet + MassBank + MoNA/GNPS (strictly scaffold-disjoint).

Zero leakage:
- Excludes all enveda-np-examples and fold_scaffold == 0 structures and scaffolds from positives AND negatives.
- Evaluates every eval_every steps on the 250 unseen enveda-np-examples molecules (using cached benchmark FPs).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "training_code"))

from engine_v6_casmi import fpnet, spectra as spmod  # noqa: E402
from src.models.spec2mol_np import Spec2MolNP  # noqa: E402

DATA_DIR = ROOT / "artifacts" / "spec2mol_data"
OUT_DIR = ROOT / "artifacts" / "spec2mol_np"


class StreamingStore:
    def __init__(self, seed: int = 2026):
        t0 = time.time()
        self.rng = np.random.default_rng(seed)
        self.structs = pd.read_parquet(DATA_DIR / "structs.parquet")
        self.spec = pd.read_parquet(DATA_DIR / "spec_meta.parquet")
        self.off = np.load(DATA_DIR / "spec_off.npy")
        n_peaks = int(self.off[-1])
        self.mz = np.memmap(DATA_DIR / "spec_mz.bin", mode="r", dtype=np.float32, shape=(n_peaks,))
        self.it = np.memmap(DATA_DIR / "spec_it.bin", mode="r", dtype=np.float32, shape=(n_peaks,))

        self.pfp_cpu = np.load(DATA_DIR / "struct_fp10k.npy")
        self.elem_cpu = np.load(DATA_DIR / "struct_elem.npy")
        self.mass = self.structs["mass"].values.astype(np.float64)
        self.nbits = 10226

        self.mol_id = self.spec["mol_id"].values.astype(np.int64)
        self.adduct = self.spec["adduct_ix"].values.astype(np.int64)
        self.mode = self.spec["mode"].values.astype(np.int64)
        self.prec = self.spec["prec"].values.astype(np.float64)
        self.ce = self.spec["ce"].values.astype(np.float64)
        self.ce_known = self.spec["ce_known"].values.astype(np.float32)
        self.ce_n = self.spec["ce_n"].values.astype(np.int64)
        self.is_hold = self.spec["is_holdout"].values.astype(bool)

        self.tr_specs = np.flatnonzero(~self.is_hold)
        self.tr_mols = np.flatnonzero((~self.structs["is_holdout"].values) & self.structs["fp_valid"].values)
        self.tr_masses = self.mass[self.tr_mols]  # already sorted because structs is sorted by mass!

        # Group training spectra by (mol_id, mode) for merge augmentation and molecule-balanced sampling
        tr_key = self.mol_id[self.tr_specs] * 2 + (self.mode[self.tr_specs] > 0)
        order = np.argsort(tr_key, kind="mergesort")
        self.tr_grp_specs = self.tr_specs[order]
        ks = tr_key[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        self.gs = np.concatenate([[0], bounds])
        self.ge = np.concatenate([bounds, [len(ks)]])
        self.gk = ks[self.gs]
        self.key2g = dict(zip(self.gk.tolist(), range(len(self.gk))))
        print(
            f"[Store] train spectra={len(self.tr_specs):,} train groups={len(self.gk):,} "
            f"train mols={len(self.tr_mols):,} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    def sample_batch(self, bs: int, k_neg: int = 63, merge_p: float = 0.45, rng: np.random.Generator | None = None):
        rng = rng or self.rng
        h = bs // 2
        a = rng.choice(self.tr_specs, size=h, replace=False)
        gs = rng.choice(len(self.gk), size=bs - h, replace=False)
        b = np.array([rng.choice(self.tr_grp_specs[self.gs[g]:self.ge[g]]) for g in gs], dtype=np.int64)
        ids = np.concatenate([a, b])

        items = []
        pos_mids = self.mol_id[ids]
        for i in ids:
            i = int(i)
            idxs = [i]
            if rng.random() < merge_p:
                k = int(self.mol_id[i]) * 2 + int(self.mode[i] > 0)
                g = self.key2g.get(k)
                if g is not None:
                    members = self.tr_grp_specs[self.gs[g]:self.ge[g]]
                    if len(members) > 1:
                        n = int(rng.integers(2, min(4, len(members)) + 1))
                        pick = rng.choice(members, size=min(n, len(members)), replace=False)
                        if i not in pick:
                            pick[0] = i
                        idxs = [int(x) for x in pick]
            if len(idxs) == 1:
                mz = self.mz[self.off[i]:self.off[i + 1]].astype(np.float64)
                it = self.it[self.off[i]:self.off[i + 1]].astype(np.float64)
                ce = float(self.ce[i])
                ce_kn = float(self.ce_known[i])
                nm = int(self.ce_n[i])
            else:
                mz, it = spmod.merge_spectra([(self.mz[self.off[j]:self.off[j + 1]], self.it[self.off[j]:self.off[j + 1]]) for j in idxs])
                ces = [float(self.ce[j]) for j in idxs if self.ce_known[j] > 0.5]
                ce = float(np.mean(ces)) if ces else 0.0
                ce_kn = 1.0 if ces else 0.0
                nm = int(sum(max(1, int(self.ce_n[j])) for j in idxs))
            prec = float(self.prec[i])
            # Augmentation
            if len(mz) > 4:
                keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
                if keep.sum() >= 3:
                    mz, it = mz[keep], it[keep]
            it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
            mz = mz * (1.0 + rng.normal(0.0, 4e-6, size=len(mz)))
            if ce_kn > 0.5 and rng.random() < 0.1:
                ce_kn = 0.0
            pm, pi = fpnet.prep_peaks(mz, it, prec, max_peaks=120)
            items.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(self.adduct[i]),
                ce=ce, ce_known=ce_kn, n_merged=min(nm, 8), mode=float(self.mode[i]),
            ))

        # Sample K hard negatives strictly from tr_mols within +-10ppm
        m = self.mass[pos_mids]
        tol = m * 10e-6
        lo = np.searchsorted(self.tr_masses, m - tol, side="left")
        hi = np.searchsorted(self.tr_masses, m + tol, side="right")
        negs = np.empty((bs, k_neg), dtype=np.int64)
        n_tr_m = len(self.tr_mols)
        for r in range(bs):
            cnt = int(hi[r] - lo[r])
            if cnt <= 2:
                pick = self.tr_mols[rng.integers(0, n_tr_m, size=k_neg)]
            else:
                pick = self.tr_mols[rng.integers(lo[r], hi[r], size=k_neg)]
                if cnt < 10:
                    half = k_neg // 2
                    pick[half:] = self.tr_mols[rng.integers(0, n_tr_m, size=k_neg - half)]
            bad = pick == pos_mids[r]
            if bad.any():
                pick[bad] = self.tr_mols[(np.searchsorted(self.tr_mols, pos_mids[r]) + 1) % n_tr_m]
            negs[r] = pick
        arrs = tuple(t.numpy() for t in fpnet.collate(items, "cpu"))
        return arrs, pos_mids, negs


@torch.inference_mode()
def evaluate_np_examples(model: Spec2MolNP, bench_cache, np_specs: dict, device: str = "cuda"):
    meta, fp10k_bench = bench_cache
    np_win = meta["np_windows"]
    model.eval()

    # Encode query spectra (both single and merged avg, like FPNet)
    items_s, map_s = [], []
    items_m, map_m = [], []
    mids = list(np_win.keys())
    for mid in mids:
        spectra = np_specs[mid][:16]
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"], max_peaks=120)
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=int(s["adduct_ix"]),
                ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
            map_s.append(mid)
        for md in (1, -1):
            grp = [s for s in spectra if s["mode"] == md]
            if not grp:
                continue
            mm, ii = spmod.merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec, max_peaks=120)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            ad = max([s["adduct_ix"] for s in grp], key=[s["adduct_ix"] for s in grp].count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
            ))
            map_m.append(mid)

    def _run_items(items):
        zfp_l, zsp_l = [], []
        for s in range(0, len(items), 128):
            inp = fpnet.collate(items[s:s + 128], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fp_l, zsp, _ = model.encode_spectra(*inp)
            zfp_l.append(fp_l.float().cpu().numpy())
            zsp_l.append(zsp.float().cpu().numpy())
        return np.concatenate(zfp_l), np.concatenate(zsp_l)

    fp_s, sp_s = _run_items(items_s)
    fp_m, sp_m = _run_items(items_m)
    by_s_fp, by_s_sp = collections.defaultdict(list), collections.defaultdict(list)
    for m, a, b in zip(map_s, fp_s, sp_s):
        by_s_fp[m].append(a); by_s_sp[m].append(b)
    by_m_fp, by_m_sp = collections.defaultdict(list), collections.defaultdict(list)
    for m, a, b in zip(map_m, fp_m, sp_m):
        by_m_fp[m].append(a); by_m_sp[m].append(b)

    # Precompute mol embeddings for needed uids
    needed = sorted({u for w in np_win.values() for u in w["cand_uids"]})
    uid_pos = {u: i for i, u in enumerate(needed)}
    m_embs = []
    for s in range(0, len(needed), 2048):
        ch = needed[s:s + 2048]
        F10 = torch.as_tensor(np.unpackbits(fp10k_bench[ch], axis=1)[:, :10226].astype(np.float32), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            me = model.encode_molecules(F10)
        m_embs.append(me.float().cpu().numpy())
    M_EMB = np.concatenate(m_embs, axis=0)

    rr_fp, rr_ct, rr_cb, r1_cb = [], [], [], []
    for mid in mids:
        w = np_win[mid]
        zfp = 0.5 * (np.mean(by_s_fp[mid], 0) + np.mean(by_m_fp[mid], 0))
        zsp = 0.5 * (np.mean(by_s_sp[mid], 0) + np.mean(by_m_sp[mid], 0))
        zsp = zsp / (np.linalg.norm(zsp) + 1e-9)

        uids = w["cand_uids"]
        F10 = np.unpackbits(fp10k_bench[uids], axis=1)[:, :10226].astype(np.float32)
        sc_fp = F10 @ zfp
        sc_ct = M_EMB[[uid_pos[u] for u in uids]] @ zsp
        sc_cb = ((sc_fp - sc_fp.mean()) / (sc_fp.std() + 1e-9)) + ((sc_ct - sc_ct.mean()) / (sc_ct.std() + 1e-9))

        for sc, bucket in [(sc_fp, rr_fp), (sc_ct, rr_ct), (sc_cb, rr_cb)]:
            order = np.argsort(-sc, kind="stable")
            seen = set(); rk = 9999; pos = 0
            for idx in order:
                k = w["cand_keys"][idx]
                if k in seen:
                    continue
                seen.add(k); pos += 1
                if k == w["truth_key"]:
                    rk = pos; break
            bucket.append(1.0 / rk if rk <= 25 else 0.0)
            if bucket is rr_cb:
                r1_cb.append(1.0 if rk == 1 else 0.0)

    model.train()
    return {
        "mrr_fp": round(float(np.mean(rr_fp)), 4),
        "mrr_contrast": round(float(np.mean(rr_ct)), 4),
        "mrr_comb": round(float(np.mean(rr_cb)), 4),
        "top1_comb": round(float(np.mean(r1_cb)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--k-neg", type=int, default=63)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=35.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default="", help="Optional checkpoint path to resume weights from")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    store = StreamingStore(seed=args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    PFP = torch.from_numpy(store.pfp_cpu).to(dev)
    ELEM = torch.from_numpy(store.elem_cpu).to(dev)

    # Load validation benchmark cache
    bench_meta = json.loads((ROOT / "artifacts" / "cache" / "fp_scorer_bench" / "meta.json").read_text(encoding="utf-8"))
    bench_fp10k = np.load(ROOT / "artifacts" / "cache" / "fp_scorer_bench" / "cand_fp10k.npy", mmap_mode="r")
    import pyarrow.parquet as pq
    from engine_v6_casmi import chem
    q_np = pq.read_table(ROOT / "dataset" / "train.parquet", filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
    np_specs = collections.defaultdict(list)
    for r in q_np.itertuples():
        ce = getattr(r, "collision_energy_ev", None)
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)]
        np_specs[str(r.inchikey14)].append({
            "mz": np.asarray(r.ms2_mzs, np.float64),
            "it": np.asarray(r.ms2_normalized_intensities, np.float64),
            "mode": 1 if "pos" in str(r.ionization_mode).lower() else -1,
            "adduct_ix": chem.adduct_index(str(r.adduct)),
            "prec": float(r.precursor_mz),
            "ce": float(ce_arr.mean()) if len(ce_arr) else np.nan,
            "ce_n": max(1, int(len(ce_arr))) if len(ce_arr) else 1,
        })

    model = Spec2MolNP(nbits=10226, d=args.d, layers=args.layers, heads=args.heads, embed_dim=256, drop=0.1).to(dev)
    ema_model = Spec2MolNP(nbits=10226, d=args.d, layers=args.layers, heads=args.heads, embed_dim=256, drop=0.1).to(dev)
    start_step = 0
    best_mrr = -1.0
    hist = []
    if args.resume:
        ck_res = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_res["model"])
        ema_model.load_state_dict(ck_res["model"])
        start_step = int(ck_res.get("step", 0))
        best_mrr = float((ck_res.get("eval") or {}).get("mrr_comb", -1.0))
        hist_p = OUT_DIR / "history.json"
        if hist_p.exists():
            try:
                hist = json.loads(hist_p.read_text(encoding="utf-8"))
            except Exception:
                hist = []
        print(f"Resumed Spec2MolNP from {args.resume} (step={start_step}, best_mrr={best_mrr:.4f})", flush=True)
    else:
        ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Spec2MolNP initialized: {n_params/1e6:.2f}M params on {dev}", flush=True)

    import queue, threading
    q = queue.Queue(maxsize=8)
    stop_ev = threading.Event()

    def _prefetch(wid: int):
        wrng = np.random.default_rng(args.seed * 100 + wid + 1)
        while not stop_ev.is_set():
            batch = store.sample_batch(args.bs, args.k_neg, merge_p=0.45, rng=wrng)
            while not stop_ev.is_set():
                try:
                    q.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    workers = [threading.Thread(target=_prefetch, args=(w,), daemon=True) for w in range(3)]
    for t in workers:
        t.start()

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.02}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    t0 = time.time()
    budget_s = args.max_minutes * 60.0
    target_rank = torch.zeros(args.bs, dtype=torch.long, device=dev)
    target_ct = torch.arange(args.bs, dtype=torch.long, device=dev)
    temp = 0.07

    ema = {"loss": 0.0, "rank": 0.0, "bce": 0.0, "ct": 0.0, "acc": 0.0}
    step_local = 0
    step = start_step
    while step_local < args.steps:
        elapsed = time.time() - t0
        if elapsed >= budget_s:
            print(f"Reached time budget {args.max_minutes:.1f}m at step {step}", flush=True)
            break
        prog = max(step_local / args.steps, elapsed / budget_s)
        warm = 1.0 if args.resume else min(1.0, (step_local + 1) / 1000.0)
        lr = args.lr * warm * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr

        arrs, pos_mids, negs = q.get()
        inp = tuple(torch.as_tensor(a, device=dev) for a in arrs)
        pos_t = torch.as_tensor(pos_mids, device=dev, dtype=torch.long)
        cand = torch.as_tensor(np.concatenate([pos_mids[:, None], negs], axis=1), device=dev, dtype=torch.long)

        fp_all = fpnet.unpack_gpu(PFP[cand], 10226)  # (B, 1+K, 10226)
        fp_pos = fp_all[:, 0]
        fp_neg = fp_all[:, 1:]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            fp_logits, z_spec, el_pred = model.encode_spectra(*inp)
            z_mol_pos = model.encode_molecules(fp_pos)
            z_mol_neg = model.encode_molecules(fp_neg.reshape(-1, 10226)).reshape(args.bs, args.k_neg, -1)

        fp_logits = fp_logits.float()
        z_spec = z_spec.float()
        z_mol_pos = z_mol_pos.float()
        z_mol_neg = z_mol_neg.float()
        el_pred = el_pred.float()

        sc_fp = torch.einsum("bkn,bn->bk", fp_all, fp_logits)
        l_rank = F.cross_entropy(sc_fp, target_rank)
        l_bce = F.binary_cross_entropy_with_logits(fp_logits, fp_pos)

        ct_pos = (z_spec @ z_mol_pos.T) / temp
        ct_neg = torch.einsum("bd,bkd->bk", z_spec, z_mol_neg) / temp
        # Mask collisions where pos_mids[i] == pos_mids[j] (j != i) or neg == pos_mids[j]
        same_pos = pos_t[:, None] == pos_t[None, :]
        same_pos.fill_diagonal_(False)
        ct_pos = ct_pos.masked_fill(same_pos, -1e4)
        l_ct = F.cross_entropy(torch.cat([ct_pos, ct_neg], dim=1), target_ct)

        l_el = F.smooth_l1_loss(el_pred, ELEM[pos_t])
        loss = l_rank + 1.0 * l_bce + 0.5 * l_ct + 0.1 * l_el

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step_local += 1
        step += 1

        ema_decay = 0.998 if step > 500 else 0.9
        with torch.no_grad():
            for ep, p in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

        vals = {
            "loss": float(loss.item()),
            "rank": float(l_rank.item()),
            "bce": float(l_bce.item()),
            "ct": float(l_ct.item()),
            "acc": float((sc_fp.argmax(1) == 0).float().mean().item()),
        }
        for k, v in vals.items():
            ema[k] = v if step_local == 1 else 0.98 * ema[k] + 0.02 * v

        if step % 200 == 0:
            print(
                f"step {step:5d} lr {lr:.2e} loss {ema['loss']:.3f} rank {ema['rank']:.3f} "
                f"bce {ema['bce']:.3f} ct {ema['ct']:.3f} acc {ema['acc']:.3f} ({step_local/(time.time()-t0):.1f} it/s)",
                flush=True,
            )

        if step % args.eval_every == 0:
            ev = evaluate_np_examples(ema_model, (bench_meta, bench_fp10k), np_specs, dev)
            ev["step"] = step
            ev["secs"] = round(time.time() - t0, 1)
            hist.append(ev)
            print("EVAL np-examples (EMA):", json.dumps(ev), flush=True)
            ckpt = {
                "arch": "spec2mol_np",
                "model": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
                "cfg": {"nbits": 10226, "d": args.d, "layers": args.layers, "heads": args.heads, "embed_dim": 256},
                "step": step,
                "eval": ev,
            }
            torch.save(ckpt, OUT_DIR / "last.pt")
            if ev["mrr_comb"] > best_mrr:
                best_mrr = ev["mrr_comb"]
                torch.save(ckpt, OUT_DIR / "best.pt")
            (OUT_DIR / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

    stop_ev.set()
    # Final eval
    ev = evaluate_np_examples(ema_model, (bench_meta, bench_fp10k), np_specs, dev)
    ev["step"] = step
    ev["final"] = True
    ev["secs"] = round(time.time() - t0, 1)
    hist.append(ev)
    print("FINAL EVAL np-examples (EMA):", json.dumps(ev), flush=True)
    ckpt = {
        "arch": "spec2mol_np",
        "model": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        "cfg": {"nbits": 10226, "d": args.d, "layers": args.layers, "heads": args.heads, "embed_dim": 256},
        "step": step,
        "eval": ev,
    }
    torch.save(ckpt, OUT_DIR / "last.pt")
    if ev["mrr_comb"] > best_mrr:
        best_mrr = ev["mrr_comb"]
        torch.save(ckpt, OUT_DIR / "best.pt")
    (OUT_DIR / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
