"""Task 2(b): Leakage-Free GPU Isomer-Hard-Negative Dual-Mode Contrastive + FP Network (Class3DualContrastNet).

Trains strictly on non-NP-gate spectra from train.parquet (all 645 NP gate raw/official/alias keys
and enveda-np-examples/masaryk completely purged), using +-10 ppm pool isomers from pool.npz as
hard negatives, then evaluates standalone and stacked (5-fold OOF CV) on DC, D1, D2, DX, and
canopus_absent_212.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time

MAIN = pathlib.Path(os.environ.get("CASMI_MAIN_DIR", r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry"))
_TMP = MAIN / "artifacts" / "scratch" / "tmp"
_TMP.mkdir(parents=True, exist_ok=True)
for _ev in ("TMP", "TEMP", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR"):
    os.environ[_ev] = str(_TMP)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

WORKTREE = pathlib.Path(__file__).resolve().parents[1]
ASSETS_ROOT = MAIN if (MAIN / "artifacts/mist_np_gate_20261212").exists() else WORKTREE

sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(WORKTREE))

from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

from src.models.fpnet import ADDUCT_IX, ADDUCT_LIST, prep_peaks
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger
from scripts.evaluate_iter17_swap import swap
from scripts.evaluate_mist_np_pair import paired

N_BITS = 6930
N_ADDUCT = len(ADDUCT_LIST)


def unpack_6930_gpu(packed: torch.Tensor) -> torch.Tensor:
    """packed: (..., 867) uint8 on GPU -> (..., 6930) float32."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(*packed.shape[:-1], -1)
    return bits[..., :N_BITS].float()


class SinEmb(nn.Module):
    def __init__(self, dim: int, lo: float = -2.0, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class TransformerBlock(nn.Module):
    def __init__(self, d: int, h: int, drop: float = 0.1):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class Class3DualContrastNet(nn.Module):
    def __init__(self, d: int = 256, layers: int = 5, heads: int = 8, proj_dim: int = 256, drop: float = 0.1):
        super().__init__()
        self.mz_emb = SinEmb(96)
        self.nl_emb = SinEmb(96)
        self.pk_lin = nn.Linear(96 + 96 + 4, d)
        self.prec_emb = SinEmb(128)
        self.ce_emb = SinEmb(32, lo=0.0, hi=2.2)
        self.ad_emb = nn.Embedding(N_ADDUCT, 64)
        self.gl_lin = nn.Linear(128 + 32 + 64 + 3, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.spec_proj = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, proj_dim))
        self.fp_head = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Dropout(drop), nn.Linear(1024, N_BITS))
        self.mol_enc = nn.Sequential(
            nn.Linear(N_BITS, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_spectrum(self, mz, it, pad, prec, ad, ce, ce_known, mode):
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0.0)
        frac = mz / prec[:, None].clamp(min=1.0)
        pk_scalar = torch.stack([it, it * it, torch.log1p(100.0 * it * it) / 4.615, frac], dim=-1)
        p = self.pk_lin(torch.cat([self.mz_emb(mz), self.nl_emb(nl), pk_scalar], dim=-1))
        g = self.gl_lin(torch.cat([
            self.prec_emb(prec),
            self.ce_emb(ce / 10.0 + 1.0),
            self.ad_emb(ad),
            ce_known.unsqueeze(-1),
            mode.unsqueeze(-1),
            torch.log1p(prec).unsqueeze(-1) / 10.0,
        ], dim=-1))
        x = torch.cat([g.unsqueeze(1), p], dim=1)
        pad_full = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        for blk in self.blocks:
            x = blk(x, pad_full)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad_full[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1.0)
        emb = torch.cat([cls, mean], dim=-1)
        z_spec = F.normalize(self.spec_proj(emb), dim=-1)
        fp_logits = self.fp_head(emb)
        return z_spec, fp_logits

    def encode_molecule(self, fp_float: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_enc(fp_float), dim=-1)


def collate_spectra(rows_batch, max_peaks=96, device="cuda"):
    B = len(rows_batch)
    lens = [min(max_peaks, len(r[0])) for r in rows_batch]
    N = max(1, max(lens))
    mz = np.zeros((B, N), np.float32)
    it = np.zeros((B, N), np.float32)
    pad = np.ones((B, N), bool)
    prec = np.zeros(B, np.float32)
    ad = np.zeros(B, np.int64)
    ce = np.zeros(B, np.float32)
    ce_known = np.zeros(B, np.float32)
    mode = np.zeros(B, np.float32)
    for i, (pm, pi, p_mz, ad_ix, ce_v, ce_k, md) in enumerate(rows_batch):
        n = min(N, len(pm))
        if n > 0:
            mz[i, :n] = pm[:n]
            it[i, :n] = pi[:n]
            pad[i, :n] = False
        else:
            pad[i, 0] = False
        prec[i] = p_mz
        ad[i] = ad_ix
        ce[i] = ce_v
        ce_known[i] = ce_k
        mode[i] = md
    T = lambda a: torch.as_tensor(a, device=device)
    return T(mz), T(it), T(pad), T(prec), T(ad), T(ce), T(ce_known), T(mode)


def z_norm(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Requires CUDA GPU"
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    gate_dir = ASSETS_ROOT / "artifacts/mist_np_gate_20261212"
    rows = json.loads((gate_dir / "baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    specs_json = json.loads((gate_dir / "primary_queries.json").read_text(encoding="utf-8"))["rows"]
    spectra_gate = {r["raw_key14"]: r["spectra"] for r in specs_json if r["included_in_primary_metrics"]}
    ov = json.loads((ASSETS_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    banned_k14 = set()
    for r in rows:
        banned_k14.add(r["raw_truth_key14"])
        banned_k14.add(r["truth_official_key14"])
        for a in r.get("official_aliases", []):
            banned_k14.add(a)
    print(f"[{time.time()-t0:.1f}s] Strict leakage purge: {len(banned_k14)} banned NP gate keys/aliases", flush=True)

    # Load pool.npz (774,943 structures with precomputed 6930-bit packed FPs)
    pool = np.load(ASSETS_ROOT / "artifacts/cache/pool.npz", allow_pickle=True)
    pool_keys = pool["keys"].astype(str)
    pool_mass = pool["mass"].astype(np.float64)
    pool_fp = pool["fp"]  # (774943, 867) uint8
    # Keep only non-banned pool indices for hard-negative sampling
    pool_allowed = np.array([k not in banned_k14 for k in pool_keys], dtype=bool)
    allowed_idx = np.flatnonzero(pool_allowed)
    allowed_masses = pool_mass[allowed_idx]
    mass_order = np.argsort(allowed_masses)
    sorted_idx = allowed_idx[mass_order]
    sorted_masses = allowed_masses[mass_order]
    sorted_keys = pool_keys[sorted_idx]

    key_to_pool_idx = {}
    for idx_p, k in enumerate(pool_keys):
        if k not in banned_k14 and k not in key_to_pool_idx:
            key_to_pool_idx[k] = idx_p
    print(f"[{time.time()-t0:.1f}s] Loaded pool.npz ({len(pool_keys):,} structs, {len(sorted_idx):,} non-banned)", flush=True)

    # Load train.parquet NP-relevant clean spectra (no enveda-np-examples, no masaryk, no enveda-180, no banned keys)
    np_libs = ["gnps", "massbank", "mona", "riken", "spectraverse", "msdial", "pluskal_ms2"]
    print(f"[{time.time()-t0:.1f}s] Reading NP-relevant clean spectra from train.parquet...", flush=True)
    tr = pd.read_parquet(
        ASSETS_ROOT / "dataset/train.parquet",
        columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "precursor_mz",
                 "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        filters=[("ingest_lib", "in", np_libs)],
    )
    tr = tr[~tr["inchikey14"].isin(banned_k14)].reset_index(drop=True)
    # Map each row to pool_idx
    p_idxs = np.array([key_to_pool_idx.get(k, -1) for k in tr["inchikey14"].values], dtype=np.int32)
    valid_mask = p_idxs >= 0
    tr = tr[valid_mask].reset_index(drop=True)
    p_idxs = p_idxs[valid_mask]
    assert len(set(tr["inchikey14"].unique()) & banned_k14) == 0, "LEAKAGE DETECTED!"

    # Sample up to 3 spectra per molecule (prioritizing diversity across modes) to keep dataset crisp & balanced (~220k spectra)
    tr["pool_idx"] = p_idxs
    tr["is_neg"] = (tr["ionization_mode"].astype(str).str.lower() == "negative").astype(np.int8)
    # Shuffle then groupby pool_idx head(3)
    tr_shuf = tr.sample(frac=1.0, random_state=42).reset_index(drop=True)
    tr_bal = tr_shuf.groupby("pool_idx", sort=False).head(3).reset_index(drop=True)
    print(f"[{time.time()-t0:.1f}s] Balanced training set: {len(tr_bal):,} spectra across {tr_bal['pool_idx'].nunique():,} unique clean mols (neg={(tr_bal['is_neg']==1).sum():,})", flush=True)

    # Pre-prep peaks for fast training! (220k spectra prepped in ~25s -> zero CPU bottleneck during GPU training)
    print(f"[{time.time()-t0:.1f}s] Pre-prepping training spectra...", flush=True)
    prepped = []
    train_pidx = tr_bal["pool_idx"].values.astype(np.int32)
    mzs_col = tr_bal["ms2_mzs"].values
    its_col = tr_bal["ms2_normalized_intensities"].values
    precs_col = tr_bal["precursor_mz"].values.astype(np.float32)
    ads_col = tr_bal["adduct"].values
    modes_col = tr_bal["ionization_mode"].values
    ces_col = tr_bal["collision_energy_ev"].values

    valid_spec_indices = []
    for i in range(len(tr_bal)):
        p_mz = float(precs_col[i])
        pm, pi = prep_peaks(mzs_col[i], its_col[i], p_mz, max_peaks=96)
        if len(pm) == 0:
            continue
        ad_str = str(ads_col[i])
        ad_ix = ADDUCT_IX.get(ad_str, ADDUCT_IX["<unk>"])
        md = 1.0 if str(modes_col[i]).lower().startswith("pos") else -1.0
        ce_raw = ces_col[i]
        ce_v, ce_k = 25.0, 0.0
        if ce_raw is not None:
            try:
                arr = np.atleast_1d(ce_raw).astype(np.float32)
                arr = arr[np.isfinite(arr)]
                if len(arr):
                    ce_v, ce_k = float(np.clip(arr.mean(), 0.0, 200.0)), 1.0
            except Exception:
                pass
        prepped.append((pm, pi, p_mz, ad_ix, ce_v, ce_k, md))
        valid_spec_indices.append(int(train_pidx[i]))
    valid_spec_indices = np.asarray(valid_spec_indices, dtype=np.int32)
    del tr, tr_shuf, tr_bal
    print(f"[{time.time()-t0:.1f}s] Prepped {len(prepped):,} valid spectra. Precomputing +-10ppm hard-negative windows...", flush=True)

    # Precompute +-10ppm window bounds in sorted_masses for each unique training pool_idx
    uniq_train_pidx = np.unique(valid_spec_indices)
    hard_bounds = {}
    for pi in uniq_train_pidx:
        m = pool_mass[pi]
        dm = m * 10e-6
        lo = int(np.searchsorted(sorted_masses, m - dm, side="left"))
        hi = int(np.searchsorted(sorted_masses, m + dm, side="right"))
        hard_bounds[int(pi)] = (lo, hi)

    # Train Class3DualContrastNet on GPU (lightweight & fast for 4GB RTX 3050)
    model = Class3DualContrastNet(d=256, layers=5, heads=8, proj_dim=256, drop=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
    n_epochs = 6
    batch_size = 128
    steps_per_epoch = min(400, len(prepped) // batch_size)
    K_HARD = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * steps_per_epoch, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    print(f"[{time.time()-t0:.1f}s] Training Class3DualContrastNet ({n_epochs} epochs x {steps_per_epoch} steps, bs={batch_size}, K_HARD={K_HARD})...", flush=True)
    pool_fp_tensor = torch.from_numpy(pool_fp)  # CPU uint8 tensor for fast gather

    for ep in range(1, n_epochs + 1):
        model.train()
        perm = rng.permutation(len(prepped))
        ep_loss, ep_nce, ep_iso, ep_fp = 0.0, 0.0, 0.0, 0.0
        for step in range(steps_per_epoch):
            b_idx = perm[step * batch_size : (step + 1) * batch_size]
            b_specs = [prepped[i] for i in b_idx]
            b_pidx = valid_spec_indices[b_idx]

            hard_pidx = np.empty((len(b_idx), K_HARD), dtype=np.int64)
            for j, pi in enumerate(b_pidx):
                lo, hi = hard_bounds[int(pi)]
                span = hi - lo
                if span > 1:
                    picks = rng.integers(lo, hi, size=K_HARD)
                    cand_ps = sorted_idx[picks]
                    self_k = pool_keys[pi]
                    for kk in range(K_HARD):
                        if pool_keys[cand_ps[kk]] == self_k:
                            cand_ps[kk] = sorted_idx[rng.integers(0, len(sorted_idx))]
                    hard_pidx[j] = cand_ps
                else:
                    hard_pidx[j] = sorted_idx[rng.integers(0, len(sorted_idx), size=K_HARD)]

            mz_t, it_t, pad_t, prec_t, ad_t, ce_t, cek_t, md_t = collate_spectra(b_specs, device=device)
            pos_fp_packed = pool_fp_tensor[torch.as_tensor(b_pidx, dtype=torch.long)].to(device, non_blocking=True)
            hard_fp_packed = pool_fp_tensor[torch.as_tensor(hard_pidx.reshape(-1), dtype=torch.long)].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                z_spec, fp_logits = model.encode_spectrum(mz_t, it_t, pad_t, prec_t, ad_t, ce_t, cek_t, md_t)
                pos_fp = unpack_6930_gpu(pos_fp_packed)
                hard_fp = unpack_6930_gpu(hard_fp_packed)
                z_pos = model.encode_molecule(pos_fp)
                z_hard = model.encode_molecule(hard_fp).view(len(b_idx), K_HARD, -1)

                scale = model.logit_scale.exp().clamp(5.0, 50.0)
                logits_batch = scale * (z_spec @ z_pos.T)
                labels_batch = torch.arange(len(b_idx), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits_batch, labels_batch) + F.cross_entropy(logits_batch.T, labels_batch))

                sim_pos = (z_spec * z_pos).sum(dim=-1, keepdim=True)
                sim_hard = torch.bmm(z_hard, z_spec.unsqueeze(-1)).squeeze(-1)
                logits_iso = scale * torch.cat([sim_pos, sim_hard], dim=1)
                labels_iso = torch.zeros(len(b_idx), dtype=torch.long, device=device)
                loss_iso = F.cross_entropy(logits_iso, labels_iso)

                loss_fp = F.binary_cross_entropy_with_logits(fp_logits, pos_fp)
                loss = 0.45 * loss_nce + 0.55 * loss_iso + 0.25 * loss_fp

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            ep_loss += float(loss.detach())
            ep_nce += float(loss_nce.detach())
            ep_iso += float(loss_iso.detach())
            ep_fp += float(loss_fp.detach())
            if (step + 1) % 100 == 0:
                print(f"    [{time.time()-t0:.1f}s] ep {ep} step {step+1}/{steps_per_epoch} loss={ep_loss/(step+1):.4f}", flush=True)

        print(f"  [{time.time()-t0:.1f}s] Epoch {ep}/{n_epochs}: loss={ep_loss/steps_per_epoch:.4f} (nce={ep_nce/steps_per_epoch:.4f}, iso={ep_iso/steps_per_epoch:.4f}, fp={ep_fp/steps_per_epoch:.4f})", flush=True)

    ckpt_path = MAIN / "artifacts/scratch/class3_dual_contrast_net.pt"
    torch.save({"model": model.state_dict(), "n_bits": N_BITS}, ckpt_path)
    print(f"[{time.time()-t0:.1f}s] Saved trained checkpoint to {ckpt_path}", flush=True)

    # =========================================================================
    # Evaluate on Frozen NP Gate (DC, D1, D2 + canopus_absent_212 + identity_stable_580)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] Scoring all 612 NP gate queries & top-25 candidates...", flush=True)
    model.eval()

    # Encode all unique top-25 SMILES (6930-bit FP)
    uniq_smis = sorted({s for r in rows for s in r["ordered_smiles"][:25]})
    smi_to_i = {s: i for i, s in enumerate(uniq_smis)}
    bits_6930 = np.load(ASSETS_ROOT / "external_candidates/fp_bits.npy")
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    cand_fp = np.zeros((len(uniq_smis), N_BITS), dtype=np.float32)
    for i, s in enumerate(uniq_smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            m2 = m2_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            m3 = m3_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            rk = rk_gen.GetFingerprintAsNumPy(m).astype(np.uint8)
            mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            cand_fp[i] = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[bits_6930]
    cand_fp_sum = np.sqrt(np.maximum(1.0, cand_fp.sum(axis=1)))

    with torch.inference_mode():
        z_mols = []
        for st in range(0, len(uniq_smis), 512):
            t_fp = torch.from_numpy(cand_fp[st:st+512]).to(device)
            z_mols.append(model.encode_molecule(t_fp).cpu().numpy())
        z_mols = np.concatenate(z_mols, axis=0)

    # Encode all spectra of 612 queries -> molecule-level z_spec_mean & fp_logits_mean
    q_items, q_map = [], []
    for qk, sps in spectra_gate.items():
        for sp in sps[:16]:
            pm, pi = prep_peaks(sp["mz"], sp["intensity"], float(sp["precursor_mz"]), max_peaks=96)
            ad_ix = ADDUCT_IX.get(str(sp["adduct"]), ADDUCT_IX["<unk>"])
            md = 1.0 if str(sp["adduct"]).endswith("+") else -1.0
            q_items.append((pm, pi, float(sp["precursor_mz"]), ad_ix, 25.0, 0.0, md))
            q_map.append(qk)

    with torch.inference_mode():
        q_z_list, q_fp_list = [], []
        for st in range(0, len(q_items), 256):
            batch = collate_spectra(q_items[st:st+256], device=device)
            zs, fpl = model.encode_spectrum(*batch)
            q_z_list.append(zs.cpu().numpy())
            q_fp_list.append(fpl.cpu().numpy())
        q_z_all = np.concatenate(q_z_list, axis=0)
        q_fp_all = np.concatenate(q_fp_list, axis=0)

    q_z_by_key, q_fp_by_key = {}, {}
    for k, zv, fpv in zip(q_map, q_z_all, q_fp_all):
        q_z_by_key.setdefault(k, []).append(zv)
        q_fp_by_key.setdefault(k, []).append(fpv)
    q_z_mean = {k: np.mean(v, axis=0) / max(1e-8, np.linalg.norm(np.mean(v, axis=0))) for k, v in q_z_by_key.items()}
    q_fp_mean = {k: np.mean(v, axis=0) for k, v in q_fp_by_key.items()}

    # Load v163 exact signals for stacking comparison
    qcache = np.load(MAIN / "artifacts/scratch/class3_query_embeddings.npz", allow_pickle=True)
    v163_sig = {k: np.asarray(v, dtype=np.float64) for k, v in json.loads(str(qcache["v163_sig_json"].item())).items()}
    tail_res = json.loads((ASSETS_ROOT / "artifacts/iter17_tail_20261214/full/result.json").read_text(encoding="utf-8"))
    four_orig = json.loads((ASSETS_ROOT / "artifacts/iter17_local_20261214/scores.json").read_text(encoding="utf-8"))

    by_tier = {t: [r for r in rows if r["tier"] == t] for t in TIERS}
    v163_orders = {}
    for t in TIERS:
        cohort = by_tier[t]
        contenders = []
        for r in cohort:
            mid = r["mid"]
            if mid not in four_orig["mapping"]:
                continue
            idx = four_orig["mapping"][mid]
            if not any(sp["adduct"] in COVERED for sp in spectra_gate[mid.rsplit("_", 1)[0]]):
                pick = challenger(four_orig["slates"][idx], r["ordered_official_keys"][:25], four_orig["scores"][idx])
                if pick is not None:
                    contenders.append((pick[0], pick[1], mid, pick[2]))
        contenders.sort(key=lambda x: (-x[0], -x[1], x[2]))
        chosen = {mid: ci for _, _, mid, ci in contenders[:15]}
        for r in cohort:
            mid = r["mid"]
            keys = list(r["ordered_official_keys"][:25])
            top = list(r["ordered_smiles"][:25])
            if mid in chosen:
                ci = chosen[mid]
                keys = swap(keys, ci)
                top = swap(top, ci)
            if mid in tail_res["mapping"]:
                uid = tail_res["mapping"][mid]
                orig_top = r["ordered_smiles"][:25]
                s2i = {s: ii for ii, s in enumerate(orig_top)}
                sig_cur = np.asarray([v163_sig[uid][s2i[s]] for s in top], float)
                sc = 0.45 * sig_cur - np.log(np.arange(1, len(top) + 1))
                new_ord = [0] + sorted(range(1, len(top)), key=lambda ii: -sc[ii])
                keys = [keys[ii] for ii in new_ord]
                top = [top[ii] for ii in new_ord]
            v163_orders[mid] = (keys, top)

    def eval_fn(score_mode: str, keep1: bool, w_c3: float = 0.20, w_log: float = 0.45):
        out = {}
        for t in TIERS:
            ev_rows = []
            for r in by_tier[t]:
                mid = r["mid"]
                qk = mid.rsplit("_", 1)[0]
                truth = r["truth_official_key14"]
                keys, top = v163_orders[mid]
                if len(top) >= 2:
                    idxs = np.asarray([smi_to_i[s] for s in top], dtype=np.int64)
                    # Class3DualContrastNet cosine + fp bayes
                    c_cos = z_mols[idxs] @ q_z_mean[qk]
                    c_fp = (cand_fp[idxs] @ q_fp_mean[qk]) / cand_fp_sum[idxs]
                    c_comb = z_norm(0.65 * z_norm(c_cos) + 0.35 * z_norm(c_fp))

                    if score_mode == "standalone":
                        sc = c_comb
                    elif score_mode == "v163_plus_c3":
                        if mid in tail_res["mapping"]:
                            uid = tail_res["mapping"][mid]
                            orig_top = r["ordered_smiles"][:25]
                            s2i = {s: ii for ii, s in enumerate(orig_top)}
                            sig_cur = np.asarray([v163_sig[uid][s2i[s]] for s in top], float)
                        else:
                            sig_cur = np.zeros(len(top), float)
                        fused = z_norm((1.0 - w_c3) * sig_cur + w_c3 * c_comb)
                        sc = w_log * fused - np.log(np.arange(1, len(top) + 1))
                    elif score_mode == "base_plus_c3":
                        sc = w_c3 * c_comb - np.log(np.arange(1, len(top) + 1))

                    if keep1 or r["d_max"] >= 0.80:
                        ord_idx = [0] + sorted(range(1, len(top)), key=lambda ii: -sc[ii])
                    else:
                        ord_idx = sorted(range(len(top)), key=lambda ii: -sc[ii])
                    new_keys = [keys[ii] for ii in ord_idx]
                else:
                    new_keys = list(keys)
                rk = new_keys.index(truth) + 1 if truth in new_keys else -1
                ev_rows.append(dict(mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk,
                                    changed=True, eligible=True, stable=not r["raw_identity_changed"],
                                    absent=truth in absent_212))
            out[t] = {
                "all": paired(ev_rows),
                "identity_stable": paired([x for x in ev_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in ev_rows if x["absent"]]),
                "canopus_absent_stable_199": paired([x for x in ev_rows if x["absent"] and x["stable"]]),
            }
        return out

    # Also evaluate 5-fold OOF LogReg stacking: [inv_log_rank, z_v163, c_cos, c_fp]
    all_truths = sorted({r["truth_official_key14"] for r in rows})
    fold_map = {k: i % 5 for i, k in enumerate(all_truths)}

    def eval_oof_stack(keep1: bool):
        recs_by_tier = {}
        for t in TIERS:
            recs = []
            for r in by_tier[t]:
                mid = r["mid"]
                qk = mid.rsplit("_", 1)[0]
                truth = r["truth_official_key14"]
                keys, top = v163_orders[mid]
                if not top:
                    continue
                idxs = np.asarray([smi_to_i[s] for s in top], dtype=np.int64)
                c_cos = z_norm(z_mols[idxs] @ q_z_mean[qk])
                c_fp = z_norm((cand_fp[idxs] @ q_fp_mean[qk]) / cand_fp_sum[idxs])
                if mid in tail_res["mapping"]:
                    uid = tail_res["mapping"][mid]
                    orig_top = r["ordered_smiles"][:25]
                    s2i = {s: ii for ii, s in enumerate(orig_top)}
                    z_v163 = np.asarray([v163_sig[uid][s2i[s]] for s in top], float)
                else:
                    z_v163 = np.zeros(len(top), float)
                inv_log_r = -np.log(np.arange(1, len(top) + 1))
                X = np.column_stack([inv_log_r, z_v163, c_cos, c_fp])
                y = np.array([1 if k == truth else 0 for k in keys], dtype=np.int64)
                recs.append(dict(mid=mid, fold=fold_map[truth], d_max=r["d_max"], truth=truth,
                                 baseline_rank=r["baseline_rank"], stable=not r["raw_identity_changed"],
                                 absent=truth in absent_212, keys=keys, X=X, y=y))
            recs_by_tier[t] = recs

        models_f = {}
        for f in range(5):
            X_tr = np.vstack([rc["X"] for rc in recs_by_tier["D2"] if rc["fold"] != f])
            y_tr = np.concatenate([rc["y"] for rc in recs_by_tier["D2"] if rc["fold"] != f])
            clf = LogisticRegression(C=0.5, max_iter=500).fit(X_tr, y_tr)
            models_f[f] = clf

        out = {}
        for t in TIERS:
            ev_rows = []
            for rc in recs_by_tier[t]:
                sc = models_f[rc["fold"]].decision_function(rc["X"])
                keys = rc["keys"]
                if keep1 or rc["d_max"] >= 0.80:
                    ord_idx = [0] + sorted(range(1, len(keys)), key=lambda ii: -sc[ii])
                else:
                    ord_idx = sorted(range(len(keys)), key=lambda ii: -sc[ii])
                new_keys = [keys[ii] for ii in ord_idx]
                rk = new_keys.index(rc["truth"]) + 1 if rc["truth"] in new_keys else -1
                ev_rows.append(dict(mid=rc["mid"], baseline_rank=rc["baseline_rank"], mist_rank=rk,
                                    changed=True, eligible=True, stable=rc["stable"], absent=rc["absent"]))
            out[t] = {
                "all": paired(ev_rows),
                "identity_stable": paired([x for x in ev_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in ev_rows if x["absent"]]),
                "canopus_absent_stable_199": paired([x for x in ev_rows if x["absent"] and x["stable"]]),
            }
        return out

    results = {}
    for name, fn in [
        ("c3_standalone_r1free", lambda: eval_fn("standalone", False)),
        ("v163_plus_c3_w0.15_keep1", lambda: eval_fn("v163_plus_c3", True, 0.15, 0.45)),
        ("v163_plus_c3_w0.25_keep1", lambda: eval_fn("v163_plus_c3", True, 0.25, 0.45)),
        ("v163_plus_c3_w0.25_r1free_d80", lambda: eval_fn("v163_plus_c3", False, 0.25, 0.45)),
        ("oof_stack_v163_c3_keep1", lambda: eval_oof_stack(True)),
        ("oof_stack_v163_c3_r1free_d80", lambda: eval_oof_stack(False)),
    ]:
        res = fn()
        results[name] = res
        print(f"  {name:30s}: DC={res['DC']['all']['delta_MRR@25']:+.5f} D1={res['D1']['all']['delta_MRR@25']:+.5f} D2={res['D2']['all']['delta_MRR@25']:+.5f} | CA_DC={res['DC']['canopus_absent_212']['delta_MRR@25']:+.5f} CA_D2={res['D2']['canopus_absent_212']['delta_MRR@25']:+.5f}", flush=True)

    out_path = MAIN / "artifacts/validation/swarm_class3_contrastive_20261214.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[{time.time()-t0:.1f}s] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
