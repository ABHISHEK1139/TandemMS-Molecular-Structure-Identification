"""Evaluate Frag25 (MetFrag-lite) synergy with Reranker v2.2 & simulated Parallax swaps on cand_top50_cache.pkl.

Uses the exact Pure-PyTorch v22 scorer deployed in Kaggle v95/v96 (zero PyG dependency,
bitwise-identical to v96), loaded from `artifacts/datasets/casmi26-reranker-v22/reranker_v22_bundle.pt`.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent

ATOM_FDIM = 41
BOND_FDIM = 10
MZ_BIN_MIN = 20.0
COARSE_N_BINS = 1480
COMMON_ATOMIC_NUMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
DEGREES = [0, 1, 2, 3, 4, 5, 6]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
NUM_HS = [0, 1, 2, 3, 4]
ADD_MASS = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823, "[M+K]+": 38.963158,
    "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402,
}


def _one_hot(val, allowed):
    vec = [0.0] * (len(allowed) + 1)
    vec[allowed.index(val) if val in allowed else -1] = 1.0
    return vec


def _atom_feats(atom):
    feats = []
    feats.extend(_one_hot(atom.GetAtomicNum(), COMMON_ATOMIC_NUMS))
    feats.extend(_one_hot(atom.GetTotalDegree(), DEGREES))
    feats.extend(_one_hot(atom.GetFormalCharge(), FORMAL_CHARGES))
    feats.extend(_one_hot(atom.GetHybridization(), HYBRIDIZATIONS))
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.extend(_one_hot(atom.GetTotalNumHs(), NUM_HS))
    feats.append(1.0 if atom.IsInRing() else 0.0)
    return feats


def _bond_feats(bond):
    bt, st = bond.GetBondType(), bond.GetStereo()
    return [
        1.0 if bt == Chem.rdchem.BondType.SINGLE else 0.0,
        1.0 if bt == Chem.rdchem.BondType.DOUBLE else 0.0,
        1.0 if bt == Chem.rdchem.BondType.TRIPLE else 0.0,
        1.0 if bt == Chem.rdchem.BondType.AROMATIC else 0.0,
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
        1.0 if st == Chem.rdchem.BondStereo.STEREONONE else 0.0,
        1.0 if st == Chem.rdchem.BondStereo.STEREOANY else 0.0,
        1.0 if st == Chem.rdchem.BondStereo.STEREOZ else 0.0,
        1.0 if st == Chem.rdchem.BondStereo.STEREOE else 0.0,
    ]


_GRAPH_CACHE: dict = {}
_MASS_CACHE: dict = {}


def smiles_to_graph_and_mass(smi: str):
    if smi not in _GRAPH_CACHE:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
            x[0, 2] = 1.0
            ei = torch.empty((2, 0), dtype=torch.long)
            ea = torch.empty((0, BOND_FDIM), dtype=torch.float32)
            _GRAPH_CACHE[smi] = (x, ei, ea)
            _MASS_CACHE[smi] = None
        else:
            x = torch.tensor([_atom_feats(a) for a in mol.GetAtoms()], dtype=torch.float32)
            eis, eas = [], []
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                bf = _bond_feats(bond)
                eis.extend([[i, j], [j, i]])
                eas.extend([bf, bf])
            ei = torch.tensor(eis, dtype=torch.long).t().contiguous() if eis else torch.empty((2, 0), dtype=torch.long)
            ea = torch.tensor(eas, dtype=torch.float32) if eas else torch.empty((0, BOND_FDIM), dtype=torch.float32)
            _GRAPH_CACHE[smi] = (x, ei, ea)
            _MASS_CACHE[smi] = float(Descriptors.ExactMolWt(mol))
    return _GRAPH_CACHE[smi], _MASS_CACHE[smi]


class PureGINEConv(nn.Module):
    def __init__(self, nn_mod, eps=0.0, edge_dim=128):
        super().__init__()
        self.nn = nn_mod
        self.eps = nn.Parameter(torch.tensor([eps], dtype=torch.float32))
        self.lin = nn.Linear(edge_dim, edge_dim)

    def forward(self, x, edge_index, edge_attr):
        agg = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            agg.index_add_(0, dst, F.relu(x[src] + self.lin(edge_attr)))
        return self.nn((1.0 + self.eps) * x + agg)


class GINEResBlock(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.25):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.conv = PureGINEConv(mlp, edge_dim=hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        return F.gelu(self.bn(self.conv(x, edge_index, edge_attr)) + x)


class PureMoleculeGNN(nn.Module):
    def __init__(self, node_dim=ATOM_FDIM, edge_dim=BOND_FDIM, hidden_dim=128, embed_dim=256, n_layers=4, dropout=0.25):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU())
        self.layers = nn.ModuleList([GINEResBlock(hidden_dim=hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim * 2), nn.BatchNorm1d(embed_dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x, edge_index, edge_attr, batch_vec, bsz):
        h = self.node_proj(x)
        ea = self.edge_proj(edge_attr) if edge_attr.size(0) > 0 else torch.zeros((0, 128), device=x.device)
        for layer in self.layers:
            h = layer(h, edge_index, ea)
        h_sum = torch.zeros((bsz, h.size(1)), dtype=h.dtype, device=h.device)
        h_sum.index_add_(0, batch_vec, h)
        cnt = torch.zeros((bsz, 1), dtype=h.dtype, device=h.device)
        cnt.index_add_(0, batch_vec, torch.ones((h.size(0), 1), dtype=h.dtype, device=h.device))
        h_mean = h_sum / cnt.clamp_min(1.0)
        return F.normalize(self.projection(torch.cat([h_sum, h_mean], dim=1)), p=2, dim=1)


class ResBlock1D(nn.Module):
    def __init__(self, channels=128, kernel_size=5, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        return F.gelu(self.bn2(self.conv2(F.gelu(self.bn1(self.conv1(x))))) + x)


class SpectrumEncoder(nn.Module):
    def __init__(self, input_dim=COARSE_N_BINS + 3, embed_dim=256, hidden_channels=128, n_blocks=4, dropout=0.1):
        super().__init__()
        self.bin_dim = COARSE_N_BINS
        self.meta_dim = input_dim - COARSE_N_BINS
        self.stem = nn.Sequential(
            nn.Conv1d(1, hidden_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_channels), nn.GELU(), nn.MaxPool1d(4),
        )
        blocks = []
        for i in range(n_blocks):
            blocks.append(ResBlock1D(hidden_channels, kernel_size=5, dilation=2 ** i))
            if i < n_blocks - 1:
                blocks.append(nn.MaxPool1d(2))
        self.res_blocks = nn.Sequential(*blocks)
        self.meta_mlp = nn.Sequential(nn.Linear(self.meta_dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.projection = nn.Sequential(
            nn.Linear(hidden_channels + 64, embed_dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x):
        bins, meta = x[:, : self.bin_dim], x[:, self.bin_dim :]
        h = self.res_blocks(self.stem(bins.unsqueeze(1)))
        h_pool = h.mean(dim=2) + h.max(dim=2)[0]
        return F.normalize(self.projection(torch.cat([h_pool, self.meta_mlp(meta)], dim=1)), p=2, dim=1)


class CrossModalRerankerV2(nn.Module):
    def __init__(self, embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.25):
        super().__init__()
        in_dim = embed_dim * 4 + 1 + evidence_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_spec, z_mol, morgan_sim, evidence_feats):
        if z_spec.dim() == 2 and z_spec.size(0) == 1 and z_mol.size(0) > 1:
            z_spec = z_spec.expand(z_mol.size(0), -1)
        if morgan_sim.dim() == 1:
            morgan_sim = morgan_sim.unsqueeze(-1)
        x = torch.cat([z_spec, z_mol, z_spec * z_mol, torch.abs(z_spec - z_mol), morgan_sim, evidence_feats], dim=-1)
        return self.mlp(x).squeeze(-1)


def _coarse_bins(mzs: np.ndarray, ints: np.ndarray) -> np.ndarray:
    vec = np.zeros(COARSE_N_BINS, dtype=np.float32)
    if mzs.size > 0:
        idx = ((mzs - MZ_BIN_MIN) / 1.0).astype(np.int64)
        v = (idx >= 0) & (idx < COARSE_N_BINS)
        np.maximum.at(vec, idx[v], ints[v].astype(np.float32))
    return vec


def score_v22(spec_enc, mol_enc, reranker, q_df_sub: pd.DataFrame, smis: list[str], dev: torch.device) -> np.ndarray:
    qrows = []
    for r in q_df_sub.itertuples(index=False):
        prec = float(r.precursor_mz)
        ion_str = str(getattr(r, "ionization_mode", "positive")).lower()
        ion_val = 1.0 if "pos" in ion_str else -1.0
        add_str = str(getattr(r, "adduct", "[M+H]+" if ion_val > 0 else "[M-H]-"))
        nm = prec - ADD_MASS.get(add_str, 1.007276 if ion_val > 0 else -1.007276)
        ce_raw = getattr(r, "collision_energy_ev", 30.0)
        if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0:
            ce_val = float(np.mean(ce_raw))
        elif isinstance(ce_raw, (int, float, np.floating)) and np.isfinite(ce_raw):
            ce_val = float(ce_raw)
        else:
            ce_val = 30.0
        m = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        binned = _coarse_bins(m[ok], it[ok])
        meta = np.array([prec / 1000.0, ion_val, ce_val / 100.0], dtype=np.float32)
        qrows.append((np.concatenate([binned, meta]), prec, ion_val, nm))

    spec_np = np.stack([q[0] for q in qrows], axis=0)
    prec_mz = float(np.median([q[1] for q in qrows]))
    ion_val = float(qrows[0][2])
    target_nm = float(np.median([q[3] for q in qrows]))

    xs, eis, eas, bvecs, evs = [], [], [], [], []
    offset = 0
    for idx, smi in enumerate(smis):
        (x, ei, ea), cmass = smiles_to_graph_and_mass(smi)
        n_a = x.size(0)
        xs.append(x)
        if ei.numel() > 0:
            eis.append(ei + offset)
            eas.append(ea)
        bvecs.append(torch.full((n_a,), idx, dtype=torch.long))
        offset += n_a
        ev = np.zeros(10, dtype=np.float32)
        ev[3] = 0.60
        if cmass is not None and cmass > 1.0 and target_nm > 1.0:
            ppm_prec = abs(prec_mz - (cmass + (1.007276 if ion_val > 0 else -1.007276))) / cmass * 1e6
            ppm_nm = abs(cmass - target_nm) / target_nm * 1e6
            ev[6] = min(1.0, max(0.0, ppm_prec / 20.0))
            ev[7] = 1.0 if ppm_prec <= 20.0 else 0.5
            ev[9] = 1.0 if ppm_nm <= 5.0 else 0.0
        else:
            ev[7], ev[9] = 1.0, 1.0
        ev[8] = prec_mz / 1000.0
        evs.append(ev)

    with torch.inference_mode():
        z_specs = spec_enc(torch.from_numpy(spec_np).to(dev))
        z_spec = F.normalize(z_specs.mean(dim=0, keepdim=True), p=2, dim=1)
        bx = torch.cat(xs, dim=0).to(dev)
        bei = (torch.cat(eis, dim=1) if eis else torch.empty((2, 0), dtype=torch.long)).to(dev)
        bea = (torch.cat(eas, dim=0) if eas else torch.empty((0, BOND_FDIM), dtype=torch.float32)).to(dev)
        bb = torch.cat(bvecs, dim=0).to(dev)
        morgans_t = torch.zeros((len(smis), 1), dtype=torch.float32, device=dev)
        ev_t = torch.from_numpy(np.stack(evs, axis=0)).to(dev)
        z_mols = mol_enc(bx, bei, bea, bb, len(smis))
        return reranker(z_spec.expand(len(smis), -1), z_mols, morgans_t, ev_t).cpu().numpy()


def eval_perm(rows: list[dict], get_order_fn, label: str, base_mrr: float | None = None) -> dict:
    ranks = []
    r1_res, r1_dmg, r2to1, r3to1 = 0, 0, 0, 0
    for r in rows:
        keys, tk = r["keys"], r["tk"]
        if not keys:
            ranks.append(-1)
            continue
        br = keys.index(tk) + 1 if tk in keys else -1
        perm = get_order_fn(r)
        new_keys = [keys[i] for i in perm] + [k for j, k in enumerate(keys) if j not in set(perm)]
        nr = new_keys.index(tk) + 1 if tk in new_keys else -1
        ranks.append(nr)
        if br > 1 and nr == 1:
            r1_res += 1
            if br == 2:
                r2to1 += 1
            elif br == 3:
                r3to1 += 1
        elif br == 1 and nr > 1:
            r1_dmg += 1

    mrr = float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in ranks]))
    r1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks]))
    r5 = float(np.mean([1.0 if 1 <= r <= 5 else 0.0 for r in ranks]))
    r25 = float(np.mean([1.0 if 1 <= r <= 25 else 0.0 for r in ranks]))
    out = {
        "label": label,
        "mrr25": round(mrr, 4),
        "r1": round(r1, 4),
        "r5": round(r5, 4),
        "r25": round(r25, 4),
        "rescues_1": r1_res,
        "rescues_2to1": r2to1,
        "rescues_3to1": r3to1,
        "damages_1": r1_dmg,
    }
    if base_mrr is not None:
        out["delta"] = round(mrr - base_mrr, 4)
    return out


def sim_parallax_order(r: dict) -> list[int]:
    """Simulate parallax_physical adjacent-swap + thresholded rule on top-25."""
    n = min(25, len(r["keys"]))
    if n <= 2 or "frag25" not in r:
        return list(range(n))
    f = np.asarray(r["frag25"][:n], dtype=np.float32)
    res = list(range(n))
    if not np.isfinite(f[0]):
        return res
    swaps = 0
    for pos in range(1, min(9, n - 1)):
        prev_i, next_i = res[pos], res[pos + 1]
        if np.isfinite(f[next_i]) and np.isfinite(f[prev_i]) and (f[next_i] - f[prev_i] >= 0.085):
            res[pos], res[pos + 1] = res[pos + 1], res[pos]
            swaps += 1
            if swaps >= 2:
                break
    return res


def z_vec(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return np.zeros_like(arr)
    fill = np.where(ok, arr, float(np.nanmean(arr[ok])))
    sd = float(np.std(fill))
    if sd < 1e-6:
        return np.zeros_like(arr)
    return (fill - float(np.mean(fill))) / sd


def main() -> None:
    t0 = time.monotonic()
    holdout_dir = ROOT / "artifacts" / "timstoof_holdout"
    with open(holdout_dir / "cand_top50_cache.pkl", "rb") as f:
        rows = pickle.load(f)
    q_df = pd.read_parquet(holdout_dir / "queries.parquet")
    q_groups = {str(k): g for k, g in q_df.groupby("molecule_id", sort=False)}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(
        ROOT / "artifacts" / "datasets" / "casmi26-reranker-v22" / "reranker_v22_bundle.pt",
        map_location=dev,
        weights_only=False,
    )
    spec_enc = SpectrumEncoder(embed_dim=256).to(dev).eval()
    spec_enc.load_state_dict(bundle["spec_encoder_state_dict"])
    mol_enc = PureMoleculeGNN(embed_dim=256, hidden_dim=128, dropout=0.25).to(dev).eval()
    mol_enc.load_state_dict(bundle["mol_encoder_state_dict"])
    reranker = CrossModalRerankerV2(embed_dim=256, hidden_dim=256, dropout=0.25).to(dev).eval()
    reranker.load_state_dict(bundle["reranker_state_dict"])

    for r in rows:
        n = min(25, len(r["smis"]))
        r["parallax_perm"] = sim_parallax_order(r)
        if n <= 1 or r["mid"] not in q_groups:
            r["v22"] = np.zeros(n, dtype=np.float32)
            continue
        r["v22"] = score_v22(spec_enc, mol_enc, reranker, q_groups[r["mid"]], r["smis"][:n], dev)

    base = eval_perm(rows, lambda r: list(range(min(25, len(r["keys"])))), "Baseline (top-25)")
    bmrr = base["mrr25"]
    arms = [base, eval_perm(rows, lambda r: r["parallax_perm"], "SimParallax (2adj >=0.085)", bmrr)]

    def make_fn(w_v22: float, w_frag: float, r1_gate: float | None = None, frag_min: float = 0.0, after_parallax: bool = False):
        def _fn(r):
            perm0 = r["parallax_perm"] if after_parallax else list(range(min(25, len(r["keys"]))))
            n = len(perm0)
            if n <= 1:
                return perm0
            prior = np.array([1.0 / (3.0 + i) for i in range(n)], dtype=np.float32)
            v22_ord = r["v22"][perm0] if len(r["v22"]) >= n else np.zeros(n, dtype=np.float32)
            frag_ord = np.asarray(r["frag25"], dtype=np.float32)[perm0] if "frag25" in r and len(r["frag25"]) >= n else np.full(n, np.nan)
            fused = z_vec(prior) + w_v22 * z_vec(v22_ord) + w_frag * z_vec(frag_ord)

            if r1_gate is None or r.get("d_max", 0.0) >= 0.825:
                sub_order = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            else:
                best = int(np.argmax(fused))
                ok_frag = (not np.isfinite(frag_ord[best])) or float(frag_ord[best]) >= frag_min
                if best != 0 and ok_frag and (fused[best] - fused[0] > r1_gate):
                    sub_order = [best] + [i for i in np.argsort(-fused, kind="mergesort") if i != best]
                else:
                    sub_order = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            return [perm0[i] for i in sub_order]
        return _fn

    arms.append(eval_perm(rows, make_fn(0.75, 0.0, None, after_parallax=False), "v22_only (rrf3, lam=0.75, R2-25)", bmrr))
    arms.append(eval_perm(rows, make_fn(0.75, 0.0, None, after_parallax=True), "Parallax->v22_only (R2-25)", bmrr))
    for w_f in [0.35, 0.50, 0.75, 1.00]:
        arms.append(eval_perm(rows, make_fn(0.75, w_f, None, after_parallax=False), f"v22(0.75)+Frag25(r2_25, w={w_f})", bmrr))
        arms.append(eval_perm(rows, make_fn(0.75, w_f, None, after_parallax=True), f"Parallax->v22(0.75)+Frag25(r2_25, w={w_f})", bmrr))
    for w_f in [0.50, 0.75, 1.00]:
        for gate in [1.0, 1.25, 1.50]:
            arms.append(eval_perm(rows, make_fn(0.75, w_f, gate, frag_min=0.25, after_parallax=True), f"Parallax->v22(0.75)+Frag25(w={w_f}, mg={gate})", bmrr))

    for a in arms:
        print(a)
    out = ROOT / "artifacts" / "validation" / "frag25_v22_synergy.json"
    out.write_text(json.dumps({"n": len(rows), "elapsed_s": round(time.monotonic() - t0, 1), "arms": arms}, indent=2))
    print(f"Done in {time.monotonic()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
