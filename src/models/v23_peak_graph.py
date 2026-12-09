"""High-Resolution Peak-Token Transformer + 2D Pure-PyTorch GINE Graph Dual-Encoder (v23).

Self-contained (zero PyG dependency) for offline Kaggle training and inference:
- Spectrum side: Continuous MS/MS peak tokens (m/z, sqrt(I), log1p(100*I), neutral loss),
  14-scale Fourier sinusoidal m/z embeddings (4x finer mass-defect phase than 10-scale),
  instrument/timsTOF + precursor + collision energy metadata MLP, adduct embedding,
  and a 4-layer TransformerEncoder predicting both L2-normalized embedding `z_spec`
  and 4,263-bit multi-scale fingerprint logits (Morgan-r2 2048 + Morgan-r3 2048 + MACCS 167).
- Molecule side: Residual fusion of a Multi-Scale Fingerprint MLP (4263 bits) and
  a 4-layer Pure-PyTorch GINEConv 2D molecular graph encoder (sum + mean pooling).
- CSR bitpacked graph storage: stores 41-bit atom masks in int64 and 10-bit bond masks
  in uint16 (~300 MB RAM for all ~285K molecules, <2 ms GPU batch unpacking).
"""
from __future__ import annotations

import ast
import json
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FP_BITS_R2 = 2048
FP_BITS_R3 = 2048
FP_BITS_MACCS = 167
FP_TOTAL_BITS = FP_BITS_R2 + FP_BITS_R3 + FP_BITS_MACCS  # 4263
FP_PACKED_BYTES = (FP_TOTAL_BITS + 7) // 8  # 533

ATOM_FDIM = 41
BOND_FDIM = 10
MAX_PEAKS = 96

ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+FA-H]-",
    "[M+CH2O2-H]-",
    "[M+H-H2O]+",
    "[2M+Na]+",
    "[2M+H]+",
    "[2M-H]-",
    "[M+2H]2+",
    "[M-2H]2-",
]


def parse_array_value(x) -> np.ndarray:
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(",", " ").split()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def featurize_peaks(mzs, intensities, precursor: float, max_peaks: int = MAX_PEAKS) -> tuple[np.ndarray, int]:
    mz = parse_array_value(mzs)
    it = parse_array_value(intensities)
    if len(mz) != len(it):
        raise ValueError("Peak and intensity lengths differ")
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        raise ValueError("No valid peaks")
    ix = np.argsort(-it, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind="stable")]
    mz, it = mz[ix], it[ix]
    it = it / max(float(it.max()), 1e-12)
    out = np.zeros((max_peaks, 4), np.float32)
    out[: len(mz)] = np.stack(
        [
            mz / 1000.0,
            np.sqrt(it),
            np.log1p(100.0 * it) / np.log(101.0),
            (float(precursor) - mz) / 1000.0,
        ],
        axis=1,
    )
    return out, int(len(mz))


def featurize_metadata(
    precursor: float,
    adduct: str,
    mode: str,
    ce,
    instrument_type: str = "timsTOF",
) -> tuple[np.ndarray, int]:
    try:
        a = parse_array_value(ce)
        a = a[np.isfinite(a)]
        ev = float(a.mean()) if len(a) else 0.0
        known = float(len(a) > 0)
    except (ValueError, TypeError):
        ev, known = 0.0, 0.0
    mstr = str(mode).lower()
    if mstr in ("positive", "pos", "1", "+"):
        pol = 1.0
    elif mstr in ("negative", "neg", "-1", "-"):
        pol = -1.0
    elif str(adduct).endswith("+"):
        pol = 1.0
    elif str(adduct).endswith("-"):
        pol = -1.0
    else:
        pol = 0.0
    is_tims = 1.0 if "timstof" in str(instrument_type).lower() else 0.0
    meta = np.array(
        [float(precursor) / 1000.0, np.clip(ev, 0.0, 500.0) / 100.0, known, pol, is_tims],
        dtype=np.float32,
    )
    add_str = str(adduct)
    add_id = ADDUCTS.index(add_str) + 1 if add_str in ADDUCTS else 0
    return meta, add_id


def pack_bits(arr_u8: np.ndarray) -> np.ndarray:
    """Pack binary 0/1 uint8 matrix (..., D) into packed uint8 bytes."""
    return np.packbits(arr_u8.astype(np.uint8), axis=-1, bitorder="little")


def unpack_bits(packed: np.ndarray, n_bits: int) -> np.ndarray:
    """Unpack uint8 bytes (..., ceil(D/8)) back into binary float32 (..., D)."""
    unpacked = np.unpackbits(packed, axis=-1, bitorder="little")
    return unpacked[..., :n_bits].astype(np.float32)


def featurize_structure_v23(smiles: str) -> tuple[str, str, str, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute canonical key14, formula, mass, packed multi-FP, and bitpacked 2D CSR graph arrays.

    Returns:
        (key14, can_smiles, formula, exact_mass, fp_packed, node_masks_i64, edge_u_u16, edge_v_u16, edge_masks_u16)
    """
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    COMMON_ATOMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
    DEGREES = [0, 1, 2, 3, 4, 5, 6]
    CHARGES = [-2, -1, 0, 1, 2]
    HYBS = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    NUM_HS = [0, 1, 2, 3, 4]

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("Invalid SMILES")
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        raise ValueError("No InChIKey")
    can_smi = Chem.MolToSmiles(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mass = float(rdMolDescriptors.CalcExactMolWt(mol))

    g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS_R2)
    g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_BITS_R3)
    fp_r2 = g_r2.GetFingerprintAsNumPy(mol).astype(np.uint8)
    fp_r3 = g_r3.GetFingerprintAsNumPy(mol).astype(np.uint8)
    fp_maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)[:FP_BITS_MACCS]
    fp_full = np.concatenate([fp_r2, fp_r3, fp_maccs], axis=0)
    fp_packed = pack_bits(fp_full)

    # Atom 41-bit masks stored as int64 (bits 0..40 safely fit below sign bit 63)
    def _oh_idx(val, allowed):
        return allowed.index(val) if val in allowed else len(allowed)

    n_masks = np.zeros(mol.GetNumAtoms(), dtype=np.int64)
    for idx, atom in enumerate(mol.GetAtoms()):
        m = 0
        off = 0
        m |= 1 << (off + _oh_idx(atom.GetAtomicNum(), COMMON_ATOMS)); off += len(COMMON_ATOMS) + 1
        m |= 1 << (off + _oh_idx(atom.GetTotalDegree(), DEGREES)); off += len(DEGREES) + 1
        m |= 1 << (off + _oh_idx(atom.GetFormalCharge(), CHARGES)); off += len(CHARGES) + 1
        m |= 1 << (off + _oh_idx(atom.GetHybridization(), HYBS)); off += len(HYBS) + 1
        if atom.GetIsAromatic():
            m |= 1 << off
        off += 1
        m |= 1 << (off + _oh_idx(atom.GetTotalNumHs(), NUM_HS)); off += len(NUM_HS) + 1
        if atom.IsInRing():
            m |= 1 << off
        n_masks[idx] = m

    if len(n_masks) == 0:
        n_masks = np.array([1 << 2], dtype=np.int64)

    eu, ev, em = [], [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        bm = 0
        if bt == Chem.rdchem.BondType.SINGLE:
            bm |= 1 << 0
        elif bt == Chem.rdchem.BondType.DOUBLE:
            bm |= 1 << 1
        elif bt == Chem.rdchem.BondType.TRIPLE:
            bm |= 1 << 2
        elif bt == Chem.rdchem.BondType.AROMATIC:
            bm |= 1 << 3
        if bond.GetIsConjugated():
            bm |= 1 << 4
        if bond.IsInRing():
            bm |= 1 << 5
        st = bond.GetStereo()
        if st == Chem.rdchem.BondStereo.STEREONONE:
            bm |= 1 << 6
        elif st == Chem.rdchem.BondStereo.STEREOANY:
            bm |= 1 << 7
        elif st == Chem.rdchem.BondStereo.STEREOZ:
            bm |= 1 << 8
        elif st == Chem.rdchem.BondStereo.STEREOE:
            bm |= 1 << 9
        eu.extend([i, j])
        ev.extend([j, i])
        em.extend([bm, bm])

    edge_u = np.asarray(eu, dtype=np.uint16)
    edge_v = np.asarray(ev, dtype=np.uint16)
    edge_m = np.asarray(em, dtype=np.uint16)
    return key, can_smi, formula, mass, fp_packed, n_masks, edge_u, edge_v, edge_m


class PureGINEConv(nn.Module):
    """Bitwise-exact pure-PyTorch GINEConv with learnable eps."""

    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.nn = mlp
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg = F.relu(x[src] + edge_attr)
            out.index_add_(0, dst, msg)
        return self.nn((1.0 + self.eps) * x + out)


class PureGINEResBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.conv = PureGINEConv(mlp)
        self.bn = nn.BatchNorm1d(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.bn(self.conv(x, edge_index, edge_attr)) + x)


class PureMoleculeGraphEncoder(nn.Module):
    """Pure-PyTorch 4-layer GINE encoder with dual sum + mean pooling."""

    def __init__(self, hidden_dim: int = 128, embed_dim: int = 256, n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(ATOM_FDIM, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(BOND_FDIM, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU())
        self.layers = nn.ModuleList([PureGINEResBlock(hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim * 2),
            nn.BatchNorm1d(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        h = self.node_proj(x)
        ea = self.edge_proj(edge_attr) if edge_attr.numel() > 0 else torch.empty((0, h.size(-1)), device=h.device, dtype=h.dtype)
        for layer in self.layers:
            h = layer(h, edge_index, ea)
        sum_p = torch.zeros((num_graphs, h.size(-1)), device=h.device, dtype=h.dtype)
        sum_p.index_add_(0, batch, h)
        cnt = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        cnt.index_add_(0, batch, torch.ones((h.size(0), 1), device=h.device, dtype=h.dtype))
        mean_p = sum_p / cnt.clamp_min(1.0)
        return self.head(torch.cat([sum_p, mean_p], dim=-1))


class PeakGraphScorerV23(nn.Module):
    """v23 High-Res Peak-Token Transformer + 2D GINE Graph + Multi-Scale FP Scorer."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg["width"])
        n_freq = int(cfg.get("n_freq", 14))
        self.register_buffer("freq", (2.0 ** torch.arange(n_freq).float()))
        self.register_buffer("atom_shifts", torch.arange(ATOM_FDIM, dtype=torch.int64))
        self.register_buffer("bond_shifts", torch.arange(BOND_FDIM, dtype=torch.int32))
        peak_in = 4 + 4 * n_freq  # 4 + 56 = 60 for n_freq=14
        self.peak = nn.Linear(peak_in, d)
        self.meta = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(len(ADDUCTS) + 1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d,
            int(cfg["heads"]),
            d * 4,
            float(cfg["dropout"]),
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, int(cfg["layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        emb = int(cfg["embedding"])
        self.spec_projection = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, int(cfg["fp_bits"]))

        self.mol_fp = nn.Sequential(
            nn.Linear(int(cfg["fp_bits"]), 640),
            nn.GELU(),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(640, emb),
        )
        self.mol_gnn = PureMoleculeGraphEncoder(
            hidden_dim=int(cfg.get("gnn_hidden", 128)),
            embed_dim=emb,
            n_layers=int(cfg.get("gnn_layers", 4)),
            dropout=float(cfg["dropout"]),
        )
        self.graph_gate = nn.Parameter(torch.tensor(0.5))

    def encode_spectra(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], dim=-1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], dim=1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def unpack_graph_masks(
        self,
        node_masks: torch.Tensor,
        edge_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gx = ((node_masks.unsqueeze(-1) >> self.atom_shifts) & 1).float()
        if edge_masks.numel() > 0:
            gea = ((edge_masks.to(torch.int32).unsqueeze(-1) >> self.bond_shifts) & 1).float()
        else:
            gea = torch.empty((0, BOND_FDIM), device=node_masks.device, dtype=torch.float32)
        return gx, gea

    def encode_molecules(
        self,
        fp: torch.Tensor,
        gx: torch.Tensor,
        edge_index: torch.Tensor,
        gea: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        z_fp = self.mol_fp(fp)
        z_gnn = self.mol_gnn(gx, edge_index, gea, batch, fp.size(0))
        return F.normalize(z_fp + self.graph_gate * z_gnn, dim=-1)
