# -*- coding: utf-8 -*-
"""CASMI26 v23 Training Kernel: High-Res Peak-Token Transformer + 2D GINE Graph + Multi-FP."""
from __future__ import annotations

import ast
import collections
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

T0 = time.time()


def log(*a):
    print(*a, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log(f"HEARTBEAT {round(time.time() - T0)}s")


threading.Thread(target=heartbeat, daemon=True).start()

log("ENV python", sys.version.split()[0], "| torch", torch.__version__,
    "| cuda", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")

try:
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    wh = sorted(Path("/kaggle/input").rglob("rdkit-*.whl"))
    assert wh, "rdkit wheel dataset not attached"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wh[0].parent), "rdkit==2026.03.3"], check=True)
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.*")
log("RDKit", rdBase.rdkitVersion)

# ===== EMBEDDED MODEL MODULE: src/models/v23_peak_graph.py =====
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

# ===== END EMBEDDED MODEL MODULE =====

HOLDOUT_EXCLUDE_KEYS = set(["AAZAISAKIQHWME", "ACPKASVKHLSTEZ", "AFNXVDDFPXGZJI", "AHEAZLZWNZWTRE", "AHLISSOMTPVDSB", "AHSCPFJTOKRTJP", "AHVVJILLZANVLP", "AIBRWMIDHXEICP", "AJNKWAOXAORSRU", "AKDDYKCMRFTCTO", "ALGMODMFCDDQQM", "AMJDZMOWRPFESG", "AQJKGJFHXCCNIJ", "ATUPCQZMDPBUMW", "AVSOPTXQVKMJSH", "AXMWTEICYNAPIZ", "AYDPECUOCCTWKL", "AYSJOLSDAFFRNB", "AZKRYEKASGZONM", "BCQJJHLJBCHAAO", "BGBRBGOPBVYVMW", "BIVSOOSALKDOMJ", "BJNOMSZIXXSOJH", "BKAWKEHLZRWHMQ", "BLLHAXTYFFYQOA", "BOGNUCTXVHVURS", "BPCJWLYWEUPZDU", "BQUSKKRSTPKGGF", "BYDAKHMSVQSCTD", "BYQHMQDGOWLYLR", "BYYAWZWVVHJNPB", "CAFVSUHMJAFBLK", "CBPBYMOXRSAFEN", "CFDJUZWDJXPDIK", "CHPTVUYVEFXZFG", "CHXHHJKOVNMDSD", "CHYKSUVIKKTEOF", "CKNHIMLPRIFPDY", "CLQXRWBZWFWDAU", "CLSOSLTVHUNLML", "CNCZVEAFHKNHAP", "CONKBATVAQPGTL", "COUXVRRLOCOTNG", "CSFJOEAGQKDBLU", "CUQVLMQIRZXCJH", "CWZPJRODUAGLMY", "CYNRGORMVRWSMU", "CYOMYVFGBGMWGK", "CYTDQSXPKOJEMX", "CZBPFKZOESMJGK", "DBAMODYJMVOCQL", "DBGNDKIHYQOOAR", "DCVGCVSAOFIHBH", "DDRMBIARGNZMEP", "DDSAJMFCFLUONW", "DFHCEVFCXZNBGN", "DHLDWIUCEYYQPG", "DJFVHIBMSANUJE", "DJHMTEFNMTXPER", "DJZDUWHZWNXCDO", "DKKDYDMGIAZWGZ", "DKKVZNGNAWQDBM", "DKYJXCCTHRTVAK", "DLFAWHRAMKYPFE", "DMCLXZMIIKHRJJ", "DOPLWVQGWPWGGP", "DREOHGSKODHJIR", "DRMDYYPDNWTTTJ", "DVKVUUTVVGIEJH", "DWAVOMRLWOMLTM", "DYCKSENIAXTDLM", "DZDUQEXDHZERDQ", "DZJAPNLLOVYFMH", "FBBAUZJKDBWPOO", "FCEKTSDIQWDHTH", "FFJXPSOYTVVLRP", "FHVFEOVVRLNTGA", "FJBCTMSLHDCYEO", "FJMMENHTQLPVFH", "FKEADTLSQMFRJT", "FPYVCHYPNKBEIC", "FQGFZQMDURTSMY", "FTQDAHBYJMISEI", "FTRDISBVKDDION", "FUSUXSKWZZHIQS", "FWSOFAGDMUDBPG", "FYIWVVBLOBZFPA", "FYOYKLBAMOZJLG", "GBVBGVGDDHIXCQ", "GCIOCCXDZHETPN", "GFIXYROLBNRDRS", "GFNHHMJCYDXCRJ", "GGKBSRRJXMKORM", "GHHKQRMRVYNIFZ", "GKHONPSIFPIQGN", "GKQRWXFTRADKPW", "GLNCINUQKBRZRG", "GMXCAYIEVNGFFF", "GUWBEBCTJODWOC", "GXOXPFDWDWEGIQ", "GYIJWVULOFGDEJ", "GZJTTYMAUXIPSC", "HAQRHOGMSIKZGJ", "HBEPPIMRFSXPQF", "HEHWDFIABMGAFJ", "HFBYUYZVUPRSSR", "HFRJDMAUQDAAFA", "HHRROUXUTVZBGP", "HJQVLLXUJWZFHS", "HNILEHLZBLEYHY", "HPNYGNIDUUGFIH", "HQNYECCFWIJVKI", "HTBSLUZKZOWARJ", "HUBOCQDNBWWHHG", "HURQKWBWNBLAPQ", "HVOKERXHXRJPOX", "HWANPMWPFOEDTG", "HXUUETRBUXVPHB", "IBMIJVAYCPIQAA", "IDKCRZJYPYQFAT", "IHALIUJRJXJCFV", "IJSFZOFWJUVDQH", "IMMWGOVHDJYTIU", "IMWFZXZMJXUOGZ", "IQMDVCCCJZYEHP", "ISTJTOIHMXGHFO", "ITFJVHMOBKOTNI", "IVOVFHSFVMRTES", "IWCGYACYPMWTNY", "IXBFJBAIMOSSEF", "IXXHNWRRJMFPFU", "JAEOTEOWYNAIKV", "JFCDCQIZPAGIDJ", "JGBAEELUIGHVPW", "JGKFUFVFJQHJKJ", "JITODRQPZSFVQZ", "JKAMBCQHTLZBAA", "JLNOMGMCPNCILF", "JNXHVUCRNRQLPL", "JRVFGJBDSZJHLD", "JRZCUVYNVFIQEB", "JTFGTWDFDRRWDT", "JUNOFNQSDAPARX", "JUWNKEDEEVZFOO", "JXLHUXSDIWOUSO", "JXPQPDGHJAXGRZ", "KASJGAITDUWBOK", "KAZJXSRRMTWPMA", "KCRVFIAEXNRHEV", "KDNFSCAROSHBMZ", "KDWHXLKZCFGNSA", "KFEVZJHQRPGCDZ", "KHKLOMCFABLODL", "KJGBDZPGLMRZGZ", "KJKPHBODIFHIDD", "KKBFTDSFXUMRJE", "KRVLMPXEZIRDFS", "KSQGVWIXEZIZQN", "KVFQIZYIYQQDHN", "KXRLLJHKTKMGML", "LBHDUSIBEIUYHI", "LBYIJBCQFCKNFR", "LCCVTHAMZSZEDP", "LETYOLGIKPVVQQ", "LGBDUIMGHDCTCG", "LGRUJXRCPMIXLR", "LKBCXZXZASTDLX", "LNUXYOHMUKXESH", "LQYZYYQZHCRJPU", "LTYCNXYHHDXMTM", "LUXPSWYKWYNMPX", "LVDUPMTXVPOACT", "LXRATIWVTGANOC", "LXYSLMZSCRNMCP", "LXZGBOMDIVOFLW", "LZYIVHTZCVMFKH", "MAFLDCDJOIWZRD", "MASXYRQVXQYSKG", "MBHLHDDUTPWARB", "MDIZTQAGCINSKS", "MDYDZLZFSVXLHG", "MECPFLQMBYKKDB", "MGXPSPZXRABONO", "MJAOTWIJEKQMEE", "MJCPAFHYMUDOOG", "MJIQCWFIQHDLQU", "MKPRWEHRUOMYMM", "MMFHOUZZGBUJPR", "MMMQHYPJGZLGJD", "MOUFPHPDXVJTRY", "MQOIESFQQBBYPT", "MQVUBBYOTQMTAO", "MRKXKHZMHYIVBU", "MWLIOJDILIYQLS", "MXAGTDMCCXXNEX", "NAZBCIMKYMEMMA", "NFUQONYUKOTSLC", "NGUXHRYAUPDRMO", "NGWJEBJNIRTCJA", "NLCZXVNEGSIJRC", "NLQRPEYLNKSNLB", "NOCFUJFJKCCSBZ", "NPDWBZSXWCPOSL", "NPURBVUKRNOYGL", "NRQGTHJUJFSLSH", "NTKWRLGZKOGFEI", "NTUTUMZQJDLCLP", "NZJAQERJINNSCE", "OAKSSTYOLURQKC", "OASVZNJHXCDVEL", "OCUREAFZQVZRBO", "OFELYNXSFRZFKO", "OFLGYZZYBIOQRE", "OFMHXESDQLCXJV", "OFUFNISOCUDUGP", "OGHJELWKUVAFID", "OHBWEAHLHDWLIO", "OIMCJVMQMQWXAJ", "OKIJSQZYFLGYJG", "ONOXBWWQBNQCKB", "ONSHYUWAZYBLLT", "OOSPHXKLWAHJJU", "OQAJZUBAQIUZGU", "OUXYSUFNTTWYKV", "OVKXGMPLASQLGH", "OVOGYCNWDSPEMX", "OXYYEZUJDGYEDN", "OYGIBOASMRUXDQ", "PADGTFNRXWFHDQ", "PARQDAHLEXSOQD", "PASUKYTYENXTLO", "PBRAURXOQRKSEJ", "PCKJDTWZKPAWBA", "PEXRMZWDZIZFQH", "PJCGAUFFICCVBZ", "PLEWIGRHGDXQIC", "PNJJKPFFJQFERM", "PORCKSLAARFLEL", "PPTCTQPRWJEMLO", "PRKSRIRPFAOWNK", "PRZQYMDKMBHULT", "PTDCNXMHYOHYKE", "PVYZVSMNCHBXDV", "PWBVRPCJSAMOQM", "PWSBIUNLZFNYRM", "PZIHVDGCHGGSDT", "PZMRPHHFQULKEZ", "QBQJDRXODGHQLG", "QCUXIUCOOIPXEB", "QEQFFXHZGTZPTA", "QHPUUEBBDZFKOK", "QLOMDNLPCUFVEM", "QMBLIBCXRJSZRT", "QMHWQZORLCDJAO", "QNQVENDNLFVTSG", "QPFWLEQSUVLMFQ", "QPVGIWUFFRWHRQ", "QQVUUAWBCJZMPG", "QRSGEQNNOIOJFV", "QSJMTZAXHNYVOC", "QTRLLEGRVQZBTR", "QWHFYLUGYCGXJJ", "REBSODOTHVTDJF", "RELGWMTXADRTPV", "RHRZDJRIZLOQEQ", "RODAJIYDQCRCNV", "ROGFPJALEWEPAA", "RPTOLAMZGOFKFQ", "RQHWQFLXZXSUAP", "RUTBMALTGIHUCD", "RVIMCHLXVVPTPZ", "RWIUYWOORYXHDI", "RYTQANDIVHWOIJ", "RZTKPQMGHXPNFR", "SASYOSNKVSCSFB", "SAULWWBOZIHEIS", "SBGYTZFIAAVMHI", "SEQYZWIUDPVCKF", "SFBCKZWXNFPRCC", "SGBBZIFLOYFMGL", "SGVCQZXOCZVSRW", "SIHFAEVYCMVWEY", "SLXJIGDMDRIFBW", "SNMBWCJGYOGEQP", "SNWZTTIZXKUEFY", "SQAHCHGXYWUUDM", "SRBRVYJHGFENJT", "SRINDXNFUXAZKJ", "SRMCQUHAWZZAKT", "STAWRPUHRPYKJB", "STQWZDFUHFEPEG", "STWGIROZHVYXHB", "SUXBNUJKEBMCCI", "SVGPFOWIMRZGOH", "SVOSXOCKIGEIBI", "SXUFSBBUWALPKT", "TXIRVTORMWXGEM", "TYIJLLFOQCMEJW", "UATWKVHYLOZHCZ", "UBQDMZQBRGQWBM", "UCFOACOSZCHZMD", "UDLQOBAYBACXSP", "UEBDLWSRYONZJE", "UERSCHIJHVVFQM", "UFECUEZEVBPRLM", "UIHLDMDAFDFDNX", "UIULGSVFZNOMMG", "UKMUIHBAXSHCLF", "UMPIRJMXXVGCNL", "UQHVWKYBIDPEEG", "URTHIXHMORZTLL", "UUGFDRGLOXBXOZ", "UUMBCUFVWMGAMR", "UXKXYAMDNSENSH", "UXLWQKCFDIVRIU", "UZCWJEILHBEETD", "UZEYVCSYXFKXSA", "VDKNKLAESMYRFE", "VGOTYXULMGCQAY", "VGXHTRZGZWBNGN", "VHRLBFNEGVQZOF", "VHUDYKPCUQCQMM", "VIAFTZTUIUUIND", "VIBVLLNPYLVVRP", "VKVGYVVNKOXELB", "VLMBBVXJXUIZPN", "VNGGLSACXSSFOT", "VQXDNLYAPOOBAB", "VRFZJSXWTBCMBG", "VRRYSYFOOOSZSI", "VSEYTCYMPHMYRK", "VSPPPOYVGDDYKT", "VUXSREHEQCNQGV", "VVQFTLIPVOXSKB", "VYSWNLFWPWJKFM", "VZIRHTDXEQSKLB", "VZURAGCZXJLNLA", "VZVGKTRPMGROFO", "WAJZYTGMXODZEB", "WCQGICRNLHSBBM", "WDSBNWFUZIBDOT", "WDYPRGTZQBYCBO", "WELPNJVMJBOHIW", "WFNZXUJQWOCITR", "WHUOAKNDWZYHRY", "WNIHCGHQXULQRK", "WNYKIVXFTSZJPE", "WOCRERGGDURQTG", "WOVYNSALOQNLRW", "WQDKLJHOFNWPPK", "WQLDYBLANHEMRJ", "WQNODJVIPBFMCY", "WRUCBFVYEJWQIW", "WRVYHXYOQWHUTA", "WSERXHFWXGVENP", "WVFIOSYWNOBIDL", "WWGCPVFXCLIQAI", "WXFSGGIDXUYCKN", "WXVTZUONSYZREC", "XCJVUJJHINTTHZ", "XDSUANQVDATQPX", "XFNISFSZGDPGEF", "XGQUFABETSMMER", "XGUMTPOHBARNPV", "XICFKXQHVZABOO", "XJDBGFNBMXDGEJ", "XJDXWXWXPUYAIP", "XLBAUVFGNWOGMX", "XLMIRDVVWJUGDW", "XLYIEYSZJQYUMS", "XMEOJNGIYMEAOX", "XNEHQIFRCFNZRN", "XNMOTZPSHPYCJC", "XNPVIEUDGFRJRK", "XSDQOSNGTVGEKW", "XTCKRIQOZWMUOH", "XURXLWCDRBAALA", "XXGKKRALVMQGRD", "XZXZEFADMBIIEH", "YCWOWACYADJIQP", "YDBMLSDZRMRXTK", "YDZVRVVDXWRNPW", "YFRKZPBHKFPUHW", "YFTCLEZKZKKUFB", "YIBDTAPSIVHPSC", "YIYKTIDXVVCPCS", "YLYWLVOQAIDPOD", "YMYFQKWYDKDZNH", "YYQHPSQLHJDRDB", "YYTYXILUNTXKJS", "ZBIQOCPRYOLFKR", "ZEKOYDZIUMICNE", "ZHZLQNQCGDCEHI", "ZLYUPQIHKSZMFV", "ZMEKUXJBAQHTLJ", "ZOKGHGLQNIMJTQ", "ZQDGTFJSFIMDGS", "ZTUPWBDVJVOPSX", "ZTXDUHAMJVMXIX", "ZYEFQVVYDIFXSH"])

CFG = {
    "seed": 20261112,
    "fp_bits": FP_TOTAL_BITS,
    "max_peaks": MAX_PEAKS,
    "min_peaks": 3,
    "width": 256,
    "heads": 8,
    "layers": 4,
    "embedding": 256,
    "gnn_hidden": 128,
    "gnn_layers": 4,
    "n_freq": 14,
    "dropout": 0.1,
    "temperature": 0.08,
    "aux_weight": 0.5,
    "fp_score_weight": 2.0,
    "batch_size": 96,
    "hard_negatives": 24,
    "negative_pool": 128,
    "epochs": 32,
    "steps_per_epoch": 600,
    "timstof_frac": 0.70,
    "patience": 6,
    "lr": 2.5e-4,
    "weight_decay": 1e-4,
    "val_fraction": 0.05,
    "val_candidates": 256,
    "max_validation_molecules": 1000,
    "train_budget_s": 52 * 60,
}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def discover_sources() -> list[tuple[str, Path]]:
    train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
    assert train_hits, "competition train.parquet not found under /kaggle/input"
    sources = [("comp", train_hits[0])]
    for mb in sorted(Path("/kaggle/input").rglob("spectra.parquet")):
        if "massbank" in str(mb).lower():
            sources.append(("massbank", mb))
            break
    log("Sources:", [(s, str(p)) for s, p in sources])
    return sources


ALIASES = {
    "smiles": ["smiles", "canonical_smiles", "normalized_smiles"],
    "mzs": ["ms2_mzs", "mzs"],
    "intensities": ["ms2_normalized_intensities", "intensities"],
    "precursor": ["precursor_mz"],
    "adduct": ["adduct"],
    "mode": ["ionization_mode", "ion_mode"],
    "ce": ["collision_energy_ev", "collision_energy"],
    "instr": ["instrument_type"],
}


def prepare_cache(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    sources = discover_sources()

    smiles_cache = {}
    molecules = {}  # key14 -> (can_smi, formula, mass, fp_packed, n_masks, eu, ev, em)
    rows = []
    reject = collections.Counter()
    seen_digest = set()

    px = open(work / "peaks.bin", "wb")
    mx = open(work / "metadata.bin", "wb")
    try:
        for src_idx, (src_name, path) in enumerate(sources):
            accepted, total = 0, 0
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=8192):
                df = batch.to_pandas()
                cmap = {k: next((c for c in names if c in df.columns), None) for k, names in ALIASES.items()}
                if not all(cmap[k] for k in ("smiles", "mzs", "intensities", "precursor")):
                    log("Skipping", path, "missing columns", cmap)
                    break
                n_b = len(df)
                col_smi = df[cmap["smiles"]].tolist()
                col_mzs = df[cmap["mzs"]].tolist()
                col_int = df[cmap["intensities"]].tolist()
                col_prc = df[cmap["precursor"]].tolist()
                col_add = df[cmap["adduct"]].tolist() if cmap["adduct"] else [""] * n_b
                col_mod = df[cmap["mode"]].tolist() if cmap["mode"] else [""] * n_b
                col_ce = df[cmap["ce"]].tolist() if cmap["ce"] else [None] * n_b
                col_ins = df[cmap["instr"]].tolist() if cmap["instr"] else [""] * n_b
                for smi_raw, mzs, ints, prc_raw, ad, mo, ce, inst in zip(
                    col_smi, col_mzs, col_int, col_prc, col_add, col_mod, col_ce, col_ins
                ):
                    total += 1
                    smi = str(smi_raw or "")
                    if not smi:
                        reject["invalid_structure"] += 1
                        continue
                    try:
                        if smi not in smiles_cache:
                            try:
                                smiles_cache[smi] = featurize_structure_v23(smi)
                            except Exception:
                                smiles_cache[smi] = None
                        st = smiles_cache[smi]
                        if st is None:
                            reject["invalid_structure"] += 1
                            continue
                        key14 = st[0]
                        if key14 in HOLDOUT_EXCLUDE_KEYS:
                            reject["excluded_holdout"] += 1
                            continue
                        prec = float(prc_raw)
                        if not np.isfinite(prec) or prec <= 0:
                            reject["invalid_precursor"] += 1
                            continue
                        pk, length = featurize_peaks(mzs, ints, prec, CFG["max_peaks"])
                        if length < CFG["min_peaks"]:
                            reject["too_few_peaks"] += 1
                            continue
                        mt, ai = featurize_metadata(prec, ad, mo, ce, inst)
                        digest = hashlib.sha256(key14.encode() + pk.astype("<f2").tobytes() + mt.astype("<f4").tobytes() + bytes([ai])).digest()
                        if digest in seen_digest:
                            reject["duplicate_spec"] += 1
                            continue
                        seen_digest.add(digest)
                        if key14 not in molecules:
                            molecules[key14] = st[1:]
                        pk.astype("<f2").tofile(px)
                        mt.astype("<f4").tofile(mx)
                        is_tims = int("timstof" in str(inst).lower())
                        rows.append((key14, length, ai, src_idx, is_tims))
                        accepted += 1
                    except Exception:
                        reject["invalid_spectrum"] += 1
            log(f"PREPARED {src_name}: {accepted:,}/{total:,} accepted ({round(time.time()-T0,1)}s)")
    finally:
        px.close()
        mx.close()

    keys = sorted(molecules)
    lookup = {k: i for i, k in enumerate(keys)}
    n_mol = len(keys)

    mol_rows = []
    fp_arr = np.empty((n_mol, FP_PACKED_BYTES), dtype=np.uint8)
    node_off = np.zeros(n_mol + 1, dtype=np.int64)
    edge_off = np.zeros(n_mol + 1, dtype=np.int64)
    nm_list, eu_list, ev_list, em_list = [], [], [], []
    for i, k in enumerate(keys):
        can_smi, form, mass, fp_p, nm, eu, ev, em = molecules[k]
        mol_rows.append((k, can_smi, form, mass))
        fp_arr[i] = fp_p
        node_off[i + 1] = node_off[i] + len(nm)
        edge_off[i + 1] = edge_off[i] + len(eu)
        nm_list.append(nm)
        eu_list.append(eu)
        ev_list.append(ev)
        em_list.append(em)

    del molecules, smiles_cache
    gc.collect()

    mol_df = pd.DataFrame(mol_rows, columns=["key", "smiles", "formula", "mass"])
    spec_df = pd.DataFrame(rows, columns=["key", "length", "adduct_id", "source", "is_timstof"])
    spec_df["mol_idx"] = spec_df["key"].map(lookup)

    comp_keys = sorted(spec_df.loc[spec_df["source"].eq(0), "key"].unique())
    order = sorted(comp_keys, key=lambda k: hashlib.sha256((str(CFG["seed"]) + k).encode()).hexdigest())
    n_val = max(50, int(len(comp_keys) * CFG["val_fraction"]))
    val_set = set(order[:n_val])
    mol_df["split"] = ["validation" if k in val_set else "train" for k in keys]
    spec_df["split"] = spec_df["key"].map(dict(zip(mol_df["key"], mol_df["split"])))

    mol_df.to_parquet(work / "molecules.parquet", index=False)
    spec_df.to_parquet(work / "spectra.parquet", index=False)
    np.save(work / "fp_packed.npy", fp_arr)
    np.savez(
        work / "graph_csr.npz",
        node_off=node_off,
        edge_off=edge_off,
        node_masks=np.concatenate(nm_list),
        edge_u=np.concatenate(eu_list),
        edge_v=np.concatenate(ev_list),
        edge_masks=np.concatenate(em_list),
    )
    audit = {
        "spectra": len(spec_df),
        "molecules": len(mol_df),
        "validation_molecules": len(val_set),
        "excluded_holdout_keys": len(HOLDOUT_EXCLUDE_KEYS),
        "rejected": dict(reject),
    }
    (work.parent / "v23_data_audit.json").write_text(json.dumps(audit, indent=2))
    (work.parent / "v23_config.json").write_text(json.dumps(CFG, indent=2))
    log("DATA_AUDIT", json.dumps(audit))
    return audit


def hard_pools(mol_df: pd.DataFrame, allowed: np.ndarray, count: int) -> dict[int, np.ndarray]:
    allowed = np.asarray(allowed)
    groups = collections.defaultdict(list)
    formulas = mol_df["formula"].values
    masses = mol_df["mass"].values
    for i in allowed:
        groups[formulas[i]].append(int(i))
    order = allowed[np.argsort(masses[allowed], kind="stable")]
    s_masses = masses[order]
    pools = {}
    for i in allowed:
        same = [j for j in groups[formulas[i]] if j != i]
        pos = int(np.searchsorted(s_masses, masses[i]))
        nearby = order[max(0, pos - count) : min(len(order), pos + count + 1)].tolist()
        nearby.sort(key=lambda j: (abs(masses[j] - masses[i]), j))
        seen = {int(i)}
        out = []
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(j)
            if len(out) >= count:
                break
        pools[int(i)] = np.asarray(out, dtype=np.int64)
    return pools


class V23MemDataset:
    def __init__(self, work: Path):
        self.mol = pd.read_parquet(work / "molecules.parquet")
        self.spec = pd.read_parquet(work / "spectra.parquet")
        n = len(self.spec)
        self.x = np.memmap(work / "peaks.bin", mode="r", dtype="<f2", shape=(n, CFG["max_peaks"], 4))
        self.meta = np.memmap(work / "metadata.bin", mode="r", dtype="<f4", shape=(n, 5))
        self.fp_packed = np.load(work / "fp_packed.npy")
        g = np.load(work / "graph_csr.npz")
        self.node_off = g["node_off"]
        self.edge_off = g["edge_off"]
        self.node_masks = g["node_masks"]
        self.edge_u = g["edge_u"]
        self.edge_v = g["edge_v"]
        self.edge_masks = g["edge_masks"]
        self.lengths = self.spec["length"].values
        self.adduct = self.spec["adduct_id"].values
        self.by_mol = {int(i): g2.index.to_numpy() for i, g2 in self.spec.groupby("mol_idx", sort=False)}
        self.train_all = np.where(self.mol["split"].eq("train"))[0]
        tims_mols = set(self.spec.loc[self.spec["is_timstof"].eq(1) & self.spec["split"].eq("train"), "mol_idx"].unique())
        self.train_tims = np.array(sorted(tims_mols), dtype=np.int64)
        other_mols = set(self.train_all.tolist()) - tims_mols
        self.train_other = np.array(sorted(other_mols), dtype=np.int64)
        self.val = np.where(self.mol["split"].eq("validation"))[0]
        log(f"Splits: train_all={len(self.train_all):,} (tims={len(self.train_tims):,}, other={len(self.train_other):,}), val={len(self.val):,}")

    def spec_batch(self, rows: np.ndarray, device: torch.device, augment: bool = False):
        x = torch.tensor(np.asarray(self.x[rows]), device=device, dtype=torch.float32)
        if augment:
            it = (x[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = it.sqrt()
            x[:, :, 2] = torch.log1p(100.0 * it) / np.log(101.0)
        return (
            x,
            torch.tensor(self.lengths[rows], device=device, dtype=torch.long),
            torch.tensor(np.asarray(self.meta[rows]), device=device, dtype=torch.float32),
            torch.tensor(self.adduct[rows], device=device, dtype=torch.long),
        )

    def mol_batch(self, mol_ids: np.ndarray, device: torch.device):
        fp_u = unpack_bits(self.fp_packed[mol_ids], FP_TOTAL_BITS)
        fp_t = torch.from_numpy(fp_u).to(device)
        nms, eus, evs, ems, bvecs = [], [], [], [], []
        off = 0
        for g_idx, mid in enumerate(mol_ids):
            ns, ne = int(self.node_off[mid]), int(self.node_off[mid + 1])
            es, ee = int(self.edge_off[mid]), int(self.edge_off[mid + 1])
            n_a = ne - ns
            nms.append(self.node_masks[ns:ne])
            bvecs.append(np.full(n_a, g_idx, dtype=np.int64))
            if ee > es:
                eus.append(self.edge_u[es:ee].astype(np.int64) + off)
                evs.append(self.edge_v[es:ee].astype(np.int64) + off)
                ems.append(self.edge_masks[es:ee].astype(np.int32))
            off += n_a
        nm_t = torch.from_numpy(np.concatenate(nms)).to(device)
        if eus:
            ei_t = torch.from_numpy(np.stack([np.concatenate(eus), np.concatenate(evs)], axis=0)).to(device)
            em_t = torch.from_numpy(np.concatenate(ems)).to(device)
        else:
            ei_t = torch.empty((2, 0), device=device, dtype=torch.long)
            em_t = torch.empty((0,), device=device, dtype=torch.int32)
        b_t = torch.from_numpy(np.concatenate(bvecs)).to(device)
        return fp_t, nm_t, ei_t, em_t, b_t


@torch.inference_mode()
def evaluate_val(model: PeakGraphScorerV23, data: V23MemDataset, candidates: dict[int, np.ndarray], device: torch.device) -> float:
    model.eval()
    mrrs = []
    for i, ids in candidates.items():
        sr = data.by_mol[i]
        sr = sr[data.spec["source"].values[sr] == 0]
        if not len(sr):
            continue
        z_sum, p_sum, n = 0.0, 0.0, 0
        for st in range(0, len(sr), CFG["batch_size"]):
            b = sr[st : st + CFG["batch_size"]]
            z, p = model.encode_spectra(*data.spec_batch(b, device))
            z_sum = z_sum + z.sum(0)
            p_sum = p_sum + p.sum(0)
            n += len(b)
        fp_t, nm_t, ei_t, em_t, b_t = data.mol_batch(ids, device)
        gx, gea = model.unpack_graph_masks(nm_t, em_t)
        zm = model.encode_molecules(fp_t, gx, ei_t, gea, b_t)
        scores = ((zm @ (z_sum / n)) / CFG["temperature"] + CFG["fp_score_weight"] * (fp_t @ (p_sum / n)) / CFG["fp_bits"]).cpu().numpy()
        rank = 1 + int(np.sum(scores[1:] >= scores[0]))
        mrrs.append(1.0 / rank if rank <= 25 else 0.0)
    return float(np.mean(mrrs))


def train():
    seed_all(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "GPU required"
    torch.set_num_threads(4)

    work = Path("/kaggle/working/v23_cache")
    out_dir = Path("/kaggle/working")
    prepare_cache(work)
    data = V23MemDataset(work)

    # Positive class weights for auxiliary multi-scale fingerprint BCE
    counts = np.zeros(CFG["fp_bits"], dtype=np.float64)
    for st in range(0, len(data.train_all), 4096):
        counts += unpack_bits(data.fp_packed[data.train_all[st : st + 4096]], CFG["fp_bits"]).sum(0)
    pos_weight = torch.tensor(np.clip((len(data.train_all) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    pools = hard_pools(data.mol, data.train_all, CFG["negative_pool"])
    val_pools = hard_pools(data.mol, np.arange(len(data.mol)), CFG["val_candidates"] - 1)
    candidates = {int(i): np.r_[i, val_pools[int(i)]] for i in data.val[: CFG["max_validation_molecules"]]}
    del val_pools
    gc.collect()

    model = PeakGraphScorerV23(CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_mrr, bad, history = -1.0, 0, []
    deadline = time.monotonic() + CFG["train_budget_s"]
    n_tims_b = int(round(CFG["batch_size"] * CFG["timstof_frac"]))
    n_oth_b = CFG["batch_size"] - n_tims_b

    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        losses = []
        ep_t0 = time.monotonic()
        for step in range(CFG["steps_per_epoch"]):
            if time.monotonic() > deadline:
                break
            b_tims = rng.choice(data.train_tims, min(n_tims_b, len(data.train_tims)), replace=False)
            if len(data.train_other) >= n_oth_b:
                b_oth = rng.choice(data.train_other, n_oth_b, replace=False)
                batch_ids = np.concatenate([b_tims, b_oth])
            else:
                batch_ids = b_tims
            sr = np.array([rng.choice(data.by_mol[int(i)]) for i in batch_ids])
            neg = np.stack([rng.choice(pools[int(i)], CFG["hard_negatives"], replace=len(pools[int(i)]) < CFG["hard_negatives"]) for i in batch_ids])

            all_mol_ids = np.concatenate([batch_ids, neg.reshape(-1)])
            fp_all, nm_all, ei_all, em_all, b_all = data.mol_batch(all_mol_ids, device)
            fp_pos = fp_all[: len(batch_ids)]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                z_s, fp_pred = model.encode_spectra(*data.spec_batch(sr, device, augment=True))
                gx, gea = model.unpack_graph_masks(nm_all, em_all)
                zm_all = model.encode_molecules(fp_all, gx, ei_all, gea, b_all)
                m_pos = zm_all[: len(batch_ids)]
                m_neg = zm_all[len(batch_ids) :].reshape(len(batch_ids), CFG["hard_negatives"], -1)
                positive = (z_s @ m_pos.T) / CFG["temperature"]
                negative = torch.einsum("bd,bkd->bk", z_s, m_neg) / CFG["temperature"]
                dup = np.isin(neg, batch_ids)
                for r in range(len(neg)):
                    seen = set()
                    for j, k in enumerate(neg[r]):
                        if int(k) in seen:
                            dup[r, j] = True
                        seen.add(int(k))
                negative = negative.masked_fill(torch.tensor(dup, device=device), float("-inf"))
                ret_loss = F.cross_entropy(torch.cat([positive, negative], dim=1), torch.arange(len(batch_ids), device=device))
                aux_loss = F.binary_cross_entropy_with_logits(fp_pred, fp_pos, pos_weight=pos_weight)
                loss = ret_loss + CFG["aux_weight"] * aux_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        sched.step()
        if not losses:
            break
        val_mrr = evaluate_val(model, data, candidates, device)
        rec = dict(epoch=ep, loss=float(np.mean(losses)), val_mrr25=val_mrr, graph_gate=float(model.graph_gate.item()), seconds=round(time.monotonic() - ep_t0, 1))
        history.append(rec)
        log("EPOCH", json.dumps(rec))
        ckpt = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, cfg=CFG, epoch=ep, val_mrr25=val_mrr)
        atomic_save(ckpt, out_dir / "v23_last.pt")
        if val_mrr > best_mrr:
            best_mrr = val_mrr
            bad = 0
            atomic_save(ckpt, out_dir / "v23_best_holdout_safe.pt")
        else:
            bad += 1
        (out_dir / "v23_history.json").write_text(json.dumps(history, indent=2))
        if bad >= CFG["patience"] or time.monotonic() > deadline:
            break

    shutil.rmtree(work, ignore_errors=True)
    log(f"V23_DONE best_val_mrr25={best_mrr:.4f} total_s={round(time.time()-T0, 1)}")


if __name__ == "__main__":
    train()
