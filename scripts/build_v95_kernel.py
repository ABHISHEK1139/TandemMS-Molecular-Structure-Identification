"""Build Script for CASMI26 Apex SOTA v95: Sovereign v93 + TimsTOF Reranker v2.2 Overlay.

Kernel ID: abhishek6545/casmi26-apex-sota-v95-reranker-v22
Base: Official 0.483 PB Apex SOTA v93 (ExtLib TAU=0.78, K>=10, Sovereign Match Shield, RDKit 2026.03.3 Tautomer Dedup)
Overlay: Pure-PyTorch (PyG-free) Stage 5 v2.2 Cross-Modal Listwise Reranker (timsTOF isomer-trained)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_sota_submission_kernel import validate_notebook_ast

out_dir = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v95_kernel"
out_dir.mkdir(parents=True, exist_ok=True)


def get_reranker_v22_overlay_cell_source(
    prior_mode: str = "recip",
    lambda_rerank: float = 0.35,
    margin_gate: float = 1.0,
    frag25_weight: float = 0.0,
    frag25_dual_gate: bool = False,
    frag25_budget_s: float = 1200.0,
) -> str:
    """Return self-contained pure-PyTorch Reranker v2.2 (+ optional Frag25) post-ExtLib overlay cell."""
    if prior_mode not in ("recip", "rrf3", "logrank"):
        raise ValueError(f"Unsupported prior_mode: {prior_mode}")
    return '''# ===== APEX SOTA OVERLAY: TIMSTOF RERANKER v2.2 (PURE-PYTORCH, ZERO PYG DEPENDENCY) =====
# Applies Stage 5 v2.2 Cross-Modal Listwise Reranker (trained on timsTOF + constitutional isomers)
# on top of the 0.483 PB v93 ExtLib output while strictly honoring Sovereign Match Shield protection:
#   - Shielded queries (lib_max >= 0.825, merge_report moved_ids, ExtLib Rank-1 rescues): Candidate 0 immutable.
#   - Unshielded Class-2 queries: Rank-1 promotion gated strictly on fused margin > MARGIN_GATE.
#   - Zero PyG dependency: pure-PyTorch GINEConv proven bitwise-equivalent to PyG GINEConv.

def _reranker_v22_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import glob, json, os, shutil, time
    from pathlib import Path
    import numpy as np
    import pandas as pd

    t0 = time.monotonic()
    sub_path = os.path.join(work, 'submission.csv')
    if not os.path.exists(sub_path):
        print('[reranker-v22] submission.csv not found; overlay skipped.')
        return

    bundle_hits = sorted(glob.glob(inp + '/**/reranker_v22_bundle.pt', recursive=True), key=len)
    if not bundle_hits:
        print('[reranker-v22] reranker_v22_bundle.pt not found in /kaggle/input; preserving v93 submission.')
        return
    bundle_path = bundle_hits[0]

    test_paths = sorted(
        glob.glob(inp + '/**/test.parquet', recursive=True),
        key=lambda p: ('mass-spectra' not in p.lower(), len(p)),
    )
    if not test_paths:
        print('[reranker-v22] test.parquet not found; preserving v93 submission.')
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    shutil.copy(sub_path, os.path.join(work, 'submission_pre_reranker_v22.csv'))

    # --- 1. Construct Sovereign Match Shield protected molecule set ---
    sovereign_mids = set()
    for ev_name in ('frozen_candidate_evidence.parquet', 'neural_candidate_evidence.parquet', 'neural_candidate_features.parquet'):
        ev_path = os.path.join(work, ev_name)
        if os.path.exists(ev_path):
            try:
                ev = pd.read_parquet(ev_path)
                col = 'library_max' if 'library_max' in ev.columns else ('lib_max' if 'lib_max' in ev.columns else ('library_score' if 'library_score' in ev.columns else None))
                if col:
                    for m, v in ev.groupby('molecule_id', sort=False)[col].first().items():
                        if float(v) >= 0.825:
                            sovereign_mids.add(str(m))
                break
            except Exception:
                pass

    for gname in ('lib_max', 'LIB_MAX'):
        gobj = globals().get(gname)
        if isinstance(gobj, dict):
            for m, v in gobj.items():
                if float(v) >= 0.825:
                    sovereign_mids.add(str(m))

    merge_path = os.path.join(work, 'merge_report.json')
    if os.path.exists(merge_path):
        try:
            mr = json.loads(Path(merge_path).read_text(encoding='utf-8'))
            for m in mr.get('moved_ids', []):
                sovereign_mids.add(str(m))
        except Exception:
            pass

    pre_ext_path = os.path.join(work, 'submission_pre_apex_extlib.csv')
    if os.path.exists(pre_ext_path):
        try:
            pre_df = pd.read_csv(pre_ext_path, dtype=str, keep_default_na=False)
            pre_r1 = {r.molecule_id: r.smiles.split(';')[0] for r in pre_df.itertuples(index=False)}
            for r in sub.itertuples(index=False):
                cur_r1 = r.smiles.split(';')[0] if r.smiles else ''
                if r.molecule_id in pre_r1 and cur_r1 and cur_r1 != pre_r1[r.molecule_id]:
                    sovereign_mids.add(str(r.molecule_id))
        except Exception:
            pass

    print(f'[reranker-v22] Shielded molecules (immutable Rank 1): {len(sovereign_mids)}')

    # --- 2. Pure-PyTorch Architecture (exact weight compatibility with v22 bundle) ---
    ATOM_FDIM = 41
    BOND_FDIM = 10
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
        '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
        '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
        '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402,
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

    _graph_cache = {}
    _mass_cache = {}

    def _smiles_to_graph_and_mass(smi):
        if smi not in _graph_cache:
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None
            if mol is None or mol.GetNumAtoms() == 0:
                x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
                x[0, 2] = 1.0
                ei = torch.empty((2, 0), dtype=torch.long)
                ea = torch.empty((0, BOND_FDIM), dtype=torch.float32)
                _graph_cache[smi] = (x, ei, ea)
                _mass_cache[smi] = None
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
                _graph_cache[smi] = (x, ei, ea)
                try:
                    _mass_cache[smi] = float(Descriptors.ExactMolWt(mol))
                except Exception:
                    _mass_cache[smi] = None
        return _graph_cache[smi], _mass_cache[smi]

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
            bins, meta = x[:, :self.bin_dim], x[:, self.bin_dim:]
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

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bundle = torch.load(bundle_path, map_location=dev, weights_only=False)
    spec_enc = SpectrumEncoder(embed_dim=256).to(dev).eval()
    spec_enc.load_state_dict(bundle['spec_encoder_state_dict'])
    mol_enc = PureMoleculeGNN(embed_dim=256, hidden_dim=128, dropout=0.25).to(dev).eval()
    mol_enc.load_state_dict(bundle['mol_encoder_state_dict'])
    reranker = CrossModalRerankerV2(embed_dim=256, hidden_dim=256, dropout=0.25).to(dev).eval()
    reranker.load_state_dict(bundle['reranker_state_dict'])
    print(f'[reranker-v22] Loaded pure-PyTorch bundle on {dev} from {bundle_path}')

    # --- 3. Encode query spectra per molecule_id ---
    te = pd.read_parquet(test_paths[0])
    PRIOR_MODE = '__PRIOR_MODE__'
    LAMBDA = __LAMBDA__
    MARGIN_GATE = __MARGIN_GATE__
    FRAG25_WEIGHT = __FRAG25_WEIGHT__
    FRAG25_DUAL_GATE = __FRAG25_DUAL_GATE__
    FRAG25_BUDGET_S = __FRAG25_BUDGET_S__

    frag_mod = None
    frag_cache = {}
    frag_used = 0
    frag_skipped_budget = 0
    if FRAG25_WEIGHT > 0.0:
        import sys as _sys
        if work not in _sys.path:
            _sys.path.insert(0, work)
        try:
            import frag_rescore as _frag_mod
            try:
                _frag_mod.warmup()
            except Exception:
                pass
            frag_mod = _frag_mod
            print(f'[reranker-v22] Frag25 active (w={FRAG25_WEIGHT}, dual_gate={FRAG25_DUAL_GATE}, budget={FRAG25_BUDGET_S}s)')
        except Exception as _fexc:
            print(f'[reranker-v22] frag_rescore import skipped ({_fexc}); falling back to v22-only.')

    def _select_frag_spectra(q_list, max_n=8):
        buckets = {}
        for _, prec_v, ion_v, _, m_arr, it_arr, ad_str, ce_v in q_list:
            ok_f = np.isfinite(m_arr) & np.isfinite(it_arr) & (it_arr > 0)
            if int(ok_f.sum()) < 5:
                continue
            m_f, it_f = m_arr[ok_f], it_arr[ok_f]
            if len(it_f) > 120:
                top_idx = np.argsort(it_f)[-120:]
                m_f, it_f = m_f[top_idx], it_f[top_idx]
            it_f = it_f / max(float(np.max(it_f)), 1e-12)
            item = {
                'mz': m_f.astype(np.float64),
                'it': it_f.astype(np.float64),
                'adduct': ad_str,
                'prec': float(prec_v),
                'mode': 1 if ion_v > 0 else -1,
            }
            buckets.setdefault((ad_str, int(round(ce_v / 10.0))), []).append((int(ok_f.sum()), item))
        chosen = []
        for bk in sorted(buckets):
            chosen.extend(v for _, v in sorted(buckets[bk], key=lambda x: -x[0])[:2])
        return chosen[:max_n]

    def _coarse_bins(mzs, ints):
        vec = np.zeros(COARSE_N_BINS, dtype=np.float32)
        if mzs.size > 0:
            idx = ((mzs - 20.0) / 1.0).astype(np.int64)
            v = (idx >= 0) & (idx < COARSE_N_BINS)
            np.maximum.at(vec, idx[v], ints[v].astype(np.float32))
        return vec

    query_groups = {}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        prec = float(r.precursor_mz)
        ion_str = str(getattr(r, 'ionization_mode', 'positive')).lower()
        ion_val = 1.0 if 'pos' in ion_str else -1.0
        add_str = str(getattr(r, 'adduct', '[M+H]+' if ion_val > 0 else '[M-H]-'))
        nm = prec - ADD_MASS.get(add_str, 1.007276 if ion_val > 0 else -1.007276)
        ce_raw = getattr(r, 'collision_energy_ev', 30.0)
        if isinstance(ce_raw, (list, tuple, np.ndarray)) and len(ce_raw) > 0:
            ce_val = float(np.mean(ce_raw))
        elif np.isfinite(ce_raw) if isinstance(ce_raw, (int, float, np.floating)) else False:
            ce_val = float(ce_raw)
        else:
            ce_val = 30.0
        m = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        binned = _coarse_bins(m[ok], it[ok])
        meta = np.array([prec / 1000.0, ion_val, ce_val / 100.0], dtype=np.float32)
        query_groups.setdefault(mid, []).append((np.concatenate([binned, meta]), prec, ion_val, nm, m, it, add_str, ce_val))

    # --- 4. Re-rank candidate lists under Sovereign Shield & Margin Gate ---
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        _taut_enum = rdMolStandardize.TautomerEnumerator()
    except Exception:
        _taut_enum = None

    def _can_key14(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None
            if _taut_enum is not None:
                mol = _taut_enum.Canonicalize(mol)
            return Chem.MolToInchiKey(mol)[:14]
        except Exception:
            return None

    new_smiles_col = []
    reranked_queries = 0
    promoted_rank1 = 0
    shield_locked = 0

    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        smis = [s for s in str(row.smiles).split(';') if s]
        qrows = query_groups.get(mid)
        if not qrows or len(smis) <= 1:
            new_smiles_col.append(';'.join(smis[:25]))
            continue

        is_shielded = (mid in sovereign_mids)
        if is_shielded:
            shield_locked += 1

        try:
            spec_np = np.stack([q[0] for q in qrows], axis=0)
            prec_mz = float(np.median([q[1] for q in qrows]))
            ion_val = float(qrows[0][2])
            target_nm = float(np.median([q[3] for q in qrows]))

            with torch.no_grad():
                z_specs = spec_enc(torch.from_numpy(spec_np).to(dev))
                z_spec = F.normalize(z_specs.mean(dim=0, keepdim=True), p=2, dim=1)

            top_k = min(len(smis), 25)
            xs, eis, eas, bvecs, evs = [], [], [], [], []
            offset = 0
            for idx, smi in enumerate(smis[:top_k]):
                (x, ei, ea), cmass = _smiles_to_graph_and_mass(smi)
                n_atoms = x.size(0)
                xs.append(x)
                if ei.numel() > 0:
                    eis.append(ei + offset)
                    eas.append(ea)
                bvecs.append(torch.full((n_atoms,), idx, dtype=torch.long))
                offset += n_atoms

                ev = np.zeros(10, dtype=np.float32)
                ev[3] = 0.60
                if cmass is not None and cmass > 1.0 and target_nm > 1.0:
                    ppm_prec = abs(prec_mz - (cmass + (1.007276 if ion_val > 0 else -1.007276))) / cmass * 1e6
                    ppm_nm = abs(cmass - target_nm) / target_nm * 1e6
                    ev[6] = min(1.0, max(0.0, ppm_prec / 20.0))
                    ev[7] = 1.0 if ppm_prec <= 20.0 else 0.5
                    ev[9] = 1.0 if ppm_nm <= 5.0 else 0.0
                else:
                    ev[7] = 1.0
                    ev[9] = 1.0
                ev[8] = prec_mz / 1000.0
                evs.append(ev)

            bx = torch.cat(xs, dim=0).to(dev)
            bei = (torch.cat(eis, dim=1) if eis else torch.empty((2, 0), dtype=torch.long)).to(dev)
            bea = (torch.cat(eas, dim=0) if eas else torch.empty((0, BOND_FDIM), dtype=torch.float32)).to(dev)
            bb = torch.cat(bvecs, dim=0).to(dev)
            morgans_t = torch.zeros((top_k, 1), dtype=torch.float32, device=dev)
            ev_t = torch.from_numpy(np.stack(evs, axis=0)).to(dev)

            with torch.no_grad():
                z_mols = mol_enc(bx, bei, bea, bb, top_k)
                v22_scores = reranker(z_spec.expand(top_k, -1), z_mols, morgans_t, ev_t).cpu().numpy()

            if PRIOR_MODE == 'rrf3':
                base_s = np.array([1.0 / (idx + 3) for idx in range(top_k)], dtype=np.float32)
            elif PRIOR_MODE == 'logrank':
                base_s = np.array([1.0 / np.log2(idx + 2) for idx in range(top_k)], dtype=np.float32)
            else:
                base_s = np.array([1.0 / (idx + 1) for idx in range(top_k)], dtype=np.float32)
            z_b = (base_s - float(np.mean(base_s))) / max(float(np.std(base_s)), 1e-6)
            z_r = (v22_scores - float(np.mean(v22_scores))) / max(float(np.std(v22_scores)), 1e-6)
            frag_arr = None
            z_f = 0.0
            if frag_mod is not None and FRAG25_WEIGHT > 0.0:
                if (time.monotonic() - t0) < FRAG25_BUDGET_S:
                    fspecs = _select_frag_spectra(qrows, max_n=8)
                    if fspecs:
                        f_raw = frag_mod.score_molecule(fspecs, smis[:top_k], cache=frag_cache)
                        frag_arr = np.array([float(v) if v is not None else np.nan for v in f_raw], dtype=np.float32)
                        ok_fa = np.isfinite(frag_arr)
                        if int(ok_fa.sum()) >= 2:
                            f_fill = np.where(ok_fa, frag_arr, float(np.mean(frag_arr[ok_fa])))
                            f_sd = float(np.std(f_fill))
                            if f_sd >= 1e-6:
                                z_f = (f_fill - float(np.mean(f_fill))) / f_sd
                                frag_used += 1
                    if len(frag_cache) > 35000:
                        frag_cache.clear()
                else:
                    frag_skipped_budget += 1
            fused = z_b + LAMBDA * z_r + FRAG25_WEIGHT * z_f

            if is_shielded:
                perm = [0] + list(1 + np.argsort(-fused[1:], kind='mergesort'))
            else:
                best_cand = int(np.argmax(fused))
                allow_r1 = (best_cand != 0) and (fused[best_cand] - fused[0] > MARGIN_GATE)
                if allow_r1 and FRAG25_DUAL_GATE:
                    allow_r1 = (
                        frag_arr is not None
                        and np.isfinite(frag_arr[best_cand])
                        and np.isfinite(frag_arr[0])
                        and float(frag_arr[best_cand]) >= 0.30
                        and (float(frag_arr[best_cand]) - float(frag_arr[0]) >= 0.05)
                        and float(v22_scores[best_cand]) > float(v22_scores[0])
                    )
                if allow_r1:
                    perm = [best_cand] + [i for i in np.argsort(-fused, kind='mergesort') if i != best_cand]
                    promoted_rank1 += 1
                else:
                    perm = [0] + list(1 + np.argsort(-fused[1:], kind='mergesort'))

            reordered = [smis[i] for i in perm] + smis[top_k:]
            # Preserve key14 tautomer uniqueness with immutable Rank 1
            final_cands = [reordered[0]]
            seen_keys = set()
            k0 = _can_key14(reordered[0])
            if k0:
                seen_keys.add(k0)
            for s in reordered[1:]:
                k = _can_key14(s)
                if k is not None and k in seen_keys:
                    continue
                if k is not None:
                    seen_keys.add(k)
                final_cands.append(s)
                if len(final_cands) >= 25:
                    break
            new_smiles_col.append(';'.join(final_cands))
            reranked_queries += 1
        except Exception:
            new_smiles_col.append(';'.join(smis[:25]))

    res_df = sub.copy()
    res_df['smiles'] = new_smiles_col
    assert len(res_df) == len(sub)
    assert res_df['smiles'].str.split(';').map(len).between(1, 25).all()

    tmp_path = os.path.join(work, 'submission.tmp.csv')
    res_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, sub_path)

    elapsed = round(time.monotonic() - t0, 1)
    audit = dict(
        molecules=len(sub),
        reranked_queries=reranked_queries,
        shield_locked=shield_locked,
        promoted_rank1=promoted_rank1,
        prior_mode=PRIOR_MODE,
        lambda_rerank=LAMBDA,
        margin_gate=MARGIN_GATE,
        frag25_weight=FRAG25_WEIGHT,
        frag25_dual_gate=FRAG25_DUAL_GATE,
        frag25_used=frag_used,
        frag25_skipped_budget=frag_skipped_budget,
        device=dev,
        elapsed_s=elapsed,
    )
    with open(os.path.join(work, 'reranker_v22_audit.json'), 'w') as f:
        json.dump(audit, f, indent=2)
    print(f'[reranker-v22] SUCCESS: reranked={reranked_queries}, shield_locked={shield_locked}, '
          f'rank1_promoted={promoted_rank1}, frag25_used={frag_used} ({PRIOR_MODE}, lam={LAMBDA}, wf={FRAG25_WEIGHT}) in {elapsed}s.')


try:
    _reranker_v22_overlay()
except Exception:
    import traceback
    traceback.print_exc()
    print('[reranker-v22] overlay failed; preserving v93 submission.')
'''.replace('__PRIOR_MODE__', prior_mode).replace('__LAMBDA__', repr(float(lambda_rerank))).replace('__MARGIN_GATE__', repr(float(margin_gate))).replace('__FRAG25_WEIGHT__', repr(float(frag25_weight))).replace('__FRAG25_DUAL_GATE__', repr(bool(frag25_dual_gate))).replace('__FRAG25_BUDGET_S__', repr(float(frag25_budget_s)))


def build_overlay_kernel(
    version_tag: str = "v95",
    kernel_slug: str = "casmi26-apex-sota-v95-reranker-v22",
    kernel_title: str = "CASMI26 Apex SOTA v95 Reranker v22",
    target_dir: Path | None = None,
    prior_mode: str = "recip",
    lambda_rerank: float = 0.35,
    margin_gate: float = 1.0,
    frag25_weight: float = 0.0,
    frag25_dual_gate: bool = False,
    frag25_budget_s: float = 1200.0,
) -> tuple[Path, Path]:
    src_nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v93_kernel" / "casmi26-apex-sota-v93-extlib-rescue.ipynb"
    if not src_nb_path.is_file():
        raise FileNotFoundError(f"Missing base v93 notebook: {src_nb_path}")

    dst_dir = target_dir or next(ROOT.glob(f"kernels/*/kaggle_{version_tag}_kernel"), ROOT / f"kernels/05_baseline_private_0.290_to_0.354/kaggle_{version_tag}_kernel")
    dst_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))

    # Update header markdown
    nb["cells"][0]["source"] = [
        f"# 🏆 [Apex SOTA {version_tag} Sovereign v93 + TimsTOF Reranker v2.2] CASMI26: From Peaks to Structures\n",
        "\n",
        f"### Apex SOTA {version_tag} Architecture (Team: ABHISHEK KUMAR | Base: v93 0.483 PB)\n",
        "- **Base v93 (0.483 PB)**: Variant M + Popwenman v80 + Public v1 + PubChem Prior + LOTUS + Takumu ExtLib Rank-1 Rescue (`TAU=0.78, K>=10`) + Sovereign Match Shield (`LIB_TAU=0.825`) + RDKit 2026.03.3 Tautomer Dedup.\n",
        f"- **{version_tag} Overlay**: Pure-PyTorch Stage 5 v2.2 Cross-Modal Listwise Reranker (`prior={prior_mode}, lambda={lambda_rerank}, margin_gate={margin_gate}, frag25_weight={frag25_weight}, frag25_dual_gate={frag25_dual_gate}`), locking all Sovereign Shield & ExtLib Rank-1 winners.\n",
    ]

    overlay_src = get_reranker_v22_overlay_cell_source(
        prior_mode=prior_mode,
        lambda_rerank=lambda_rerank,
        margin_gate=margin_gate,
        frag25_weight=frag25_weight,
        frag25_dual_gate=frag25_dual_gate,
        frag25_budget_s=frag25_budget_s,
    )
    overlay_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in overlay_src.splitlines()],
    }

    # Insert reranker_v22 overlay immediately BEFORE the final telemetry assertion cell
    cells = nb["cells"]
    telemetry_idx = next(
        (i for i, c in enumerate(cells) if "FINAL EXECUTION REPORT & TELEMETRY" in "".join(c.get("source", []))),
        len(cells) - 1,
    )
    telemetry_src = "".join(cells[telemetry_idx].get("source", []))
    telemetry_src = telemetry_src.replace(
        "('apex_extlib_audit.json', 'merge_report.json', 'v8_report.json')",
        "('apex_extlib_audit.json', 'reranker_v22_audit.json', 'merge_report.json', 'v8_report.json')",
    ).replace(
        "'version': 'SovereignZenith V32 Apex 0.486+'",
        f"'version': 'Apex SOTA {version_tag} (v93 + Reranker v2.2 {prior_mode})'",
    )
    cells[telemetry_idx]["source"] = [line + "\n" for line in telemetry_src.splitlines()]
    cells.insert(telemetry_idx, overlay_cell)

    validate_notebook_ast(nb)

    dst_nb = dst_dir / f"{kernel_slug}.ipynb"
    dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    v93_meta = json.loads((ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v93_kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    k_meta = {
        "id": f"abhishek6545/{kernel_slug}",
        "title": kernel_title,
        "code_file": f"{kernel_slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": v93_meta.get("keywords", ["gpu", "chemistry"]),
        "dataset_sources": v93_meta["dataset_sources"] + ["abhishek6545/casmi26-reranker-v22"],
        "kernel_sources": v93_meta.get("kernel_sources", []),
        "competition_sources": v93_meta.get("competition_sources", ["enveda-CASMI26-molecule-id-mass-spectra"]),
        "model_sources": v93_meta.get("model_sources", []),
    }
    meta_path = dst_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(k_meta, indent=2), encoding="utf-8")
    print(f"[{version_tag}-builder] Built {dst_nb} ({len(nb['cells'])} cells) + {meta_path}")
    return dst_nb, meta_path


def build_v95() -> tuple[Path, Path]:
    return build_overlay_kernel(
        version_tag="v95",
        kernel_slug="casmi26-apex-sota-v95-reranker-v22",
        kernel_title="CASMI26 Apex SOTA v95 Reranker v22",
        target_dir=out_dir,
        prior_mode="recip",
        lambda_rerank=0.35,
        margin_gate=1.0,
    )


if __name__ == "__main__":
    build_v95()
