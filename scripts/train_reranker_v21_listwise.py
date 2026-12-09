"""Stage 5 v2.1 Listwise MRR Reranker Training on 776K Candidate Universe.

Key Improvements over Stage 5 v2:
1. Universe Refresh: Uses the active 776,699 candidate catalog (artifacts/v3_clean/candidate_union.parquet)
   instead of the stale 276k universe.
2. Direct Metric Alignment: Trains with differentiable soft-rank MRR loss (reranker_v21/listwise_mrr_loss.py)
   over same-formula and hard-negative groups, directly optimizing the competition objective (MRR@25).
3. Metric-driven Model Selection: Checkpoints are saved based on exact holdout MRR@25, not pairwise accuracy.
4. Hard-Negative Diversity: Groups contain exact-formula constitutional isomers (50%),
   high-cosine / low-peak false analogs (25%), and <= 20 ppm isobars (25%).
5. Memory-efficient graph caching and batching: RAM strictly < 4 GB.

Usage:
    python scripts/train_reranker_v21_listwise.py --epochs 8 --batch-size 4 --group-size 16 --exp-name exp5_v21_listwise
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

from reranker_v21.listwise_mrr_loss import exact_mrr, soft_rank_mrr_loss
from src.core.adducts import neutral_mass
from src.core.config import ARTIFACTS_DIR
from src.data.hard_negative_dataset_v2 import extract_candidate_evidence_vector
from src.data.mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder
from scripts.evaluate_external_library_diagnostic import (
    CompactSpectralLibrary,
    fast_mutual_cosine,
)


def make_fallback_graph() -> Data:
    x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
    x[0, 2] = 1.0
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


class Catalog777KIndex:
    """Fast chemical index over the 776,699 candidate catalog."""

    def __init__(self, df_cand: pd.DataFrame):
        self.df_cand = df_cand
        smi_col = "canonical_smiles" if "canonical_smiles" in df_cand.columns else "normalized_smiles"
        self.smiles_list = df_cand[smi_col].tolist()
        self.formula_list = df_cand["molecular_formula"].fillna("UNKNOWN").tolist()
        self.mass_array = df_cand["exact_mass"].to_numpy(dtype=np.float64)

        # Index by formula
        self.formula_to_indices: dict[str, list[int]] = collections.defaultdict(list)
        for idx, f in enumerate(self.formula_list):
            if f and f != "UNKNOWN":
                self.formula_to_indices[f].append(idx)

        # Sorted by mass for fast isobar search
        self.mass_order = np.argsort(self.mass_array)
        self.sorted_masses = self.mass_array[self.mass_order]

    def sample_group_negatives(
        self,
        pos_smi: str,
        pos_formula: str,
        pos_mass: float,
        target_count: int = 15,
        ext_candidate_hits: dict[str, dict[str, Any]] | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Sample target_count diverse hard negatives from the 776k candidate catalog."""
        if rng is None:
            rng = np.random.default_rng()

        sampled: list[int] = []
        seen_smis = {pos_smi}

        # 1. Exact Isomer Tier (target: up to 50% of negatives)
        isomers = [i for i in self.formula_to_indices.get(pos_formula, []) if self.smiles_list[i] not in seen_smis]
        if isomers:
            n_iso = min(len(isomers), max(1, target_count // 2))
            chosen = rng.choice(isomers, size=n_iso, replace=False)
            for idx in chosen:
                sampled.append(int(idx))
                seen_smis.add(self.smiles_list[idx])

        # 2. False Analog Tier: High cosine but low matching peaks (<= 3 peaks)
        if ext_candidate_hits:
            false_analogs = [
                smi for smi, h in ext_candidate_hits.items()
                if smi not in seen_smis and h.get("cos", 0) >= 0.35 and h.get("n_peaks", 0) <= 3
            ]
            if false_analogs:
                n_fa = min(len(false_analogs), max(1, target_count // 4))
                chosen_smis = rng.choice(false_analogs, size=n_fa, replace=False)
                for smi in chosen_smis:
                    matches = self.df_cand[self.df_cand["canonical_smiles"] == smi]
                    if not matches.empty:
                        idx = int(matches.index[0])
                        sampled.append(idx)
                        seen_smis.add(smi)

        # 3. Isobar Tier (within 20 ppm window)
        needed = target_count - len(sampled)
        if needed > 0:
            tol = pos_mass * 20e-6
            lo = np.searchsorted(self.sorted_masses, pos_mass - tol)
            hi = np.searchsorted(self.sorted_masses, pos_mass + tol)
            if hi > lo:
                cand_pool_idx = [
                    self.mass_order[k] for k in range(lo, hi)
                    if self.smiles_list[self.mass_order[k]] not in seen_smis
                ]
                if cand_pool_idx:
                    n_isobars = min(len(cand_pool_idx), needed)
                    chosen = rng.choice(cand_pool_idx, size=n_isobars, replace=False)
                    for idx in chosen:
                        sampled.append(int(idx))
                        seen_smis.add(self.smiles_list[idx])

        # 4. Fill remaining with nearest mass neighbors if catalog is sparse for this formula
        needed = target_count - len(sampled)
        if needed > 0:
            center = int(np.searchsorted(self.sorted_masses, pos_mass))
            window = range(max(0, center - needed * 2), min(len(self.sorted_masses), center + needed * 2))
            for k in window:
                cand_idx = int(self.mass_order[k])
                if self.smiles_list[cand_idx] not in seen_smis:
                    sampled.append(cand_idx)
                    seen_smis.add(self.smiles_list[cand_idx])
                    if len(sampled) >= target_count:
                        break

        return sampled[:target_count]


class ListwiseCandidateGroupDataset(Dataset):
    """Memory-efficient listwise group dataset for MRR optimization."""

    def __init__(self, groups: list[dict[str, Any]], graph_cache: dict[str, Data]):
        self.groups = groups
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        g = self.groups[idx]
        cand_smis = g["cand_smis"]

        graphs = []
        for smi in cand_smis:
            if smi not in self.graph_cache:
                try:
                    self.graph_cache[smi] = smiles_to_graph(smi)
                except Exception:
                    self.graph_cache[smi] = make_fallback_graph()
            graphs.append(self.graph_cache[smi])

        return {
            "spec_tensor": g["spec_tensor"],
            "graphs": graphs,
            "morgans": torch.tensor(g["morgans"], dtype=torch.float32),
            "ev_vectors": torch.stack(g["ev_vectors"], dim=0),
            "truth_idx": g["truth_idx"],
            "group_size": len(cand_smis),
        }


def listwise_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function padding candidate groups into a fixed-width tensor."""
    b_size = len(batch)
    max_g = max(item["group_size"] for item in batch)

    specs = torch.stack([item["spec_tensor"] for item in batch], dim=0)  # (B, 1483)
    truth_indices = torch.tensor([item["truth_idx"] for item in batch], dtype=torch.long)  # (B,)

    mask = torch.zeros((b_size, max_g), dtype=torch.bool)
    all_graphs: list[Data] = []
    flat_morgans = []
    flat_ev = []

    for b_idx, item in enumerate(batch):
        g_size = item["group_size"]
        mask[b_idx, :g_size] = True
        all_graphs.extend(item["graphs"])
        flat_morgans.append(item["morgans"])
        flat_ev.append(item["ev_vectors"])

        # If group is smaller than max_g, pad with dummy fallback graph
        if g_size < max_g:
            n_pad = max_g - g_size
            for _ in range(n_pad):
                all_graphs.append(make_fallback_graph())
            flat_morgans.append(torch.zeros(n_pad, dtype=torch.float32))
            flat_ev.append(torch.zeros((n_pad, 10), dtype=torch.float32))

    batched_graphs = Batch.from_data_list(all_graphs)
    morgans_tensor = torch.cat(flat_morgans, dim=0).unsqueeze(-1)  # (B * max_g, 1)
    ev_tensor = torch.cat(flat_ev, dim=0)  # (B * max_g, 10)

    return {
        "specs": specs,
        "graphs": batched_graphs,
        "morgans": morgans_tensor,
        "ev_vectors": ev_tensor,
        "truth_indices": truth_indices,
        "mask": mask,
        "batch_size": b_size,
        "max_g": max_g,
    }


def train_one_epoch_listwise(
    spec_encoder: nn.Module,
    mol_encoder: nn.Module,
    reranker: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    tau: float = 0.10,
    k: int = 25,
    fine_tune_gnn: bool = True,
) -> dict[str, float]:
    """Train reranker for one epoch using differentiable soft-rank MRR loss."""
    spec_encoder.eval()
    if fine_tune_gnn:
        mol_encoder.train()
    else:
        mol_encoder.eval()
    reranker.train()

    total_loss = 0.0
    total_groups = 0
    all_mrr: list[float] = []

    for batch in loader:
        specs = batch["specs"].to(device)
        graphs = batch["graphs"].to(device)
        morgans = batch["morgans"].to(device)
        ev_vectors = batch["ev_vectors"].to(device)
        truth_indices = batch["truth_indices"].to(device)
        mask = batch["mask"].to(device)
        b_size = batch["batch_size"]
        max_g = batch["max_g"]

        with torch.no_grad():
            z_spec = spec_encoder(specs)  # (B, 256)
            # Expand spec embedding to match candidate graphs: (B, max_g, 256) -> (B * max_g, 256)
            z_spec_expanded = z_spec.unsqueeze(1).expand(-1, max_g, -1).reshape(b_size * max_g, -1)

        if fine_tune_gnn:
            z_mols = mol_encoder(graphs)  # (B * max_g, 256)
        else:
            with torch.no_grad():
                z_mols = mol_encoder(graphs)

        # Forward pass through CrossModalRerankerV2
        scores_flat = reranker(z_spec_expanded, z_mols, morgans, ev_vectors)  # (B * max_g,)
        scores = scores_flat.reshape(b_size, max_g)  # (B, max_g)

        # Mask out padded candidates with large negative score
        scores = scores.masked_fill(~mask, -1e4)

        loss = soft_rank_mrr_loss(scores, truth_indices, mask=mask, tau=tau, k=k)

        optimizer.zero_grad()
        loss.backward()
        if fine_tune_gnn:
            torch.nn.utils.clip_grad_norm_(mol_encoder.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(reranker.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item()) * b_size
        total_groups += b_size

        batch_mrr = exact_mrr(scores.detach(), truth_indices, mask=mask, k=k)
        all_mrr.append(batch_mrr)

    return {
        "train_loss": total_loss / max(1, total_groups),
        "train_mrr": float(np.mean(all_mrr)),
    }


@torch.no_grad()
def evaluate_val_listwise(
    spec_encoder: nn.Module,
    mol_encoder: nn.Module,
    reranker: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tau: float = 0.10,
    k: int = 25,
) -> dict[str, float]:
    """Evaluate exact MRR@25 and soft-rank loss on validation candidate groups."""
    spec_encoder.eval()
    mol_encoder.eval()
    reranker.eval()

    total_loss = 0.0
    total_groups = 0
    all_mrr: list[float] = []

    for batch in loader:
        specs = batch["specs"].to(device)
        graphs = batch["graphs"].to(device)
        morgans = batch["morgans"].to(device)
        ev_vectors = batch["ev_vectors"].to(device)
        truth_indices = batch["truth_indices"].to(device)
        mask = batch["mask"].to(device)
        b_size = batch["batch_size"]
        max_g = batch["max_g"]

        z_spec = spec_encoder(specs)
        z_spec_expanded = z_spec.unsqueeze(1).expand(-1, max_g, -1).reshape(b_size * max_g, -1)
        z_mols = mol_encoder(graphs)

        scores_flat = reranker(z_spec_expanded, z_mols, morgans, ev_vectors)
        scores = scores_flat.reshape(b_size, max_g)
        scores = scores.masked_fill(~mask, -1e4)

        loss = soft_rank_mrr_loss(scores, truth_indices, mask=mask, tau=tau, k=k)

        total_loss += float(loss.item()) * b_size
        total_groups += b_size

        batch_mrr = exact_mrr(scores, truth_indices, mask=mask, k=k)
        all_mrr.append(batch_mrr)

    return {
        "val_loss": total_loss / max(1, total_groups),
        "val_mrr": float(np.mean(all_mrr)),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 5 v2.1 Listwise MRR Reranker Training")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4, help="Number of groups per batch")
    parser.add_argument("--group-size", type=int, default=16, help="Candidates per group (1 truth + G-1 decoys)")
    parser.add_argument("--lr-gnn", type=float, default=5e-5)
    parser.add_argument("--lr-reranker", type=float, default=5e-4)
    parser.add_argument("--n-train", type=int, default=1500, help="Number of training query groups")
    parser.add_argument("--n-val", type=int, default=300, help="Number of validation query groups")
    parser.add_argument("--tau", type=float, default=0.10, help="Temperature for soft-rank MRR loss")
    parser.add_argument("--exp-name", type=str, default="exp5_v21_listwise")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 85)
    print("  STAGE 5 v2.1 TRAINING: LISTWISE MRR CROSS-MODAL RERANKER")
    print(f"  Device: {device} | Epochs: {args.epochs} | Batch Groups: {args.batch_size} | Group Size: {args.group_size}")
    print(f"  Loss: soft_rank_mrr_loss (tau={args.tau}, k=25) | Metric: exact_mrr@25")
    print("=" * 85, flush=True)

    out_dir = ARTIFACTS_DIR / "stage05" / args.exp_name
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest Active 776K Candidate Universe
    print("\n[1/5] Ingesting 776K Candidate Catalog (candidate_union.parquet)...", flush=True)
    t0 = time.time()
    cand_path = ARTIFACTS_DIR / "v3_clean" / "candidate_union.parquet"
    df_cand = pd.read_parquet(cand_path, columns=["canonical_smiles", "molecular_formula", "exact_mass", "inchikey14"])
    catalog_index = Catalog777KIndex(df_cand)
    print(f"Loaded {len(df_cand):,} candidates and built chemical index in {time.time()-t0:.2f}s.")

    # 2. Ingest Unified External Spectral Library
    print("\n[2/5] Ingesting Unified External Library...", flush=True)
    ref_path = ARTIFACTS_DIR / "baseline" / "reference_library_multice.parquet"
    df_ref = pd.read_parquet(ref_path, columns=["normalized_smiles", "neutral_mass", "precursor_mz", "collision_energy", "ms2_mzs", "ms2_intensities"])

    ext_path = ARTIFACTS_DIR / "external" / "external_spectra.parquet"
    df_ext = pd.read_parquet(ext_path, columns=[
        "canonical_smiles", "neutral_mass", "precursor_mz", "collision_energy",
        "peaks_mz", "peaks_intensity", "source_library", "n_supporting_spectra", "source_count"
    ])

    d_smiles = np.concatenate([df_ref["normalized_smiles"].to_numpy(), df_ext["canonical_smiles"].to_numpy()])
    d_masses = np.concatenate([df_ref["neutral_mass"].to_numpy(dtype=np.float64), df_ext["neutral_mass"].to_numpy(dtype=np.float64)])
    d_precs = np.concatenate([df_ref["precursor_mz"].to_numpy(dtype=np.float64), df_ext["precursor_mz"].to_numpy(dtype=np.float64)])
    d_ces = np.concatenate([df_ref["collision_energy"].to_numpy(dtype=np.float32), df_ext["collision_energy"].to_numpy(dtype=np.float32)])
    d_mzs = [np.asarray(x, dtype=np.float32) for x in df_ref["ms2_mzs"]] + [np.asarray(x, dtype=np.float32) for x in df_ext["peaks_mz"]]
    d_ints = [np.asarray(x, dtype=np.float32) for x in df_ref["ms2_intensities"]] + [np.asarray(x, dtype=np.float32) for x in df_ext["peaks_intensity"]]
    d_sup = np.concatenate([np.ones(len(df_ref), dtype=np.int16), df_ext["n_supporting_spectra"].to_numpy(dtype=np.int16)])
    d_src = np.concatenate([np.ones(len(df_ref), dtype=np.int8), df_ext["source_count"].to_numpy(dtype=np.int8)])

    lib_ext = CompactSpectralLibrary(d_smiles, d_masses, d_precs, d_ces, d_mzs, d_ints, d_sup, d_src)
    print(f"Unified External Library indexed: {len(lib_ext.neutral_masses):,} spectra.")

    # 3. Load Benchmark Population for Query Molecules
    print("\n[3/5] Loading Ground Truth queries for listwise groups...", flush=True)
    gt_path = ARTIFACTS_DIR / "benchmarks" / "timstoof_disjoint_v1" / "ground_truth.parquet"
    q_path = ARTIFACTS_DIR / "benchmarks" / "timstoof_disjoint_v1" / "queries.parquet"

    df_gt = pd.read_parquet(gt_path)
    df_q = pd.read_parquet(q_path)

    # Group queries by molecule_id
    q_grouped = collections.defaultdict(list)
    for row in df_q.itertuples():
        q_grouped[row.molecule_id].append(row)

    # Molecule splits (disjoint)
    all_mols = df_gt["molecule_id"].tolist()
    rng = np.random.default_rng(2026)
    rng.shuffle(all_mols)

    n_val_mols = min(args.n_val, len(all_mols) // 4)
    val_mols_set = set(all_mols[:n_val_mols])
    train_mols_set = set(all_mols[n_val_mols:])

    # Fast targeted candidate group builder
    def build_listwise_groups(target_mols: list[str], is_val: bool = False, max_count: int = 1000) -> list[dict]:
        groups = []
        for mid in target_mols:
            if len(groups) >= max_count:
                break
            rows = q_grouped.get(mid)
            if not rows:
                continue
            gt_row = df_gt[df_gt["molecule_id"] == mid].iloc[0]
            pos_smi = gt_row["canonical_smiles"]
            pos_mol = Chem.MolFromSmiles(pos_smi) if pos_smi else None
            if pos_mol is None:
                continue

            pos_formula = gt_row.get("molecular_formula") or rdMolDescriptors.CalcMolFormula(pos_mol)
            pos_mass = float(gt_row["exact_mass"])

            # Use first spectrum of molecule
            r0 = rows[0]
            prec_mz = float(r0.precursor_mz)
            ce_raw = getattr(r0, 'collision_energy_ev', 30.0)
            if isinstance(ce_raw, (list, tuple, np.ndarray)):
                ce_val = float(np.mean(ce_raw)) if len(ce_raw) > 0 else 30.0
            elif pd.notna(ce_raw):
                try:
                    ce_val = float(ce_raw)
                except (ValueError, TypeError):
                    ce_val = 30.0
            else:
                ce_val = 30.0
            q_mzs = np.asarray(r0.ms2_mzs, dtype=np.float32)
            q_ints = np.asarray(r0.ms2_normalized_intensities, dtype=np.float32)

            binned = spectrum_to_coarse_bins(q_mzs, q_ints)
            ion_mode_val = 1.0 if "pos" in str(r0.ionization_mode).lower() else -1.0
            meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
            spec_tensor = torch.from_numpy(np.concatenate([binned, meta]))

            # Query external library
            l_idx, r_idx = lib_ext.query_window(pos_mass, ppm=20.0)
            ext_hits: dict[str, dict[str, Any]] = {}
            top_ref_smi = ""
            top_ref_cos = 0.0

            if r_idx > l_idx:
                for ri in range(l_idx, r_idx):
                    ref_smi = lib_ext.smiles[ri]
                    if is_val and ref_smi == pos_smi:
                        continue  # Prevent validation query-vs-itself evidence leakage (C1)
                    delta = prec_mz - lib_ext.precursor_mzs[ri]
                    cos_sim, n_peaks = fast_mutual_cosine(
                        q_mzs, q_ints, lib_ext.mzs_list[ri], lib_ext.intens_list[ri], delta=delta
                    )
                    if cos_sim > 0.10:
                        r_ce = lib_ext.collision_energies[ri]
                        ce_diff = abs(ce_val - r_ce) if (np.isfinite(ce_val) and np.isfinite(r_ce)) else float("nan")
                        if ref_smi not in ext_hits or cos_sim > ext_hits[ref_smi]["cos"]:
                            ext_hits[ref_smi] = {
                                "cos": cos_sim,
                                "n_peaks": n_peaks,
                                "ce_diff": ce_diff,
                                "n_supporting": int(lib_ext.n_supporting[ri]),
                                "source_count": int(lib_ext.source_counts[ri]),
                            }
                        if cos_sim > top_ref_cos:
                            top_ref_cos = cos_sim
                            top_ref_smi = ref_smi

            # Sample G - 1 hard negatives
            neg_indices = catalog_index.sample_group_negatives(
                pos_smi=pos_smi,
                pos_formula=pos_formula,
                pos_mass=pos_mass,
                target_count=args.group_size - 1,
                ext_candidate_hits=ext_hits,
                rng=rng,
            )
            cand_smis = [pos_smi] + [catalog_index.smiles_list[i] for i in neg_indices]
            cand_formulas = [pos_formula] + [catalog_index.formula_list[i] for i in neg_indices]
            cand_masses = [pos_mass] + [catalog_index.mass_array[i] for i in neg_indices]

            # Evidence & Morgan vectors
            morgans = []
            ev_list = []
            ref_fp = None
            if top_ref_smi:
                ref_mol = Chem.MolFromSmiles(top_ref_smi)
                if ref_mol:
                    ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=1024)

            for c_smi, c_form, c_mass in zip(cand_smis, cand_formulas, cand_masses):
                # Morgan sim
                sim = 0.0
                if ref_fp:
                    c_mol = Chem.MolFromSmiles(c_smi)
                    if c_mol:
                        c_fp = AllChem.GetMorganFingerprintAsBitVect(c_mol, 2, nBits=1024)
                        sim = float(DataStructs.TanimotoSimilarity(ref_fp, c_fp))
                morgans.append(sim)

                # Evidence vector
                hit = ext_hits.get(c_smi)
                ppm_err = abs(prec_mz - (c_mass + 1.0078)) / (c_mass + 1.0078) * 1e6
                ev = extract_candidate_evidence_vector(
                    hit=hit,
                    ppm_error=ppm_err,
                    tier=1 if ppm_err <= 20.0 else 2,
                    prec_mz=prec_mz,
                    is_isomer=(c_form == pos_formula),
                )
                ev_list.append(torch.from_numpy(ev))

            # Put truth at position 0
            groups.append({
                "spec_tensor": spec_tensor,
                "cand_smis": cand_smis,
                "morgans": morgans,
                "ev_vectors": ev_list,
                "truth_idx": 0,
            })

        return groups

    t_grp = time.time()
    train_groups = build_listwise_groups(list(train_mols_set), is_val=False, max_count=args.n_train)
    val_groups = build_listwise_groups(list(val_mols_set), is_val=True, max_count=args.n_val)
    print(f"Built {len(train_groups)} training groups and {len(val_groups)} validation groups in {time.time()-t_grp:.1f}s!")

    # Free heavy libraries
    del df_ref, df_ext, d_smiles, d_masses, d_precs, d_ces, d_mzs, d_ints
    gc.collect()

    graph_cache: dict[str, Data] = {}
    train_dataset = ListwiseCandidateGroupDataset(train_groups, graph_cache)
    val_dataset = ListwiseCandidateGroupDataset(val_groups, graph_cache)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=listwise_collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=listwise_collate_fn,
        num_workers=0,
    )

    # 4. Initialize Models
    print("\n[4/5] Initializing Stage 5 v2.1 Models...", flush=True)
    spec_encoder = SpectrumEncoder(embed_dim=256).to(device)
    spec_ckpt = ARTIFACTS_DIR / "stage02/exp2a/checkpoints/best.pt"
    spec_data = torch.load(spec_ckpt, map_location=device, weights_only=False)
    spec_encoder.load_state_dict(spec_data.get("model_state_dict", spec_data))
    spec_encoder.eval()

    mol_encoder = MoleculeGNN(embed_dim=256).to(device)
    gnn_ckpt = ARTIFACTS_DIR / "stage03/exp3a/checkpoints/best.pt"
    gnn_data = torch.load(gnn_ckpt, map_location=device, weights_only=False)
    mol_encoder.load_state_dict(gnn_data.get("model_state_dict", gnn_data))

    reranker = CrossModalRerankerV2(embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(device)

    # Optional warm-start from stage05 v2 best checkpoint if available
    v2_best = ARTIFACTS_DIR / "stage05/exp5_v2/checkpoints/best.pt"
    if v2_best.exists():
        try:
            v2_data = torch.load(v2_best, map_location=device, weights_only=False)
            if "reranker_state_dict" in v2_data:
                reranker.load_state_dict(v2_data["reranker_state_dict"])
                print("Warm-started CrossModalRerankerV2 from Stage 5 v2 checkpoint!")
        except Exception as e:
            print(f"Notice: warm-start fallback to Xavier init: {e}")

    optimizer = torch.optim.AdamW([
        {"params": mol_encoder.parameters(), "lr": args.lr_gnn, "weight_decay": 0.01},
        {"params": reranker.parameters(), "lr": args.lr_reranker, "weight_decay": 0.01},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 5. Training Loop
    print("\n[5/5] Training Stage 5 v2.1 Listwise MRR Reranker...", flush=True)
    print(f"{'Epoch':<6} | {'Train Loss':<12} | {'Train MRR@25':<14} | {'Val Loss':<10} | {'Val MRR@25':<12} | {'Time':<6}")
    print("-" * 75)

    best_val_mrr = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()

        train_m = train_one_epoch_listwise(
            spec_encoder=spec_encoder,
            mol_encoder=mol_encoder,
            reranker=reranker,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            tau=args.tau,
            k=25,
            fine_tune_gnn=True,
        )
        scheduler.step()

        val_m = evaluate_val_listwise(
            spec_encoder=spec_encoder,
            mol_encoder=mol_encoder,
            reranker=reranker,
            loader=val_loader,
            device=device,
            tau=args.tau,
            k=25,
        )

        ep_time = time.time() - t_ep

        print(
            f"{epoch:<6d} | {train_m['train_loss']:<12.4f} | {train_m['train_mrr']:<14.4f} | "
            f"{val_m['val_loss']:<10.4f} | {val_m['val_mrr']:<12.4f} | {ep_time:<5.1f}s",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_m["train_loss"],
            "train_mrr": train_m["train_mrr"],
            "val_loss": val_m["val_loss"],
            "val_mrr": val_m["val_mrr"],
        })

        if val_m["val_mrr"] > best_val_mrr:
            best_val_mrr = val_m["val_mrr"]
            best_ckpt_path = ckpt_dir / "best.pt"
            torch.save({
                "epoch": epoch,
                "mol_encoder_state_dict": mol_encoder.state_dict(),
                "reranker_state_dict": reranker.state_dict(),
                "val_mrr": best_val_mrr,
                "metrics": val_m,
            }, best_ckpt_path)

    # Save last checkpoint and training history
    last_ckpt_path = ckpt_dir / "last.pt"
    torch.save({
        "epoch": args.epochs,
        "mol_encoder_state_dict": mol_encoder.state_dict(),
        "reranker_state_dict": reranker.state_dict(),
        "val_mrr": val_m["val_mrr"],
    }, last_ckpt_path)

    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 85)
    print(f"  Stage 5 v2.1 Training Complete in {time.time()-t_start:.1f}s!")
    print(f"  Best Validation MRR@25: {best_val_mrr:.4f}")
    print(f"  Checkpoint saved to: {best_ckpt_path}")
    print("=" * 85, flush=True)


if __name__ == "__main__":
    main()
