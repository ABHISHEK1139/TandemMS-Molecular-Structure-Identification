"""Standalone Kaggle runtime helpers for Spec2Mol-NP and DreamsFP D2 integration.

Self-contained (no repo-internal imports) so this file can be shipped directly
inside the `abhishek6545/casmi26-spec2mol-np` Kaggle dataset alongside
`spec2mol_np.py`, `dreams_model.py`, and `spec2mol_np_best.pt`.
"""
from __future__ import annotations

import collections
import glob
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch


def find_asset(pattern: str, root: str = "/kaggle/input") -> str | None:
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return hits[0] if hits else None


def load_spec2mol_np(ckpt_path: str | Path, device: str = "cuda"):
    import spec2mol_np as s2m_mod

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {"nbits": 10226, "d": 320, "layers": 6, "heads": 8, "embed_dim": 256})
    model = s2m_mod.Spec2MolNP(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, cfg


def load_dreams_fp_safe(ckpt_path: str | Path, device: str = "cuda"):
    import dreams_model

    m = dreams_model.load_dreams_fp(str(ckpt_path), device=device)
    if device == "cuda" and torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()[0]
        is_ampere = cap >= 8
        m.backbone.cfg.fourier_fp32 = True
        m.backbone.cfg.attn_fp32 = not is_ampere
        for att in m.backbone.transformer_encoder.atts:
            att.fp32 = bool(m.backbone.cfg.attn_fp32)
    return m


def _autocast_dtype(device: str) -> torch.dtype:
    if device != "cuda" or not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _scale_rms_match(arr: np.ndarray, ref_rms: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    if rms < 1e-8 or not np.isfinite(rms):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr * (ref_rms / rms)).astype(np.float32)


class UnifiedLogitBank:
    """Drop-in wrapper around `fpnet.ModelBank` combining FPNet + DreamsFP D2 + Spec2MolNP.

    Preserves the `.nbits` and `.logits_el(items, bs=64)` contract used by
    `pc_runner.py` / `probe_core2.py` and `vt_runner.py` / `vt_core.py`.
    Uses scalar RMS matching to keep `rel = raw - best_pool_fz` on the exact
    magnitude scale expected by downstream PubChem promotion and VT merge gates.
    """

    def __init__(
        self,
        base_bank: Any = None,
        dreams_model: Any = None,
        s2m_model: Any = None,
        collate_fn: Any = None,
        device: str = "cuda",
        w_base: float = 1.0,
        w_dreams: float = 1.0,
        w_s2m: float = 0.4,
        nbits: int = 10226,
        calibrate_scale: bool = False,
        cal_factor: float = 1.0,
    ):
        self.base_bank = base_bank
        self.dreams_model = dreams_model
        self.s2m_model = s2m_model
        self.collate_fn = collate_fn
        self.device = device
        self.w_base = float(w_base)
        self.w_dreams = float(w_dreams)
        self.w_s2m = float(w_s2m)
        self.nbits = int(getattr(base_bank, "nbits", nbits)) if base_bank is not None else int(nbits)
        self.calibrate_scale = bool(calibrate_scale)
        self.cal_factor = float(cal_factor)
        self._dtype = _autocast_dtype(device)

    @torch.inference_mode()
    def _run_model(self, model: Any, items: Sequence[dict], bs: int = 64, is_s2m: bool = False) -> np.ndarray:
        if not items:
            return np.zeros((0, self.nbits), dtype=np.float32)
        outs = []
        use_amp = self.device == "cuda" and self._dtype != torch.float32
        for s in range(0, len(items), bs):
            inp = self.collate_fn(items[s:s + bs], self.device)
            with torch.autocast("cuda", dtype=self._dtype, enabled=use_amp):
                if is_s2m:
                    fp_log, _, _ = model.encode_spectra(*inp)
                else:
                    fp_log, _ = model(*inp)
            outs.append(fp_log.float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @staticmethod
    def _match_rows_to_base(arr: np.ndarray, mu_b: np.ndarray, sd_b: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        mu_a = arr.mean(axis=1, keepdims=True)
        sd_a = np.maximum(arr.std(axis=1, keepdims=True), 1e-6)
        return (arr - mu_a) * (sd_b / sd_a) + mu_b

    def logits_el(self, items: Sequence[dict], bs: int = 64) -> tuple[np.ndarray, np.ndarray]:
        n = len(items)
        if n == 0:
            return np.zeros((0, self.nbits), np.float32), np.zeros((0, 10), np.float32)

        z_base = None
        el_base = np.zeros((n, 10), np.float32)
        ref_rms = 1.5
        if self.base_bank is not None and self.w_base > 0:
            z_base, el_base = self.base_bank.logits_el(items)
            z_base = np.asarray(z_base, dtype=np.float32)
            r = float(np.sqrt(np.mean(z_base.astype(np.float64) ** 2)))
            if np.isfinite(r) and r > 1e-6:
                ref_rms = r

        acc = np.zeros((n, self.nbits), dtype=np.float64)
        w_sum = 0.0
        use_cal = self.calibrate_scale and z_base is not None and self.w_base > 0
        if use_cal:
            zb64 = z_base.astype(np.float64)
            mu_b = zb64.mean(axis=1, keepdims=True)
            sd_b = np.maximum(zb64.std(axis=1, keepdims=True), 1e-6)
            acc += self.w_base * zb64
            w_sum += self.w_base
            if self.dreams_model is not None and self.w_dreams > 0:
                zd = self._run_model(self.dreams_model, items, bs=bs, is_s2m=False)
                acc += self.w_dreams * self._match_rows_to_base(zd, mu_b, sd_b)
                w_sum += self.w_dreams
            if self.s2m_model is not None and self.w_s2m > 0:
                zs = self._run_model(self.s2m_model, items, bs=bs, is_s2m=True)
                acc += self.w_s2m * self._match_rows_to_base(zs, mu_b, sd_b)
                w_sum += self.w_s2m
            if w_sum <= 0:
                return np.zeros((n, self.nbits), np.float32), el_base
            out = self._match_rows_to_base(acc / w_sum, mu_b, sd_b) * self.cal_factor
            return out.astype(np.float32), el_base

        if z_base is not None and self.w_base > 0:
            acc += self.w_base * z_base.astype(np.float64)
            w_sum += self.w_base
        if self.dreams_model is not None and self.w_dreams > 0:
            zd = self._run_model(self.dreams_model, items, bs=bs, is_s2m=False)
            acc += self.w_dreams * _scale_rms_match(zd, ref_rms).astype(np.float64)
            w_sum += self.w_dreams
        if self.s2m_model is not None and self.w_s2m > 0:
            zs = self._run_model(self.s2m_model, items, bs=bs, is_s2m=True)
            acc += self.w_s2m * _scale_rms_match(zs, ref_rms).astype(np.float64)
            w_sum += self.w_s2m

        if w_sum <= 0:
            return np.zeros((n, self.nbits), np.float32), el_base
        return ((acc / w_sum) * self.cal_factor).astype(np.float32), el_base


def _z_with_stats(x: np.ndarray, mu: float | None = None, sd: float | None = None) -> tuple[np.ndarray, float, float]:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if mu is None or sd is None:
        if ok.sum() <= 1:
            return np.zeros_like(x, dtype=np.float64), 0.0, 1.0
        mu = float(x[ok].mean())
        sd = float(x[ok].std(ddof=0))
        sd = sd if sd > 1e-6 else 1.0
    out = np.zeros_like(x, dtype=np.float64)
    out[ok] = (x[ok] - mu) / sd
    return out, float(mu), float(sd)


def build_mol_items(sub_df: pd.DataFrame, fpnet_mod: Any, chem_mod: Any, sp_mod: Any, max_spec: int = 16):
    spectra = []
    for r in sub_df.itertuples(index=False):
        ce = getattr(r, "collision_energy_ev", None)
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)]
        spectra.append({
            "mz": np.asarray(r.ms2_mzs, np.float64),
            "it": np.asarray(r.ms2_normalized_intensities, np.float64),
            "mode": 1 if "pos" in str(r.ionization_mode).lower() else -1,
            "adduct": str(r.adduct),
            "prec": float(r.precursor_mz),
            "ce": float(ce_arr.mean()) if len(ce_arr) else np.nan,
            "ce_n": max(1, int(len(ce_arr))) if len(ce_arr) else 1,
        })
    spectra = spectra[:max_spec]
    items_s, items_m = [], []
    for s in spectra:
        pm, pi = fpnet_mod.prep_peaks(s["mz"], s["it"], s["prec"])
        ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
        items_s.append(dict(
            mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem_mod.adduct_index(s["adduct"]),
            ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
        ))
    for md in (1, -1):
        grp = [s for s in spectra if s["mode"] == md]
        if not grp:
            continue
        mm, ii = sp_mod.merge_spectra([(s["mz"], s["it"]) for s in grp])
        prec = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet_mod.prep_peaks(mm, ii, prec)
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(
            mz=pm, it=pi, prec=prec, adduct_ix=chem_mod.adduct_index(ad),
            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
        ))
    return items_s, items_m


@torch.inference_mode()
def compute_extra_kit_scores(
    kit_code_dir: str | Path,
    ckpt_dir: str | Path,
    q_groups: dict[str, pd.DataFrame],
    active_mids: Sequence[str],
    uniq_smis: Sequence[str],
    device: str = "cuda",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Score `uniq_smis` using a SpectrumCandidateModel bundle (e.g., x1full) with code from `kit_code_dir`."""
    import importlib.util
    import json
    import sys
    import types

    code_p = Path(kit_code_dir)
    ckpt_p = Path(ckpt_dir)
    pkg = f"_casmi_xkit_{abs(hash((str(code_p), str(ckpt_p)))) % 1000000}"
    if pkg not in sys.modules:
        mod_pkg = types.ModuleType(pkg)
        mod_pkg.__path__ = [str(code_p)]
        sys.modules[pkg] = mod_pkg
    for nm in ("features", "model"):
        full = f"{pkg}.{nm}"
        if full not in sys.modules:
            src_file = ckpt_p / f"{nm}.py"
            if not src_file.is_file():
                src_file = code_p / f"{nm}.py"
            sp = importlib.util.spec_from_file_location(full, src_file)
            md = importlib.util.module_from_spec(sp)
            sys.modules[full] = md
            sp.loader.exec_module(md)

    feat = sys.modules[f"{pkg}.features"]
    cls = sys.modules[f"{pkg}.model"].SpectrumCandidateModel
    cfg_file = ckpt_p / "config_used.json"
    if not cfg_file.is_file():
        cfg_file = code_p / "config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    model = cls(cfg).to(device).eval()
    ck = torch.load(ckpt_p / "final_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])

    fbits = int(cfg["fp_bits"])
    F2 = np.zeros((len(uniq_smis), fbits), dtype=np.float32)
    ok2 = np.zeros(len(uniq_smis), dtype=bool)
    for i, s in enumerate(uniq_smis):
        try:
            F2[i] = feat.structure(s, fbits)[-1]
            ok2[i] = True
        except Exception:
            pass

    m_chunks = []
    for s in range(0, len(uniq_smis), 2048):
        Ft = torch.as_tensor(F2[s:s + 2048], device=device, dtype=torch.float32)
        m_chunks.append(model.encode_molecules(Ft).float())
    M_EMB = torch.cat(m_chunks, dim=0) if m_chunks else torch.zeros((0, int(cfg["embedding"])), device=device)
    F2_T = torch.as_tensor(F2, device=device, dtype=torch.float32)

    tau = float(cfg["temperature"])
    wfp = float(cfg["fp_score_weight"])
    scores_by_mid: dict[str, np.ndarray] = {}
    for mid in active_mids:
        qsub = q_groups.get(mid)
        if qsub is None or qsub.empty:
            continue
        recs = []
        for row in qsub.itertuples(index=False):
            try:
                pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg["max_peaks"])
                if n < cfg["min_peaks"]:
                    continue
                m, a = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                recs.append((pk, n, m, a))
            except Exception:
                continue
        if not recs:
            continue
        cos_all, fp_all = [], []
        for st in range(0, len(recs), 64):
            b = recs[st:st + 64]
            x = torch.tensor(np.stack([v[0] for v in b]), device=device)
            lengths = torch.tensor([v[1] for v in b], device=device, dtype=torch.long)
            meta = torch.tensor(np.stack([v[2] for v in b]), device=device)
            adduct = torch.tensor([v[3] for v in b], device=device, dtype=torch.long)
            Z, P = model.encode_spectra(x, lengths, meta, adduct)
            cos_all.append((Z.float() @ M_EMB.T).cpu().numpy())
            fp_all.append((P.float() @ F2_T.T / fbits).cpu().numpy())
        comb = (np.concatenate(cos_all, axis=0) / tau + wfp * np.concatenate(fp_all, axis=0)).mean(axis=0)
        comb[~ok2] = np.nan
        scores_by_mid[mid] = comb.astype(np.float64)
    return scores_by_mid, ok2


@torch.inference_mode()
def rescore_main_and_outsiders(
    main_parquet: str | Path,
    outsider_parquet: str | Path | None,
    queries_parquet: str | Path,
    bits_path: str | Path,
    fpnet_mod: Any,
    chem_mod: Any,
    sp_mod: Any,
    dreams_model: Any = None,
    s2m_model: Any = None,
    fpnet_a_model: Any = None,
    weights: dict[str, float] | None = None,
    pos_weights: dict[str, float] | None = None,
    neg_weights: dict[str, float] | None = None,
    extra_kit_bundle: tuple[str | Path, str | Path] | None = None,
    extra_kit_scores: dict[str, dict[str, float]] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Enrich `neural_candidate_features.parquet` (and optional `outsider_neural_features.parquet`)
    with DreamsFP D2 + Spec2MolNP (FP + contrastive) + optional extra kit scorer (`x1`) + optional FPNet A,
    blended with the existing `neural_score` (`kit`) using exact main-list `(mean, std)` normalization so main
    and outsider lists share one calibrated scale. Supports optional polarity-specific weights.
    """
    w = {
        "kit": 0.35,
        "x1": 0.0,
        "d2": 1.00,
        "fpa": 0.50,
        "s2m_fp": 0.25,
        "s2m_ct": 0.25,
        **(weights or {}),
    }
    w_pos = {**w, **(pos_weights or {})}
    w_neg = {**w, **(neg_weights or {})}
    def _max_w(k: str) -> float:
        return max(float(w.get(k, 0.0)), float(w_pos.get(k, 0.0)), float(w_neg.get(k, 0.0)))
    main_df = pd.read_parquet(main_parquet)
    has_out = bool(outsider_parquet and Path(outsider_parquet).is_file())
    out_df = pd.read_parquet(outsider_parquet) if has_out else None
    if out_df is not None and out_df.empty:
        out_df = None
        has_out = False

    bits = np.load(str(bits_path))
    nbits = len(bits)

    # Extract unique SMILES across main + outsiders
    all_smis = set(main_df["smiles"].astype(str).tolist())
    if has_out:
        all_smis.update(out_df["smiles"].astype(str).tolist())
    uniq_smis = sorted(all_smis)
    smi2uid = {s: i for i, s in enumerate(uniq_smis)}

    fp_mat = np.zeros((len(uniq_smis), nbits), dtype=np.float32)
    fp_ok = np.zeros(len(uniq_smis), dtype=bool)
    for i, s in enumerate(uniq_smis):
        fp = chem_mod.raw_fingerprint(s)
        if fp is not None:
            fp_mat[i] = fp[bits].astype(np.float32)
            fp_ok[i] = True

    # Precompute Spec2MolNP molecule embeddings if needed
    mol_emb = None
    dtype = _autocast_dtype(device)
    use_amp = device == "cuda" and dtype != torch.float32
    if s2m_model is not None and _max_w("s2m_ct") > 0:
        chunks = []
        for s in range(0, len(uniq_smis), 2048):
            F = torch.as_tensor(fp_mat[s:s + 2048], device=device, dtype=torch.float32)
            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                chunks.append(s2m_model.encode_molecules(F).float().cpu().numpy())
        mol_emb = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 256), np.float32)

    # Precompute per-molecule spectral query vectors
    q_df = pd.read_parquet(queries_parquet)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    q_groups = {str(m): g for m, g in q_df.groupby("molecule_id", sort=False)}
    active_mids = sorted(set(main_df.loc[main_df["processed"].astype(bool), "molecule_id"].astype(str)))

    items_s_all, map_s = [], []
    items_m_all, map_m = [], []
    for mid in active_mids:
        sub = q_groups.get(mid)
        if sub is None or sub.empty:
            continue
        is_, im_ = build_mol_items(sub, fpnet_mod, chem_mod, sp_mod, max_spec=16)
        items_s_all.extend(is_)
        map_s.extend([mid] * len(is_))
        items_m_all.extend(im_)
        map_m.extend([mid] * len(im_))

    def _batched_fp(model, is_s2m=False):
        def _pass(items):
            if not items:
                return np.zeros((0, nbits), np.float32), np.zeros((0, 256), np.float32)
            fps, zs = [], []
            for s in range(0, len(items), 64):
                inp = fpnet_mod.collate(items[s:s + 64], device)
                with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                    if is_s2m:
                        fl, zsp, _ = model.encode_spectra(*inp)
                        zs.append(zsp.float().cpu().numpy())
                    else:
                        fl, _ = model(*inp)
                fps.append(fl.float().cpu().numpy())
            return np.concatenate(fps, 0), (np.concatenate(zs, 0) if is_s2m else None)

        fs, zs = _pass(items_s_all)
        fm, zm = _pass(items_m_all)
        by_fs, by_fm = collections.defaultdict(list), collections.defaultdict(list)
        for m, v in zip(map_s, fs):
            by_fs[m].append(v)
        for m, v in zip(map_m, fm):
            by_fm[m].append(v)
        fp_out = {}
        z_out = {}
        by_zs, by_zm = collections.defaultdict(list), collections.defaultdict(list)
        if is_s2m:
            for m, v in zip(map_s, zs):
                by_zs[m].append(v)
            for m, v in zip(map_m, zm):
                by_zm[m].append(v)
        for m in active_mids:
            if not by_fs[m]:
                continue
            vs = np.mean(by_fs[m], axis=0)
            fp_out[m] = (0.5 * (vs + np.mean(by_fm[m], axis=0)) if by_fm[m] else vs).astype(np.float32)
            if is_s2m:
                vz = np.mean(by_zs[m], axis=0)
                vz = 0.5 * (vz + np.mean(by_zm[m], axis=0)) if by_zm[m] else vz
                z_out[m] = (vz / max(1e-8, float(np.linalg.norm(vz)))).astype(np.float32)
        return fp_out, z_out

    d2_logits = _batched_fp(dreams_model, False)[0] if (dreams_model is not None and _max_w("d2") > 0) else {}
    fpa_logits = _batched_fp(fpnet_a_model, False)[0] if (fpnet_a_model is not None and _max_w("fpa") > 0) else {}
    s2m_logits, s2m_z = _batched_fp(s2m_model, True) if (s2m_model is not None and (_max_w("s2m_fp") > 0 or _max_w("s2m_ct") > 0)) else ({}, {})
    x1_by_mid: dict[str, np.ndarray] = {}
    x1_ok = np.ones(len(uniq_smis), dtype=bool)
    if _max_w("x1") > 0:
        if extra_kit_scores is not None:
            for m in active_mids:
                smap = extra_kit_scores.get(m)
                if smap is not None:
                    arr = np.array([smap.get(s, np.nan) for s in uniq_smis], dtype=np.float64)
                    x1_by_mid[m] = arr
        elif extra_kit_bundle is not None:
            x1_by_mid, x1_ok = compute_extra_kit_scores(
                extra_kit_bundle[0], extra_kit_bundle[1], q_groups, active_mids, uniq_smis, device=device
            )

    # Determine per-molecule polarity (pos if >=50% positive spectra)
    mol_is_pos = {}
    for mid_s, qsub in q_groups.items():
        n_pos = int(qsub["ionization_mode"].astype(str).str.lower().str.contains("pos").sum())
        mol_is_pos[mid_s] = n_pos >= (len(qsub) - n_pos)

    # Score main and apply exact main (mu, sd) to outsiders
    out_groups = {str(m): g.index.to_numpy() for m, g in out_df.groupby("molecule_id", sort=False)} if has_out else {}
    main_new = main_df["neural_score"].astype(np.float64).to_numpy().copy()
    out_new = out_df["neural_score"].astype(np.float64).to_numpy().copy() if has_out else None

    rescored_mols = 0
    for mid, grp in main_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        if not bool(grp["processed"].iloc[0]):
            continue
        m_idx = grp.index.to_numpy()
        o_idx = out_groups.get(mid_s)

        m_uids = np.array([smi2uid[s] for s in grp["smiles"].astype(str)], dtype=np.int64)
        m_F = fp_mat[m_uids]
        m_valid = fp_ok[m_uids]
        m_fsum = m_F.sum(axis=1).astype(np.float64)
        m_fnorm = np.sqrt(np.maximum(1.0, m_fsum))

        if o_idx is not None and len(o_idx) > 0:
            o_uids = np.array([smi2uid[s] for s in out_df.loc[o_idx, "smiles"].astype(str)], dtype=np.int64)
            o_F = fp_mat[o_uids]
            o_valid = fp_ok[o_uids]
            o_fsum = o_F.sum(axis=1).astype(np.float64)
            o_fnorm = np.sqrt(np.maximum(1.0, o_fsum))
        else:
            o_uids = None
            o_F = None
            o_valid = None
            o_fsum = None
            o_fnorm = None

        comb_m = np.zeros(len(m_idx), dtype=np.float64)
        comb_o = np.zeros(len(o_idx), dtype=np.float64) if o_idx is not None else None
        wm = w_pos if mol_is_pos.get(mid_s, True) else w_neg

        # Existing kit score (per-row neural_ok for outsiders so 1 bad SMILES never drops kit for valid outsiders)
        if wm.get("kit", 0.0) > 0 and bool(grp["neural_ok"].all()):
            zk, mu_k, sd_k = _z_with_stats(main_df.loc[m_idx, "neural_score"].to_numpy())
            comb_m += wm["kit"] * zk
            if o_idx is not None and len(o_idx) > 0 and comb_o is not None:
                o_kit_ok = out_df.loc[o_idx, "neural_ok"].astype(bool).to_numpy()
                if o_kit_ok.any():
                    raw_ok = np.where(o_kit_ok, out_df.loc[o_idx, "neural_score"].astype(np.float64).to_numpy(), np.nan)
                    zo, _, _ = _z_with_stats(raw_ok, mu_k, sd_k)
                    comb_o += wm["kit"] * zo

        def _add_fp_chan(weight: float, vec_map: dict[str, np.ndarray], tan_w: float = 0.0, dn_w: float = 0.0):
            nonlocal comb_m, comb_o
            vec = vec_map.get(mid_s)
            if weight <= 0 or vec is None:
                return False
            dot_w = max(0.0, 1.0 - float(tan_w) - float(dn_w))
            dot_m = (m_F @ vec).astype(np.float64)
            raw_m = np.where(m_valid, dot_m, np.nan)
            zm, mu, sd = _z_with_stats(raw_m)
            chan_m = dot_w * zm

            dot_o = (o_F @ vec).astype(np.float64) if (o_F is not None and comb_o is not None) else None
            chan_o = np.zeros(len(o_F), dtype=np.float64) if dot_o is not None else None
            if dot_o is not None and dot_w > 0:
                raw_o = np.where(o_valid, dot_o, np.nan)
                zo, _, _ = _z_with_stats(raw_o, mu, sd)
                chan_o += dot_w * zo

            if dn_w > 0:
                raw_dn_m = np.where(m_valid, dot_m / m_fnorm, np.nan)
                zdn_m, mu_dn, sd_dn = _z_with_stats(raw_dn_m)
                chan_m += float(dn_w) * zdn_m
                if dot_o is not None and chan_o is not None:
                    raw_dn_o = np.where(o_valid, dot_o / o_fnorm, np.nan)
                    zdn_o, _, _ = _z_with_stats(raw_dn_o, mu_dn, sd_dn)
                    chan_o += float(dn_w) * zdn_o

            if tan_w > 0:
                p = 1.0 / (1.0 + np.exp(-np.clip(vec.astype(np.float64), -20.0, 20.0)))
                p2 = float((p * p).sum())
                fp_m = (m_F @ p).astype(np.float64)
                raw_tan_m = np.where(m_valid, fp_m / np.maximum(1e-9, m_fsum + p2 - fp_m), np.nan)
                zt_m, mu_t, sd_t = _z_with_stats(raw_tan_m)
                chan_m += float(tan_w) * zt_m
                if dot_o is not None and chan_o is not None:
                    fp_o = (o_F @ p).astype(np.float64)
                    raw_tan_o = np.where(o_valid, fp_o / np.maximum(1e-9, o_fsum + p2 - fp_o), np.nan)
                    zt_o, _, _ = _z_with_stats(raw_tan_o, mu_t, sd_t)
                    chan_o += float(tan_w) * zt_o

            comb_m += weight * chan_m
            if chan_o is not None and comb_o is not None:
                comb_o += weight * chan_o
            return True

        used_extra = False
        if wm.get("x1", 0.0) > 0 and mid_s in x1_by_mid:
            x1_vec = x1_by_mid[mid_s]
            raw_x1_m = np.where(m_valid & x1_ok[m_uids], x1_vec[m_uids], np.nan)
            zx_m, mu_x, sd_x = _z_with_stats(raw_x1_m)
            comb_m += wm["x1"] * zx_m
            if o_uids is not None and comb_o is not None:
                raw_x1_o = np.where(o_valid & x1_ok[o_uids], x1_vec[o_uids], np.nan)
                zx_o, _, _ = _z_with_stats(raw_x1_o, mu_x, sd_x)
                comb_o += wm["x1"] * zx_o
            used_extra = True
        used_extra |= _add_fp_chan(wm.get("d2", 0.0), d2_logits, tan_w=wm.get("d2_tan", 0.0), dn_w=wm.get("d2_dn", 0.0))
        used_extra |= _add_fp_chan(wm.get("fpa", 0.0), fpa_logits, tan_w=wm.get("fpa_tan", 0.0), dn_w=wm.get("fpa_dn", 0.0))
        used_extra |= _add_fp_chan(wm.get("s2m_fp", 0.0), s2m_logits)
        if wm.get("s2m_ct", 0.0) > 0 and mol_emb is not None and mid_s in s2m_z:
            zq = s2m_z[mid_s]
            raw_m = np.where(m_valid, (mol_emb[m_uids] @ zq).astype(np.float64), np.nan)
            zm, mu, sd = _z_with_stats(raw_m)
            comb_m += wm["s2m_ct"] * zm
            if o_uids is not None and comb_o is not None:
                raw_o = np.where(o_valid, (mol_emb[o_uids] @ zq).astype(np.float64), np.nan)
                zo, _, _ = _z_with_stats(raw_o, mu, sd)
                comb_o += wm["s2m_ct"] * zo
            used_extra = True

        if used_extra:
            # Final molecule-level standardization on main, mirrored to outsiders
            zf_m, mu_f, sd_f = _z_with_stats(comb_m)
            main_new[m_idx] = zf_m
            main_df.loc[m_idx, "neural_ok"] = True
            if comb_o is not None and out_new is not None:
                zf_o, _, _ = _z_with_stats(comb_o, mu_f, sd_f)
                out_new[o_idx] = zf_o
                out_df.loc[o_idx, "neural_ok"] = out_df.loc[o_idx, "neural_ok"].astype(bool) | o_valid
            rescored_mols += 1

    main_df["neural_score"] = main_new
    tmp_m = str(main_parquet) + ".tmp"
    main_df.to_parquet(tmp_m, index=False)
    os.replace(tmp_m, str(main_parquet))

    if has_out and out_df is not None and out_new is not None:
        out_df["neural_score"] = out_new
        tmp_o = str(outsider_parquet) + ".tmp"
        out_df.to_parquet(tmp_o, index=False)
        os.replace(tmp_o, str(outsider_parquet))

    return {
        "rescored_molecules": rescored_mols,
        "total_active": len(active_mids),
        "unique_smiles": len(uniq_smis),
        "has_outsiders": has_out,
        "weights": w,
    }
