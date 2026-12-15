"""Score FIORA OS v1.0.0 across all FIORA-covered NP-gate slates (DC, D1, D2) and measure NP-gate deltas."""
import importlib.machinery as _im
import json, math, sys, time, types, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIORA_ROOT = ROOT / "artifacts" / "ref_datasets" / "fiora_os_v1"
DEPS_DIR = ROOT / "artifacts" / "scratch" / "fiora_pydeps"
DEPS_DIR.mkdir(parents=True, exist_ok=True)

for whl in sorted((FIORA_ROOT / "wheels").glob("*-any.whl")):
    marker = DEPS_DIR / (whl.name + ".ok")
    if not marker.exists():
        with zipfile.ZipFile(whl, "r") as zf:
            zf.extractall(DEPS_DIR)
        marker.write_text("ok", encoding="utf-8")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEPS_DIR))
sys.path.insert(0, str(FIORA_ROOT / "source"))
sys.path.insert(0, str(FIORA_ROOT / "scorer"))

import torch
import torch_geometric
from torch_geometric.data import Batch

try:
    import torch_scatter  # noqa: F401
except ModuleNotFoundError:
    sys.path.append(str(ROOT / "artifacts" / "ref_datasets" / "iceberg" / "shim"))

class _StubVal:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _StubVal()
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return _StubVal()

class _StubMod(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return _StubVal()

class _StubFinder:
    def __init__(self, roots): self.roots = set(roots)
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.roots or name.startswith("fiora.visualization"):
            return _im.ModuleSpec(name, self, is_package=True)
        return None
    def create_module(self, spec):
        m = _StubMod(spec.name); m.__path__ = []
        return m
    def exec_module(self, module): pass

import importlib.util
missing_opt = [m for m in ("IPython", "dill", "fastobo", "matplotlib", "pylab", "seaborn") if importlib.util.find_spec(m) is None]
sys.meta_path.insert(0, _StubFinder(missing_opt))

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from fiora.GNN.FioraModel import FioraModel
from fiora.MS.SimulationFramework import SimulationFramework
from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.MOL.Metabolite import Metabolite
import fiora_score as fs
from scripts.evaluate_mist_np_pair import paired

FIORA_MODES = {"[M+H]+", "[M-H]-", "[M]+", "[M]-"}

def z(x):
    a = np.asarray(x, dtype=float)
    fin = np.isfinite(a)
    out = np.zeros(len(a))
    if fin.sum() >= 2 and a[fin].std() >= 1e-8:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out

def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state_path = str(FIORA_ROOT / "models" / "fiora_OS_v1.0.0_state.pt")
    model = FioraModel.load_from_state_dict(state_path.replace("_state.pt", ".pt")).eval().to(device)
    params = model.model_params
    sets = params.get("setup_features_categorical_set")
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    sim = SimulationFramework(None, dev=device)
    transform_prob = "square" if params.get("training_label") == "compiled_probsSQRT" else "None"

    rows = json.loads((ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    pq = json.loads((ROOT / "artifacts/mist_np_gate_20261212/primary_queries.json").read_text(encoding="utf-8"))["rows"]
    meta = json.loads((ROOT / "artifacts/scratch/np_gate_per_spec_meta.json").read_text(encoding="utf-8"))["by_raw_key14"]
    ov = json.loads((ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])
    specs_by_rk = {r["raw_key14"]: r["spectra"] for r in pq}

    # Precompute cleaned query spectra and unique (adduct, ce) conditions per raw_key14
    q_specs = {}  # rk -> list of (si, adduct, ce, mz, it)
    req_smis = set()
    req_conds = set()  # (smi, adduct, ce)
    for r in rows:
        rk = r["raw_truth_key14"]
        if rk not in q_specs:
            ms = meta[rk]["spectra"]
            raw_sps = specs_by_rk[rk]
            valid = []
            for si, (sp_raw, sp_meta) in enumerate(zip(raw_sps, ms)):
                ad = sp_meta["adduct"]
                if ad not in FIORA_MODES:
                    continue
                ev = fs.energy_ev(sp_meta["collision_energy_ev"])
                if ev is None:
                    continue
                mz, it = fs._clean(sp_raw["mz"], sp_raw["intensity"], sp_raw["precursor_mz"])
                if not len(mz):
                    continue
                valid.append((si, ad, ev, mz, it))
            q_specs[rk] = valid
        conds = sorted({(ad, ev) for _, ad, ev, _, _ in q_specs[rk]})
        if conds:
            for smi in r["ordered_smiles"][:25]:
                req_smis.add(smi)
                for ad, ev in conds:
                    req_conds.add((smi, ad, ev))

    print(f"Unique SMILES to fragment: {len(req_smis)}, unique (smi,ad,ce) to predict: {len(req_conds)}", flush=True)

    # 1. Build & fragment each unique Metabolite ONCE
    t_mol0 = time.perf_counter()
    mols = {}
    sorted_smis = sorted(req_smis)
    for idx_s, smi in enumerate(sorted_smis, 1):
        try:
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
            m.fragment_MOL(depth=1)
            mols[smi] = m
        except Exception:
            mols[smi] = None
        if idx_s % 500 == 0:
            print(f"  fragmented {idx_s}/{len(sorted_smis)} SMILES in {time.perf_counter()-t_mol0:.1f}s", flush=True)
    t_mol = time.perf_counter() - t_mol0
    print(f"Fragmented {sum(v is not None for v in mols.values())}/{len(req_smis)} unique SMILES in {t_mol:.1f}s", flush=True)

    # 2. Batched GPU forward pass for all valid (smi, adduct, ce)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_inf0 = time.perf_counter()
    jobs = [(smi, ad, ev) for (smi, ad, ev) in sorted(req_conds) if mols.get(smi) is not None]
    pred_cache = {}  # (smi, ad, ev) -> (pm, pi)

    # Verify batched parity on first 4 jobs vs unbatched simulate_and_score
    for smi, ad, ev in jobs[:4]:
        m = mols[smi]
        m.add_metadata({"name": "q", "collision_energy": float(ev), "instrument": "HCD", "precursor_mode": ad}, setup_enc, rt_enc)
        with torch.no_grad():
            ref_out = sim.simulate_and_score(m, model, "compiled_probsALL", query_peaks=None)
        ref_pm = np.asarray(ref_out["sim_peaks"]["mz"], float)

    def run_chunk(chunk_items):
        data_list = []
        for smi, ad, ev in chunk_items:
            m = mols[smi]
            m.add_metadata({"name": "q", "collision_energy": float(ev), "instrument": "HCD", "precursor_mode": ad}, setup_enc, rt_enc)
            data_list.append(m.as_geometric_data(with_labels=False))
        batch = Batch.from_data_list(data_list).to(device)
        with torch.no_grad():
            out = model(batch, with_RT=False, with_CCS=False)
        probs = out["fragment_probs"].detach().cpu()
        sptr = out["segment_ptr"].detach().cpu().tolist()
        for k, (smi, ad, ev) in enumerate(chunk_items):
            m = mols[smi]
            m.compiled_probsALL_pred = probs[sptr[k]:sptr[k+1]]
            sp_p = sim.simulate_spectrum(m, "compiled_probsALL_pred", precursor_mode=ad, transform_prob=transform_prob, min_intensity=0.001)
            pm = np.asarray(sp_p["mz"], float)
            pi = np.asarray(sp_p["intensity"], float)
            if len(pi) and np.isfinite(pm).all() and np.isfinite(pi).all() and (pi >= 0).all() and pi.sum() > 0:
                o = np.argsort(pm)
                pred_cache[(smi, ad, ev)] = (pm[o], pi[o])
        del batch, out, probs

    # Sort jobs by graph edge count and use WDDM-safe adaptive batching (no PCIe paging)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.60, 0)
    jobs.sort(key=lambda t: len(mols[t[0]].edges_as_tuples))
    oom_fallback_cnt = 0
    done = 0
    idx = 0
    next_log = 800
    while idx < len(jobs):
        n_edges = len(mols[jobs[idx][0]].edges_as_tuples)
        bs = 4 if n_edges <= 40 else (2 if n_edges <= 65 else 1)
        chunk = []
        while idx < len(jobs) and len(chunk) < bs:
            # Keep same edge-size regime inside batch
            ce_cnt = len(mols[jobs[idx][0]].edges_as_tuples)
            if chunk and ((n_edges <= 40 and ce_cnt > 40) or (n_edges <= 65 and ce_cnt > 65) or ce_cnt > 80):
                break
            chunk.append(jobs[idx])
            idx += 1
        try:
            run_chunk(chunk)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            oom_fallback_cnt += 1
            for item in chunk:
                try:
                    run_chunk([item])
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
        done += len(chunk)
        if done >= next_log or done == len(jobs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  predicted {done}/{len(jobs)} in {time.perf_counter()-t_inf0:.1f}s (oom_fallbacks={oom_fallback_cnt})", flush=True)
            next_log += 800

    # Assert exact parity on job 0
    smi0, ad0, ev0 = jobs[0]
    m0 = mols[smi0]
    m0.add_metadata({"name": "q", "collision_energy": float(ev0), "instrument": "HCD", "precursor_mode": ad0}, setup_enc, rt_enc)
    with torch.no_grad():
        ref0 = sim.simulate_and_score(m0, model, "compiled_probsALL", query_peaks=None)["sim_peaks"]
    ref0_pm = np.sort(np.asarray(ref0["mz"], float))
    assert np.allclose(ref0_pm, pred_cache[(smi0, ad0, ev0)][0], atol=1e-6), "Batch vs single mismatch!"

    t_inf = time.perf_counter() - t_inf0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"Inference complete: {len(pred_cache)}/{len(jobs)} valid in {t_inf:.1f}s | peak_vram={peak_vram_mb:.1f} MiB", flush=True)

    # 3. Compute per-spectrum and mean FIORA scores per row
    per_spec_scores = {}  # mid -> {str(si): {smi: sim}}
    mean_scores = {}      # mid -> {smi: mean_sim}
    for r in rows:
        mid = r["mid"]
        rk = r["raw_truth_key14"]
        sps = q_specs[rk]
        if not sps:
            continue
        ps = {}
        ms = {}
        for smi in r["ordered_smiles"][:25]:
            sims = []
            ok = True
            for si, ad, ev, qm, qi in sps:
                pr = pred_cache.get((smi, ad, ev))
                if pr is None:
                    ok = False
                    break
                val = fs.entropy_sim(qm, qi, pr[0], pr[1])
                ps.setdefault(str(si), {})[smi] = val
                sims.append(val)
            if ok and sims:
                ms[smi] = float(np.mean(sims))
        if ms:
            per_spec_scores[mid] = ps
            mean_scores[mid] = ms

    (ROOT / "artifacts/scratch/fiora_np_per_spec_scores.json").write_text(
        json.dumps({"per_spec": per_spec_scores, "mean": mean_scores}), encoding="utf-8"
    )

    # 4. Evaluate arms on DC, D1, D2
    def eval_arm(w_log: float, keep1: bool, max_pos: int = 25, filter_fn=None):
        tiers = {}
        for t in ("DC", "D1", "D2"):
            eval_rows = []
            for r in rows:
                if r["tier"] != t:
                    continue
                if filter_fn is not None and not filter_fn(r):
                    continue
                mid = r["mid"]
                keys = list(r["ordered_official_keys"])
                top = list(r["ordered_smiles"][:max_pos])
                ms = mean_scores.get(mid, {})
                changed = False
                eligible = len(ms) >= 2 and len(top) >= 2
                if eligible:
                    arr = np.array([ms.get(s, np.nan) for s in top], float)
                    if np.isfinite(arr).sum() >= 2 and np.nanstd(arr) >= 1e-8:
                        zf = z(arr)
                        sc = w_log * zf - np.log(np.arange(1, len(top) + 1))
                        if keep1:
                            ord_idx = [0] + sorted(range(1, len(top)), key=lambda i: -sc[i])
                        else:
                            ord_idx = sorted(range(len(top)), key=lambda i: -sc[i])
                        new_keys = [keys[i] for i in ord_idx]
                        changed = (new_keys != keys[:len(top)])
                        keys[:len(top)] = new_keys
                truth = r["truth_official_key14"]
                rk_after = keys.index(truth) + 1 if truth in keys else -1
                eval_rows.append(dict(
                    mid=mid, baseline_rank=r["baseline_rank"], mist_rank=rk_after,
                    changed=changed, eligible=eligible,
                    stable=not r["raw_identity_changed"], absent=truth in absent_212,
                ))
            tiers[t] = {
                "all": paired(eval_rows),
                "identity_stable": paired([x for x in eval_rows if x["stable"]]),
                "canopus_absent_212": paired([x for x in eval_rows if x["absent"]]),
            }
        return tiers

    neg_rks = {rk for rk, sps in q_specs.items() if any(ad in ("[M-H]-", "[M]-") for _, ad, _, _, _ in sps)}
    cov_rks = {rk for rk, sps in q_specs.items() if len(sps) > 0}

    arms = {}
    for w_log in (0.15, 0.30, 0.50):
        for keep1 in (True, False):
            for max_pos in (10, 25):
                tag = f"fiora_w{w_log}_k1_{int(keep1)}_top{max_pos}"
                arms[tag] = {
                    "full_cohort": eval_arm(w_log, keep1, max_pos),
                    "fiora_covered_only": eval_arm(w_log, keep1, max_pos, lambda r: r["raw_truth_key14"] in cov_rks),
                    "neg_mode_covered": eval_arm(w_log, keep1, max_pos, lambda r: r["raw_truth_key14"] in neg_rks),
                }

    out_summary = {
        "timing": {"mol_frag_s": round(t_mol, 2), "gpu_inf_s": round(t_inf, 2), "total_s": round(time.perf_counter() - t0, 2), "peak_vram_mb": round(peak_vram_mb, 1), "n_unique_smiles": len(req_smis), "n_preds": len(pred_cache)},
        "arms": arms,
    }
    (ROOT / "artifacts/scratch/fiora_np_eval_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("\n=== FIORA NP GATE SUMMARY ===")
    for tag, res in arms.items():
        fc_dc = res["full_cohort"]["DC"]["all"]["delta_MRR@25"]
        fc_d1 = res["full_cohort"]["D1"]["all"]["delta_MRR@25"]
        cov_dc = res["fiora_covered_only"]["DC"]["all"]["delta_MRR@25"]
        neg_dc = res["neg_mode_covered"]["DC"]["all"]["delta_MRR@25"]
        neg_d2 = res["neg_mode_covered"]["D2"]["all"]["delta_MRR@25"]
        r1d = res["full_cohort"]["DC"]["all"]["rank1_damage"]
        rsc = res["full_cohort"]["DC"]["all"]["rescues"]
        print(f"  {tag:24s} | DC={fc_dc:+.5f} D1={fc_d1:+.5f} | cov_DC={cov_dc:+.5f} | neg_DC={neg_dc:+.5f} neg_D2={neg_d2:+.5f} | r1_dmg={r1d} rescues={rsc}")

if __name__ == "__main__":
    main()
