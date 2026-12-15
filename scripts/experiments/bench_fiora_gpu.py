import sys, time, zipfile, types, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIORA_ROOT = ROOT / "artifacts" / "ref_datasets" / "fiora_os_v1"
DEPS_DIR = ROOT / "artifacts" / "scratch" / "fiora_pydeps"
DEPS_DIR.mkdir(parents=True, exist_ok=True)

# Unpack pure-python wheels (none-any) if not yet unpacked
for whl in sorted((FIORA_ROOT / "wheels").glob("*-any.whl")):
    marker = DEPS_DIR / (whl.name + ".ok")
    if not marker.exists():
        with zipfile.ZipFile(whl, "r") as zf:
            zf.extractall(DEPS_DIR)
        marker.write_text("ok", encoding="utf-8")

sys.path.insert(0, str(DEPS_DIR))
sys.path.insert(0, str(FIORA_ROOT / "source"))

# PyG must be imported before any torch_scatter shim
import torch
import torch_geometric

# Add pure-torch torch_scatter shim if torch_scatter not installed
try:
    import torch_scatter  # noqa: F401
except ModuleNotFoundError:
    sys.path.append(str(ROOT / "artifacts" / "ref_datasets" / "iceberg" / "shim"))

# Stub optional display/ontology/plotting packages via meta_path (like ice_runner.py)
import importlib.machinery as _im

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

missing_opt = [m for m in ("IPython", "dill", "fastobo", "matplotlib", "pylab", "seaborn") if __import__("importlib.util").util.find_spec(m) is None]
sys.meta_path.insert(0, _StubFinder(missing_opt))

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from fiora.GNN.FioraModel import FioraModel
from fiora.MS.SimulationFramework import SimulationFramework
from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.MOL.Metabolite import Metabolite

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
t_load = time.perf_counter() - t0
print(f"FIORA loaded on {device} in {t_load:.2f}s | version={params.get('version')}")

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

# Benchmark on 5 real NP slates (top-25 candidates, both [M+H]+ and [M-H]- if present)
import json
rows = json.loads((ROOT / "artifacts" / "mist_np_gate_20261212" / "baseline_rows.json").read_text())["rows"]
pq = json.loads((ROOT / "artifacts" / "mist_np_gate_20261212" / "primary_queries.json").read_text())["rows"]
meta = json.loads((ROOT / "artifacts" / "scratch" / "np_gate_per_spec_meta.json").read_text())["by_raw_key14"]
specs_by_rk = {r["raw_key14"]: r["spectra"] for r in pq}

dc_rows = [r for r in rows if r["tier"] == "DC"]
# Pick 5 molecules that have valid FIORA spectra (at least one negative mode too)
sample_rows = []
for r in dc_rows:
    rk = r["raw_truth_key14"]
    m_specs = meta[rk]["spectra"]
    has_neg = any(sp["adduct"] in ("[M-H]-", "[M]-") and sp["ce_mean"] and 1.0 < sp["ce_mean"] <= 100.0 for sp in m_specs)
    if has_neg:
        sample_rows.append(r)
    if len(sample_rows) >= 5:
        break

t_bench0 = time.perf_counter()
n_cands_ok = 0
n_preds = 0
for r in sample_rows:
    rk = r["raw_truth_key14"]
    m_specs = meta[rk]["spectra"]
    conds = sorted({(sp["adduct"], sp["ce_mean"]) for sp in m_specs if sp["adduct"] in ("[M+H]+", "[M-H]-", "[M]+", "[M]-") and sp["ce_mean"] and 1.0 < sp["ce_mean"] <= 100.0})
    for smi in r["ordered_smiles"][:25]:
        try:
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            m.add_metadata({"name": "q", "collision_energy": float(conds[0][1]), "instrument": "HCD", "precursor_mode": conds[0][0]}, setup_enc, rt_enc)
            m.fragment_MOL(depth=1)
            n_cands_ok += 1
        except Exception as e:
            continue
        for ad, ev in conds:
            m.add_metadata({"name": "q", "collision_energy": float(ev), "instrument": "HCD", "precursor_mode": ad}, setup_enc, rt_enc)
            with torch.no_grad():
                out = sim.simulate_and_score(m, model, "compiled_probsALL", query_peaks=None)
            p = out["sim_peaks"]
            assert len(p["mz"]) > 0
            n_preds += 1

t_bench = time.perf_counter() - t_bench0
peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
print(f"Bench 5 mols (x25 cands): cands_ok={n_cands_ok}, preds={n_preds}, elapsed={t_bench:.2f}s ({t_bench/5:.2f}s/mol, {n_preds/t_bench:.1f} pred/s), peak_vram_mb={peak_mb:.1f}")
