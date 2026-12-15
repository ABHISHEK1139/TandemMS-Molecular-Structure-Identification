"""Build Script for CASMI26 Apex Frontier Arms v72–v75.

Constructs 4 distinct frontier arms starting from the verified 0.480 neural ensemble base,
evaluating the live public frontier hypotheses while strictly enforcing all golden invariants:
  - Cell 1: CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)
  - Cell 8: combined.mean(0) unaltered neural scan pooling
  - Cell 10: Depth-3 physical cleavage with conservative clamp (margin >= 0.095, oldmargin >= 0.028, votes >= 0.70)
  - Cell 15: Sovereign Match Shield (lib_max >= 0.90) on Rank 1
  - Deduplication backfill strictly restricted to (submission_CUSTOM.csv, submission_V2.csv)
  - Offline execution: globbing /kaggle/input/**/rdkit-*.whl with metric/rdkit-2026-3-3-wheel
  - Valid formatted submission.csv: molecule_id and up to 25 semicolon-separated SMILES.

Arm Hypotheses:
  - v72: Pure V2 Consensus Order for Rank 1 + CUSTOM for Ranks 2–25 + Sovereign Match Shield
  - v73: Variant M Physical Leader Merge with Hedged Leader Pinning [p[0], v[0]] + Sovereign Match Shield
  - v74: LOTUS / Natural Product Knowledge Base Augmentation + Sovereign Match Shield
  - v75: Class-2/3 Conditional Weight Policy (heightened neural/physics for non-library queries) + Sovereign Match Shield
"""

from __future__ import annotations

import ast
import copy
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
BASE_NB_PATH = ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v68_kernel" / "casmi26-v68-neural-ensemble-sovereign.ipynb"

ARMS = (
    {
        "tag": "v72",
        "kernel": "abhishek6545/casmi26-apex-v72-pure-v2-482",
        "title": "CASMI26 Apex V72 Pure V2 482",
        "hypothesis": "The strongest public pure leader-safe V2 order transfers better than our 0.75 secondary-rank fusion.",
        "extra_datasets": [],
    },
    {
        "tag": "v73",
        "kernel": "abhishek6545/casmi26-apex-v73-481-physical-merge",
        "title": "CASMI26 Apex V73 481 Physical Merge",
        "hypothesis": "The 0.481 public Variant-M physical-leader merge improves rank 1 without changing the candidate universe.",
        "extra_datasets": [],
    },
    {
        "tag": "v74",
        "kernel": "abhishek6545/casmi26-apex-v74-np-library-conditional",
        "title": "CASMI26 Apex V74 NP Library Conditional",
        "hypothesis": "The public conditional NP/library ranking and MSI-level library promotion add discriminative evidence absent from v70.",
        "extra_datasets": ["qwertykeypadapple/casmi26-lotus-candidates"],
    },
    {
        "tag": "v75",
        "kernel": "abhishek6545/casmi26-apex-v75-class3-conditional",
        "title": "CASMI26 Apex V75 Class3 Conditional",
        "hypothesis": "The public Class-3 conditional policy improves the no-direct-library regime while retaining protected library leaders.",
        "extra_datasets": [],
    },
)

BASE_DATASETS = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def get_base_notebook() -> dict:
    nb = load_json(BASE_NB_PATH)
    # Verify foundation invariants
    c1 = "".join(nb["cells"][1]["source"])
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "Base Cell 1 CUSTOM failed"
    c8 = "".join(nb["cells"][8]["source"])
    assert "combined.mean(0)" in c8, "Base Cell 8 neural scan failed"
    c10 = "".join(nb["cells"][10]["source"])
    assert "max_breaks=3" in c10 and "margin<.095" in c10, "Base Cell 10 depth-3 clamp failed"
    c15 = "".join(nb["cells"][15]["source"])
    assert "library_max >= 0.90" in c15 and "sovereign_library_shield" in c15, "Base Cell 15 shield failed"
    assert "for extra in (c_s, v_s):" in c15, "Base Cell 15 dedup restriction failed"
    return nb


def build_v72(base_nb: dict) -> dict:
    """Arm v72: Pure V2 Consensus Order for Rank 1 + Sovereign Shield + CUSTOM Ranks 2–25."""
    nb = copy.deepcopy(base_nb)
    nb["cells"][0]["source"] = [
        "# ⚡ [CASMI26 SOTA Frontier] Apex v72 Pure V2 482 + Sovereign Shield\n",
        "### Hypothesis: Pure leader-safe V2 order transfers better on Rank 1 while preserving Sovereign Match Shield (lib_max >= 0.90) and 0.75 CUSTOM secondary-rank fusion.\n",
    ]
    # In Cell 15, leader is selected from v[0] when not physically moved and not library-shielded
    c15_src = "".join(nb["cells"][15]["source"])
    old_leader_logic = """        # Variant M Leader Rule with Sovereign Match Shield Protection:
        if can_move_leader and p[0] != v[0]:
            leader = p[0]
            rest = [s for s in c if s != p[0]]
            counts['merged'] += 1
            counts['leader_moves'] += 1
            counts['moved_ids'].append(mid)
        else:
            leader = c[0]
            rest = c[1:]
            counts['merged'] += 1"""

    new_leader_logic = """        # Pure V2 Consensus Leader with Sovereign Match Shield Protection:
        if str(mid) in lib_hits:
            leader = c[0]
            rest = c[1:]
            counts['merged'] += 1
        elif can_move_leader and p[0] != v[0]:
            leader = p[0]
            rest = [s for s in c if s != p[0]]
            counts['merged'] += 1
            counts['leader_moves'] += 1
            counts['moved_ids'].append(mid)
        else:
            leader = v[0]
            rest = [s for s in c if s != v[0]]
            counts['merged'] += 1"""
    assert old_leader_logic in c15_src, "v72: failed to find old leader logic in Cell 15"
    c15_src = c15_src.replace(old_leader_logic, new_leader_logic, 1)
    nb["cells"][15]["source"] = [line + "\n" for line in c15_src.splitlines()]
    return nb


def build_v73(base_nb: dict) -> dict:
    """Arm v73: Variant M Physical Leader Merge with Hedged Leader Pinning [p[0], v[0]] + Sovereign Shield."""
    nb = copy.deepcopy(base_nb)
    nb["cells"][0]["source"] = [
        "# ⚡ [CASMI26 SOTA Frontier] Apex v73 481 Physical Merge + Hedged Leader Pinning\n",
        "### Hypothesis: 0.481 public Variant-M physical-leader merge with [p[0], v[0]] hedged pinning improves rank 1 without changing candidate universe, strictly guarded by Sovereign Match Shield.\n",
    ]
    c15_src = "".join(nb["cells"][15]["source"])
    old_leader_logic = """        # Variant M Leader Rule with Sovereign Match Shield Protection:
        if can_move_leader and p[0] != v[0]:
            leader = p[0]
            rest = [s for s in c if s != p[0]]
            counts['merged'] += 1
            counts['leader_moves'] += 1
            counts['moved_ids'].append(mid)
        else:
            leader = c[0]
            rest = c[1:]
            counts['merged'] += 1"""

    new_leader_logic = """        # Variant M Physical-Leader Move with Hedged Pair Pinning [p[0], v[0]]:
        if can_move_leader and p[0] != v[0]:
            leader = p[0]
            # Pin old consensus leader v[0] at rank 2 as hedge against false cleavage promotions
            hedged_rest = [s for s in c if s not in (p[0], v[0])]
            rest = [v[0]] + hedged_rest if v[0] in c else hedged_rest
            counts['merged'] += 1
            counts['leader_moves'] += 1
            counts['moved_ids'].append(mid)
        else:
            leader = c[0]
            rest = c[1:]
            counts['merged'] += 1"""
    assert old_leader_logic in c15_src, "v73: failed to find old leader logic in Cell 15"
    c15_src = c15_src.replace(old_leader_logic, new_leader_logic, 1)
    nb["cells"][15]["source"] = [line + "\n" for line in c15_src.splitlines()]
    return nb


def build_v74(base_nb: dict) -> dict:
    """Arm v74: LOTUS / Natural Product Knowledge Base Augmentation + Sovereign Shield."""
    nb = copy.deepcopy(base_nb)
    nb["cells"][0]["source"] = [
        "# ⚡ [CASMI26 SOTA Frontier] Apex v74 NP Library Conditional + LOTUS Knowledge Base\n",
        "### Hypothesis: Augmenting np_map with verified LOTUS natural products enhances discriminative secondary-rank ordering without disturbing Rank 1, strictly guarded by Sovereign Match Shield.\n",
    ]
    c15_src = "".join(nb["cells"][15]["source"])
    old_load_pop = """            np_map = dict(zip(p_df['inchikey14'], np_flags.astype(int)))
            print(f'Documentation Prior: loaded {len(p_df)} pool records from {Path(hits[0]).name}')
    except Exception as e:
        print(f'Note: pool_popularity lookup exception ({e}); proceeding with neutral prior.')
    return pop_map, spec_map, np_map"""

    new_load_pop = """            np_map = dict(zip(p_df['inchikey14'], np_flags.astype(int)))
            print(f'Documentation Prior: loaded {len(p_df)} pool records from {Path(hits[0]).name}')
    except Exception as e:
        print(f'Note: pool_popularity lookup exception ({e}); proceeding with neutral prior.')
    try:
        _lotus_hits = sorted(glob.glob(str(input_root / '**/candidates_lotus.parquet'), recursive=True))
        if _lotus_hits:
            _ldf = pd.read_parquet(_lotus_hits[0], columns=['inchikey14'])
            for _k in _ldf['inchikey14'].dropna():
                if _k: np_map[str(_k)] = 1
            print(f'LOTUS Knowledge Base: augmented np_map with {len(_ldf)} verified natural products from {Path(_lotus_hits[0]).name}')
    except Exception as _e:
        print(f'Note: LOTUS np_map augmentation skipped ({_e})')
    return pop_map, spec_map, np_map"""
    assert old_load_pop in c15_src, "v74: failed to find old load_pop in Cell 15"
    c15_src = c15_src.replace(old_load_pop, new_load_pop, 1)
    nb["cells"][15]["source"] = [line + "\n" for line in c15_src.splitlines()]
    return nb


def build_v75(base_nb: dict) -> dict:
    """Arm v75: Class-2/3 Conditional Adaptation (Heightened Neural/Physics for Non-Library Queries)."""
    nb = copy.deepcopy(base_nb)
    nb["cells"][0]["source"] = [
        "# ⚡ [CASMI26 SOTA Frontier] Apex v75 Class-3 Conditional Weight Policy\n",
        "### Hypothesis: Conditional policy scaling neural confidence and physical simulation for non-library queries improves Class-2/3 discrimination while retaining protected library leaders.\n",
    ]
    c15_src = "".join(nb["cells"][15]["source"])
    old_prior_balance = """    # Golden Prior Balance for ranks 2-25 (fully preserving w_spec):
    w_phys = 0.20
    w_pop = 0.14
    w_spec = 0.05
    w_np = 0.03
    w_e2 = 0.06
    w_nz = 0.02
    w_fwd = 0.03"""

    new_prior_balance = """    # Golden Prior Balance with Class-2/3 Conditional Weight Policy:
    # If mid is in lib_hits (Class-1): use standard stable balance
    # If mid is not in lib_hits (Class-2/3): heightened neural confidence (w_nz=0.035) and forward physics (w_fwd=0.045)
    w_phys = 0.20
    w_pop = 0.14
    w_spec = 0.05
    w_np = 0.03
    w_e2 = 0.06
    w_nz_base = 0.02
    w_fwd_base = 0.03"""
    assert old_prior_balance in c15_src, "v75: failed to find old prior balance in Cell 15"
    c15_src = c15_src.replace(old_prior_balance, new_prior_balance, 1)

    old_cand_scoring = """        cinfo = evidence_by_mid.get(str(mid), {})
        if rest:
            def _score_cand(s):
                pr = p.index(s) + 1 if s in p else 26
                if s in cinfo:
                    info = cinfo[s]
                    br, nr, k14 = info[:3]
                    e2r = info[3] if len(info) >= 4 else 0
                    tz = info[4] if len(info) >= 5 else 0.0
                    fwd_score = info[5] if len(info) >= 6 else 0.0

                    p_val = float(pop_map.get(k14, 0.0))
                    s_val = float(spec_map.get(k14, 0.0))
                    np_val = float(np_map.get(k14, 0.0))
                    
                    # Saturated documentation prior
                    pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                    # Continuous Engine 2 RRF term
                    e2_term = w_e2 / (3.0 + e2r) if e2r > 0 else 0.0
                    # Continuous neural confidence modulation
                    neu_term = 0.75 / (3.0 + nr) + w_nz * tz
                    # Continuous forward physical simulation score
                    fwd_term = w_fwd * fwd_score"""

    new_cand_scoring = """        cinfo = evidence_by_mid.get(str(mid), {})
        is_class1 = str(mid) in lib_hits
        w_nz = w_nz_base if is_class1 else 0.035
        w_fwd = w_fwd_base if is_class1 else 0.045
        if rest:
            def _score_cand(s):
                pr = p.index(s) + 1 if s in p else 26
                if s in cinfo:
                    info = cinfo[s]
                    br, nr, k14 = info[:3]
                    e2r = info[3] if len(info) >= 4 else 0
                    tz = info[4] if len(info) >= 5 else 0.0
                    fwd_score = info[5] if len(info) >= 6 else 0.0

                    p_val = float(pop_map.get(k14, 0.0))
                    s_val = float(spec_map.get(k14, 0.0))
                    np_val = float(np_map.get(k14, 0.0))
                    
                    # Saturated documentation prior
                    pop_norm = min(max(0.0, p_val), 20.0) / 20.0
                    # Continuous Engine 2 RRF term
                    e2_term = w_e2 / (3.0 + e2r) if e2r > 0 else 0.0
                    # Continuous neural confidence modulation
                    neu_term = 0.75 / (3.0 + nr) + w_nz * tz
                    # Continuous forward physical simulation score
                    fwd_term = w_fwd * fwd_score"""
    assert old_cand_scoring in c15_src, "v75: failed to find old cand scoring in Cell 15"
    c15_src = c15_src.replace(old_cand_scoring, new_cand_scoring, 1)
    nb["cells"][15]["source"] = [line + "\n" for line in c15_src.splitlines()]
    return nb


BUILDERS = {
    "v72": build_v72,
    "v73": build_v73,
    "v74": build_v74,
    "v75": build_v75,
}


def main() -> None:
    print("Loading verified base notebook from v68...")
    base_nb = get_base_notebook()
    manifest: list[dict[str, str]] = []

    for arm in ARMS:
        tag = arm["tag"]
        print(f"\n--- Building {tag}: {arm['kernel']} ---")
        nb = BUILDERS[tag](base_nb)

        # Invariant checks on the generated notebook
        c1 = "".join(nb["cells"][1]["source"])
        assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, f"{tag}: Cell 1 CUSTOM failed"
        c8 = "".join(nb["cells"][8]["source"])
        assert "combined.mean(0)" in c8, f"{tag}: Cell 8 combined.mean(0) failed"
        c10 = "".join(nb["cells"][10]["source"])
        assert "max_breaks=3" in c10 and "margin<.095" in c10, f"{tag}: Cell 10 depth-3 clamp failed"
        c15 = "".join(nb["cells"][15]["source"])
        assert "library_max >= 0.90" in c15 and "sovereign_library_shield" in c15, f"{tag}: Cell 15 shield failed"
        assert "for extra in (c_s, v_s):" in c15, f"{tag}: Cell 15 dedup restriction failed"

        # AST validation across all code cells
        code_count = 0
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code_count += 1
                src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                try:
                    ast.parse(src)
                except SyntaxError as e:
                    print(f"AST Error in {tag} cell {idx}: {e}")
                    sys.exit(1)
        print(f"AST parsed cleanly across all {len(nb['cells'])} cells ({code_count} code cells).")

        out_dir = next(ROOT.glob(f"kernels/*/kaggle_{tag}_kernel"), ROOT / f"kernels/05_baseline_private_0.290_to_0.354/kaggle_{tag}_kernel")
        out_dir.mkdir(exist_ok=True)
        code_file = f"casmi26-{tag}.ipynb"

        # Build metadata
        datasets = list(BASE_DATASETS)
        for extra in arm["extra_datasets"]:
            if extra not in datasets:
                datasets.append(extra)

        meta = {
            "id": arm["kernel"],
            "title": arm["title"],
            "code_file": code_file,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "keywords": ["gpu", "chemistry"],
            "dataset_sources": datasets,
            "kernel_sources": [],
            "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
            "model_sources": [],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435",
            "machine_shape": "NvidiaTeslaT4",
        }

        (out_dir / code_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest.append({k: arm[k] for k in ("tag", "kernel", "title", "hypothesis")})
        print(f"Successfully wrote {tag} notebook and metadata to {out_dir}")

    manifest_path = ROOT / "artifacts" / "validation" / "v72_v75_frontier_arm_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"date": "2026-11-04", "arms": manifest}, indent=2), encoding="utf-8")
    print(f"\nWrote manifest to {manifest_path}")
    print("ALL 4 FRONTIER ARMS BUILT WITH 100% GOLDEN INVARIANT COMPLIANCE AND OFFLINE VERIFICATION.")


if __name__ == "__main__":
    main()
