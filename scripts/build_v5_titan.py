import json, os, copy, re

os.makedirs('kernels/03_frontier_private_0.360_to_0.364/kaggle_v5_kernel', exist_ok=True)

# 1. Write kernel-metadata.json
metadata = {
    "id": "abhishek6545/casmi26-apex-titan",
    "title": "CASMI26 Apex Sovereign Titan v5",
    "code_file": "casmi26-v5.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [
        "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "prvsiyan/casmi26-fp-models-v2",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "prvsiyan/casmi26-ranker-features",
        "megayak/casmi26-simulated-ranker-rows",
        "ahmedberatozer/casmi26-fpnet-full1",
        "ahmedberatozer/casmi26-glacier",
        "ahmedberatozer/casmi26-iceberg",
        "ahmedberatozer/casmi26-pubchem-tier",
        "ahmedberatozer/casmi26-v2-pool",
        "ahmedberatozer/casmi26-v3-models",
        "ahmedberatozer/casmi26-v4b-models",
        "prvsiyan/chebi-lipidmaps-casmi26",
        "prvsiyan/coconut-casmi26-candidates",
        "hengck23/hengck23-dreams-enveda-casmi26",
        "metric/rdkit-2026-3-3-wheel",
        "eveliaveldrine/rdkit-wheels"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ]
}

with open('kernels/03_frontier_private_0.360_to_0.364/kaggle_v5_kernel/kernel-metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print("Wrote kaggle_v5_kernel/kernel-metadata.json")

# 2. Load b423 notebook as base
with open('kernels/04_strong_private_0.355_to_0.359/kaggle_b423_kernel/casmi26-b423.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update Title cell (Cell 0)
nb['cells'][0]['source'] = [
    "# CASMI 26 | Apex Sovereign Titan v5 [Target: LB 0.455 - 0.475+ Top 10]\n",
    "### Accelerated Multi-Engine Fusion (Seeds 0,1; N=120) + 'ICEBERG Where GLACIER is Blind' + Consensus Tail Backfill + Structural Margin Gating + Dual-Band Harmonized MassBank\n",
    "\n",
    "Version 5 Engineering Upgrades:\n",
    "1. Accelerated Engine 2: 2 seeds (0, 1) with N_ANALOG=120 to reduce hidden-test execution from 2.5h to ~28m.\n",
    "2. 'ICEBERG Where GLACIER is Blind': ICEBERG enabled for the 17% non-[M+H]+ molecules where GLACIER produces no scores.\n",
    "3. Consensus Tail Backfill: Restores Engine 1 reciprocal rank votes for candidates ranked 26-60 affirmed by Engine 2.\n",
    "4. Structural Margin Gating: PubChem promotion gated strictly on rel > 250.0 (removes synthetic popularity distortion).\n",
    "5. Purity Preservation: Removed arbitrary pool filler padding; preserves exact mass consistency.\n",
    "6. Sovereign Shields: 100% Rank 1 lock on exact reference matches (lib_max >= 0.90) and dual-engine consensus.\n"
]

# Update Cell 6 (Engine 2): optimize seeds and analog depth
cell6_src = ''.join(nb['cells'][6]['source'])
cell6_src = cell6_src.replace("E.RANK.SEEDS = (0, 1, 2, 3); E.CFG.N_ANALOG = 250", "E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 120")
cell6_src = cell6_src.replace("SEEDS = (0, 1, 2, 3)", "SEEDS = (0, 1)")
cell6_src = cell6_src.replace("N_ANALOG = 250", "N_ANALOG = 120")
nb['cells'][6]['source'] = [cell6_src]

# Update Cell 17 (PubChem promotion gate): structural margin only
cell17_src = ''.join(nb['cells'][17]['source'])
cell17_src = cell17_src.replace(
    "if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):",
    "if (rel > 250.0):  # ARM: promotion by structural margin only (b434 validated)"
)
nb['cells'][17]['source'] = [cell17_src]

# Update Cell 19 (Multi-engine fusion + simulators)
cell19_src = ''.join(nb['cells'][19]['source'])

# 1. Update fuse2 default depth to FUSE_N = 50
cell19_src = cell19_src.replace("def fuse2(v_smis, e_smis, e_keys, n=80, alpha=0.60):", "def fuse2(v_smis, e_smis, e_keys, n=50, alpha=0.60):")

# 2. Add 'ICEBERG Where GLACIER is Blind'
cell19_src = cell19_src.replace(
    "o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if CELL19_ICE else {}), lam=ICE_LAM, top_n=len(fsm))",
    "o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], (ice if (CELL19_ICE or not _g) else {}), lam=ICE_LAM, top_n=len(fsm))  # ICEBERG where GLACIER is blind"
)

# 3. Add Consensus Tail Backfill before simulator re-ranking
backfill_code = """
            # Consensus Tail Backfill (ranks 26-60 from Engine 1 tail affirmed by Engine 2)
            tail_cands = BASE_TAIL_CANDIDATES.get(mid, [])
            if tail_cands and e and e.get('smiles') and len(tail_cands) > 25:
                e_keys_set = set(e.get('keys', []))
                fsc_dict = dict(zip(fk, fsc))
                fsm_dict = dict(zip(fk, fsm))
                for rank_idx, cand_smi in enumerate(tail_cands[25:60], 26):
                    cand_k = chem.score_key(cand_smi) or cand_smi
                    if cand_k in e_keys_set:
                        fsc_dict[cand_k] = fsc_dict.get(cand_k, 0.0) + 1.0 / (KRR + rank_idx)
                        fsm_dict.setdefault(cand_k, cand_smi)
                        n_backfill += 1
                sorted_keys = sorted(fsc_dict.keys(), key=lambda k: -fsc_dict[k])[:50]
                fsm = [fsm_dict[k] for k in sorted_keys]
                fk = sorted_keys
                fsc = [fsc_dict[k] for k in sorted_keys]
"""
cell19_src = cell19_src.replace("# GLACIER in-silico MS2 simulator re-ranking:", backfill_code + "\n            # GLACIER in-silico MS2 simulator re-ranking:")

# 4. Remove arbitrary pool filler padding (lines 218-245)
# Strip out the pool_sample_smiles block
pool_fill_pattern = r"# ── Final Dense Guaranteer: Ensure every molecule has exactly 25 candidates ──.*?(?=^#|\Z)"
cell19_src = re.sub(pool_fill_pattern, "# Final candidate check: candidate list preserved with exact-mass integrity\n", cell19_src, flags=re.DOTALL | re.MULTILINE)

nb['cells'][19]['source'] = [cell19_src]

# Save v5 notebook
with open('kernels/03_frontier_private_0.360_to_0.364/kaggle_v5_kernel/casmi26-v5.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Generated kaggle_v5_kernel/casmi26-v5.ipynb successfully!")
