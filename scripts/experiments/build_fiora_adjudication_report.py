import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "artifacts" / "scratch"

fiora_raw = json.loads((S / "fiora_np_eval_summary.json").read_text(encoding="utf-8"))
fiora_stk = json.loads((S / "fiora_stacked_eval_summary.json").read_text(encoding="utf-8"))
e1_raw = json.loads((S / "e1_np_eval_summary.json").read_text(encoding="utf-8"))
ext2_raw = json.loads((S / "extlib2_np_eval_summary.json").read_text(encoding="utf-8"))
ps_meta = json.loads((S / "np_gate_per_spec_meta.json").read_text(encoding="utf-8"))

def slim_tier(d):
    return {
        "n": d["baseline"]["n"],
        "baseline_MRR@25": round(d["baseline"]["MRR@25"], 6),
        "variant_MRR@25": round(d["mist"]["MRR@25"], 6),
        "delta_MRR@25": round(d["delta_MRR@25"], 6),
        "ci_95": [round(x, 6) for x in d["paired_bootstrap_95pct_delta_MRR@25"]],
        "rescues": d["rescues"],
        "rank1_damage": d["rank1_damage"],
        "changed": d["changed"],
        "eligible": d["eligible"],
    }

def slim_t3(tdict):
    return {t: {k: slim_tier(v) for k, v in tv.items()} for t, tv in tdict.items()}

report = {
    "experiment_id": "swarm_fiora_adjudication_20261214",
    "date": "2026-12-14",
    "author": "upstream-unlock",
    "task": "Assignment #21: FIORA OS v1 runtime/NP-gate eval, multi-spectrum (polarity, adduct, CE-bin) adjudication backtest, and strictly blinded nakhun/casmi26-extlib2 check.",
    "per_spectrum_sidecar_recovery": {
        "file": "artifacts/scratch/np_gate_per_spec_meta.json",
        "stats": ps_meta["stats"],
        "multi_group_mols_strict_ce": 220,
        "multi_group_mols_na_safe": 230,
        "fiora_covered_mols": 219,
        "fiora_covered_specs": 556,
        "neg_mode_fiora_mols": 111,
    },
    "fiora_os_v1": {
        "dataset": "ahmedberatozer/casmi26-fiora-os-v1",
        "local_path": "artifacts/ref_datasets/fiora_os_v1",
        "dependencies": {
            "python_env": "venv_gpu (torch 2.14.1+cu130, rdkit 2026.03.3, torch_geometric)",
            "pure_py_wheels_extracted_to": "artifacts/scratch/fiora_pydeps (appdirs, lark, pyteomics, spectrum_utils, treelib)",
            "torch_scatter": "pure-PyTorch shim from artifacts/ref_datasets/iceberg/shim",
            "stubbed_plotting_only": ["IPython", "dill", "fastobo", "matplotlib", "pylab", "seaborn", "fiora.visualization"],
            "rdkit_conflict": "None (uses RDKit 2026.03.3 natively, unlike ICEBERG/GLACIER 2025.03.6)"
        },
        "runtime_and_vram_benchmark": {
            "device": "NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB)",
            "model_load_s": 0.59,
            "bs1_bench_5mols_x25cands": {"preds": 240, "elapsed_s": 24.48, "s_per_mol": 4.90, "pred_per_s": 9.8, "peak_vram_mb": 77.3},
            "oom_hazard_finding": "EdgePropertyPredictor.concat_node_pairs allocates subgraph_idx_left/right across batch edges, scaling O(B^2). bs=64 OOMed trying to allocate 6.82 GiB; bs=8 triggered Windows WDDM PCIe paging. Fixed cleanly with torch.cuda.set_per_process_memory_fraction(0.60) + adaptive bs=4/2/1 by edge count.",
            "full_np_gate_run": {**fiora_raw["timing"], "oom_fallbacks": 0, "peak_vram_mb_adaptive": 277.5}
        },
        "unshielded_highlights_warning": "Without d_max < 0.80 shield, w=0.5 k1=0 regressed D1 by -0.00581 (top10) / -0.01049 (top25).",
        "shielded_dmax80_vs_baseline": {
            k: {
                "all": slim_t3(fiora_stk[k]["all"]),
                "neg_subset": slim_t3(fiora_stk[k]["neg_subset"]),
            }
            for k in (
                "base_dmax80_negonly0_k1_1_w0.3_top10",
                "base_dmax80_negonly0_k1_0_w0.3_top10",
                "base_dmax80_negonly0_k1_0_w0.5_top10",
                "base_dmax80_negonly1_k1_1_w0.5_top25",
                "base_dmax80_negonly1_k1_0_w0.5_top10",
            )
        },
        "stacked_on_v164_fix1_ens52_m035": {
            k: {
                "all": slim_t3(fiora_stk[k]["all"]),
                "neg_subset": slim_t3(fiora_stk[k]["neg_subset"]),
            }
            for k in (
                "v164_dmax80_negonly0_k1_1_w0.15_top10",
                "v164_dmax80_negonly0_k1_1_w0.3_top25",
                "v164_dmax80_negonly1_k1_1_w0.15_top10",
                "v164_dmax80_negonly1_k1_1_w0.3_top25",
                "v164_dmax80_negonly1_k1_1_w0.5_top25",
            )
        },
        "verdict": "Standalone shielded FIORA helps negative-mode/Rank-1-unlocked slates (+0.02891 negD2 / +0.00356 DC / +0.00122 D1 at w=0.5 top10), but once stacked on v164 (fix1_ens52_m0.35), neg-only Rank 2-25 adds at most +0.00016 DC / +0.00000 D1 / +0.00016 D2 (noise, and ~5s/mol GPU cost). Do NOT add standalone FIORA to v164/v165 for Kaggle unless paired inside E1 or restricted to negative-only low-runtime slice."
    },
    "e1_multispectrum_adjudication": {
        "cohort": {"unique_slates": 563, "per_spec_jobs_v10_v9_cp_v11": 2014, "strict_ce_mols": 220, "na_safe_mols": 230},
        "over_post_iter17_keep1": {
            k: slim_t3(e1_raw["arms"][k]["full_cohort"])
            for k in (
                "post_iter17_adjudicate_top2_noshield_nasafe0_fiora0",
                "post_iter17_adjudicate_top2_dmax0.825_nasafe0_fiora0",
                "post_iter17_adjudicate_top2_dmax0.8_nasafe0_fiora0",
                "post_iter17_adjudicate_top2_dmax0.8_nasafe0_fiora1",
                "post_iter17_adjudicate_top2_dmax0.8_nasafe1_fiora1",
            )
        },
        "stacked_on_v164_fix1_ens52_m035_summary": {
            "note": "Tested raw 4-neural E1 adjudicating v164 Rank-1 vs Rank-2 (artifacts/scratch/eval_e1_on_v164.py, task-544)",
            "nasafe0_sh0.80_skipC2_1": {"DC_delta": -0.00245, "DC_dmg": 10, "DC_2to1": 7, "D1_delta": 0.00082, "D2_delta": -0.00082},
            "nasafe0_sh0.825_skipC2_0": {"DC_delta": -0.00163, "DC_dmg": 10, "DC_2to1": 8, "D1_delta": 0.00163, "D2_delta": 0.00408},
            "nasafe1_sh0.825_skipC2_0": {"DC_delta": -0.00082, "DC_dmg": 10, "DC_2to1": 9, "D1_delta": 0.00082, "D2_delta": 0.00490},
        },
        "verdict": "Huge win over KEEP1=True post_iter17 ONLY when shielded by d_max < 0.80/0.825 (up to +0.01307 DC / +0.00163 D1 / +0.02288 D2 with 4-neural + FIORA, vs D1 -0.00735 unshielded). However, v164 (fix1_ens52_m0.35) already captures those Rank-2 rescues, so letting weaker 4-neural E1 override v164 Rank-1 causes 10 damages vs 7-9 rescues on DC (-0.00163..-0.00245). REJECT overriding v164 with 4-neural E1; future multi-spectrum E1 features would need to feed inside ens52 directly."
    },
    "extlib2_blinded_audit": {
        "dataset": "nakhun/casmi26-extlib2",
        "local_path": "artifacts/ref_datasets/extlib2/extlib2",
        "compliance_bug_found": {
            "severity": "HIGH (Host Rule 750330)",
            "nist_rows_in_ext2_meta": 3359,
            "exact_source_label": "GNPS2:GNPS-NIST14-MATCHES",
            "bug": "nb_0532_cells/cell_18.py filters source_library containing 'NIST' on Source A only, leaving Source C (ext2_meta.parquet column 'source') unfiltered if ENABLE_EXTLIB2=True."
        },
        "leakage_and_overlap": ext2_raw["overlap"],
        "arms": {k: slim_t3(v) for k, v in ext2_raw["arms"].items()},
        "verdict": "REJECT ENABLE_EXTLIB2. 591/613 (96.4%) NP-gate raw_key14s overlap extlib2 (explaining fake +0.27167 DC unblinded jump); strictly key14-blinded and NIST-clean, it causes 20 false-positive decoy Rank-1 promotions (cos>=0.80) and loses -0.00148 DC / -0.00734 D2 (or -0.00148 DC / -0.00244 D2 even with KEEP1=True)."
    }
}

out_p = ROOT / "artifacts" / "validation" / "swarm_fiora_adjudication_20261214.json"
out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Wrote", out_p, "size bytes:", out_p.stat().st_size)
