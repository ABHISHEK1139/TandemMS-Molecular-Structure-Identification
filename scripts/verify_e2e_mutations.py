"""Empirical mutation testing and sensitivity harness for CASMI 2026 E2E Test Suite.

Author: Challenger 1 (CASMI 2026 E2E Testing Track)
Date: 2026-11-12
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

results = []

def run_cmd(cmd_list):
    return subprocess.run(cmd_list, capture_output=True, text=True, cwd=str(PROJECT_ROOT))

def run_pytest(args, expect_fail=False, label=""):
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + args
    res = run_cmd(cmd)
    passed = (res.returncode == 0)
    killed = (res.returncode != 0) if expect_fail else passed
    status = "KILLED (PASS)" if killed else "SURVIVED (FAIL)"
    results.append({
        "label": label,
        "expect_fail": expect_fail,
        "returncode": res.returncode,
        "status": status,
        "output": res.stdout.strip()[:300],
        "err": res.stderr.strip()[:300]
    })
    print(f"[{status}] {label}: exit={res.returncode}")
    if not killed:
        print("  Stdout:", res.stdout[:200])
        print("  Stderr:", res.stderr[:200])
    return res

def main():
    print("=" * 70)
    print("1. BASELINE EXECUTION VERIFICATION")
    print("=" * 70)
    run_pytest(["tests/e2e"], expect_fail=False, label="Baseline full 67-test suite")

    print("\n" + "=" * 70)
    print("2. EMPIRICAL SENSITIVITY & FAULT INJECTION (MUTATION TESTS)")
    print("=" * 70)

    # Mutant 1: Network module injection into submission_script.py
    sub_script = PROJECT_ROOT / "kaggle_submission_kernel" / "submission_script.py"
    sub_backup = sub_script.read_text(encoding="utf-8")
    try:
        sub_script.write_text("import urllib.request\n" + sub_backup, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f1_offline_execution_zero_network_imports"],
            expect_fail=True,
            label="Mutant 1: Injected 'import urllib.request' into submission_script.py"
        )
    finally:
        sub_script.write_text(sub_backup, encoding="utf-8")

    # Mutant 2: enable_internet=True in kernel-metadata.json
    meta_path = PROJECT_ROOT / "kaggle_submission_kernel" / "kernel-metadata.json"
    meta_backup = meta_path.read_text(encoding="utf-8")
    try:
        meta_data = json.loads(meta_backup)
        meta_data["enable_internet"] = True
        meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f1_kernel_metadata_offline_and_offline_rdkit_dataset"],
            expect_fail=True,
            label="Mutant 2: Mutated kernel-metadata.json enable_internet=True"
        )
    finally:
        meta_path.write_text(meta_backup, encoding="utf-8")

    # Mutant 3: Missing RDKit dataset in kernel-metadata.json
    try:
        meta_data = json.loads(meta_backup)
        meta_data["dataset_sources"] = ["some/other-dataset"]
        meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f1_kernel_metadata_offline_and_offline_rdkit_dataset"],
            expect_fail=True,
            label="Mutant 3: Stripped offline RDKit dataset from kernel-metadata.json"
        )
    finally:
        meta_path.write_text(meta_backup, encoding="utf-8")

    # Mutant 4: Corrupt CLEAN_7_ADDUCTS [M+H]+ value in scripts/build_sota_submission_kernel.py
    builder_path = PROJECT_ROOT / "scripts" / "build_sota_submission_kernel.py"
    builder_backup = builder_path.read_text(encoding="utf-8")
    try:
        corrupted_builder = builder_backup.replace(
            "'[M+H]+': 1.007276,",
            "'[M+H]+': 1.057276,"
        )
        builder_path.write_text(corrupted_builder, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f2_clean_7_adduct_mass_constants_accuracy"],
            expect_fail=True,
            label="Mutant 4: Corrupted [M+H]+ mass by +0.05 Da in CLEAN_7_ADDUCTS"
        )
    finally:
        builder_path.write_text(builder_backup, encoding="utf-8")

    # Mutant 5: Inject unauthorized water-loss adduct into CLEAN_7_ADDUCTS
    try:
        corrupted_builder = builder_backup.replace(
            "CLEAN_7_ADDUCTS = {",
            "CLEAN_7_ADDUCTS = {'[M-H2O+H]+': -17.0027,"
        )
        builder_path.write_text(corrupted_builder, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f2_clean_7_adducts_dictionary_exact_membership"],
            expect_fail=True,
            label="Mutant 5: Injected water-loss adduct [M-H2O+H]+ into CLEAN_7_ADDUCTS"
        )
    finally:
        builder_path.write_text(builder_backup, encoding="utf-8")

    # Mutant 6: Break electron mass sign convention in neutral_mass
    adducts_path = PROJECT_ROOT / "src" / "core" / "adducts.py"
    adducts_backup = adducts_path.read_text(encoding="utf-8")
    try:
        corrupted_adducts = adducts_backup.replace(
            "-(spec.charge * e_mass if spec.positive else -spec.charge * e_mass)",
            "+(spec.charge * e_mass if spec.positive else -spec.charge * e_mass)"
        )
        adducts_path.write_text(corrupted_adducts, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f2_electron_mass_accounting_polarity_direction"],
            expect_fail=True,
            label="Mutant 6: Inverted electron mass sign polarity in neutral_mass"
        )
    finally:
        adducts_path.write_text(adducts_backup, encoding="utf-8")

    # Mutant 7: Break Rank-1 unconditional preservation in dedup_smiles
    conftest_path = PROJECT_ROOT / "tests" / "e2e" / "conftest.py"
    conftest_backup = conftest_path.read_text(encoding="utf-8")
    try:
        # Mutate dedup_smiles so it canonicalizes Rank 1 and dedups everything including Rank 1 or sorts
        corrupted_conftest = conftest_backup.replace(
            "final_cands = [cand_list[0]]",
            "final_cands = sorted(cand_list)"
        )
        conftest_path.write_text(corrupted_conftest, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier1_features.py", "-k", "test_t1_f4_unconditional_rank1_preservation_invariant"],
            expect_fail=True,
            label="Mutant 7: Corrupted dedup_smiles to sort instead of preserving Rank 1"
        )
    finally:
        conftest_path.write_text(conftest_backup, encoding="utf-8")

    # Mutant 8: Corrupt Sovereign Match Shield default LIB_TAU
    try:
        corrupted_builder = builder_backup.replace(
            "lib_tau: float = 0.825,",
            "lib_tau: float = 0.700,"
        )
        builder_path.write_text(corrupted_builder, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier3_combinations.py", "-k", "test_t3_04_feature1_feature5_kernel_ast_contains_sovereign_shield_constants"],
            expect_fail=True,
            label="Mutant 8: Corrupted Sovereign Shield LIB_TAU to 0.700"
        )
    finally:
        builder_path.write_text(builder_backup, encoding="utf-8")

    # Mutant 9: Inject Silver Tier into Sovereign Shield Cell 23 source
    try:
        corrupted_builder = builder_backup.replace(
            "# === CELL 23: SOVEREIGN MATCH SHIELD",
            "# === CELL 23: SOVEREIGN MATCH SHIELD\n    TAU_SILVER = 0.65\n    K_SILVER = 6\n"
        )
        builder_path.write_text(corrupted_builder, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier3_combinations.py", "-k", "test_t3_04_feature1_feature5_kernel_ast_contains_sovereign_shield_constants"],
            expect_fail=True,
            label="Mutant 9: Re-injected TAU_SILVER into Sovereign Shield source"
        )
    finally:
        builder_path.write_text(builder_backup, encoding="utf-8")

    # Mutant 10: Break _as_ce_scalar to fail on numpy arrays
    try:
        corrupted_conftest = conftest_backup.replace(
            "if isinstance(ce, (list, tuple, np.ndarray)):",
            "if False:"
        )
        conftest_path.write_text(corrupted_conftest, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier4_scenarios.py", "-k", "test_t4_scen3_timstof_sodium_multi_ce_array_handling"],
            expect_fail=True,
            label="Mutant 10: Broken _as_ce_scalar multi-CE array parsing"
        )
    finally:
        conftest_path.write_text(conftest_backup, encoding="utf-8")

    # Mutant 11: Break MockCandidatePool window search interval logic
    try:
        corrupted_conftest = conftest_backup.replace(
            "b = np.searchsorted(self.mass, t * (1.0 + ppm / 1e6), 'right')",
            "b = np.searchsorted(self.mass, t * (1.0 + ppm / 1e6), 'left')"
        )
        conftest_path.write_text(corrupted_conftest, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier2_boundaries.py", "-k", "test_t2_f3_exact_boundary_closed_interval_inclusivity"],
            expect_fail=True,
            label="Mutant 11: Altered window searchsorted boundary inclusivity ('left' instead of 'right')"
        )
    finally:
        conftest_path.write_text(conftest_backup, encoding="utf-8")

    # Mutant 12: Corrupt fleet submission row count (399 instead of 400)
    t4_path = PROJECT_ROOT / "tests" / "e2e" / "test_tier4_scenarios.py"
    t4_backup = t4_path.read_text(encoding="utf-8")
    try:
        corrupted_t4 = t4_backup.replace(
            "sub_rows = [{\"molecule_id\": mid, \"smiles\": smiles_str} for mid in molecule_ids]",
            "sub_rows = [{\"molecule_id\": mid, \"smiles\": smiles_str} for mid in molecule_ids[:-1]]"
        )
        t4_path.write_text(corrupted_t4, encoding="utf-8")
        run_pytest(
            ["tests/e2e/test_tier4_scenarios.py", "-k", "test_t4_scen5_timstof_fleet_submission_format_validation"],
            expect_fail=True,
            label="Mutant 12: Truncated fleet submission to 399 rows"
        )
    finally:
        t4_path.write_text(t4_backup, encoding="utf-8")

    # Summary
    print("\n" + "=" * 70)
    print("MUTATION SUMMARY REPORT")
    print("=" * 70)
    total_mutants = len(results) - 1
    killed_mutants = sum(1 for r in results[1:] if r["status"].startswith("KILLED"))
    print(f"Total Mutants Tested: {total_mutants}")
    print(f"Killed (Detected): {killed_mutants}")
    print(f"Survived (Undetected): {total_mutants - killed_mutants}")
    mutation_score = (killed_mutants / total_mutants) * 100 if total_mutants > 0 else 0
    print(f"Mutation Score: {mutation_score:.1f}%")

if __name__ == "__main__":
    main()
