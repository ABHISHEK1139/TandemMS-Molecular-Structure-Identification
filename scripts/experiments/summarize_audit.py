import json

d = json.loads(open("artifacts/validation/swarm_gap_audit_20261214.json", encoding="utf-8").read())
np_g = d["np_gate"]

print("=== 1. DECOMPOSITION & KEEP1 & ORACLES (all=612, stable=580, absent=212, absent_stable=199) ===")
for tier in ("DC", "D1", "D2"):
    for c in ("all", "identity_stable", "canopus_absent_212", "canopus_absent_stable_199"):
        dec = np_g["decomposition"][tier][c]
        b = dec["baseline"]
        k1 = np_g["keep1_audit"][tier][c]
        orc = np_g["oracles"][tier][c]
        v3 = dec["v163_vs_baseline"]
        v2 = dec["v162_vs_baseline"]
        sf = dec["r2_25_formula_split"]
        c2w = dec["c2a_all_weak_uncapped_vs_baseline"]
        print(f"[{tier} | {c} (n={b['n']})] base_mrr={b['MRR@25']:.6f} R1={b['Recall@1']:.4f} R5={b['Recall@5']:.4f} R25={b['Recall@25']:.4f} cov={b['pool_coverage']:.4f}")
        print(f"   counts: r1={b['n_r1']}, r2_5={b['n_r2_5']}, r6_25={b['n_r6_25']}, gt25={b['n_gt25']}, absent={b['n_absent']}")
        print(f"   mrr_lost: absent={b['mrr_lost_absent']:.6f}, gt25={b['mrr_lost_gt25']:.6f}, r6_25={b['mrr_lost_r6_25']:.6f}, r2_5={b['mrr_lost_r2_5']:.6f}, in_top25={b['mrr_lost_in_top25_total']:.6f}")
        print(f"   r2_25 formula: total={sf['total_r2_25']}, same={sf['same_formula_r1_count']} (lost={sf['same_formula_mrr_lost_to_r1']:.6f}), diff={sf['diff_formula_r1_count']} (lost={sf['diff_formula_mrr_lost_to_r1']:.6f}), by_dmax={sf['by_dmax']}")
        print(f"   v162={v2['new_mrr25']:.6f} ({v2['delta_mrr25']:+.6f}) | v163={v3['new_mrr25']:.6f} ({v3['delta_mrr25']:+.6f}, r1_dmg={v3['rank1_damage']}, res={v3['rescues_total']}) | c2a_all_uncap={c2w['delta_mrr25']:+.6f} (res={c2w['rescues_total']}, dmg={c2w['rank1_damage']})")
        print(f"   KEEP1 left post-v163: r2_only={k1['post_v163_at_rank2_count']} ({k1['post_v163_at_rank2_mrr_left_on_table']:.6f}), r2_25={k1['post_v163_r2_25_count']} ({k1['post_v163_r2_25_mrr_left_on_table']:.6f})")
        print(f"   ORACLES: top25_R1free={orc['top25_R1_unlocked_all']['new_mrr25']:.6f} ({orc['top25_R1_unlocked_all']['delta_mrr25']:+.6f}), d<0.825={orc['top25_R1_unlocked_dmax_lt_0.825']['delta_mrr25']:+.6f}, d<0.80={orc['top25_R1_unlocked_dmax_lt_0.80']['delta_mrr25']:+.6f}, same_form={orc['top25_R1_unlocked_same_formula']['delta_mrr25']:+.6f}, KEEP1_top25={orc['top25_R1_locked_KEEP1']['delta_mrr25']:+.6f}, gt25_to_R1={orc['full_pool_rescue_gt25_ONLY_to_R1']['delta_mrr25']:+.6f}")

print("\n=== 2. SPLITS ON ALL (n=612) ===")
for tier in ("DC", "D1", "D2"):
    print(f"--- {tier} by d_max ---")
    for b, v in np_g["splits"][tier]["by_dmax"].items():
        print(f"  {b:10s}: n={v['baseline']['n']:3d}, base={v['baseline']['MRR@25']:.4f} (R1={v['baseline']['Recall@1']:.3f}, R25={v['baseline']['Recall@25']:.3f}), v163={v['v163']['MRR@25']:.4f} ({v['delta_v163']:+.5f}), oracle_R1free={v['oracle_top25_r1_unlocked_mrr']:.4f}")
    print(f"--- {tier} by polarity ---")
    for p, v in np_g["splits"][tier]["by_polarity"].items():
        print(f"  {p:12s}: n={v['baseline']['n']:3d}, base={v['baseline']['MRR@25']:.4f} (R1={v['baseline']['Recall@1']:.3f}, R25={v['baseline']['Recall@25']:.3f}), v163={v['v163']['MRR@25']:.4f} ({v['delta_v163']:+.5f})")
    print(f"--- {tier} by adduct_blind ---")
    for p, v in np_g["splits"][tier]["by_adduct_blind"].items():
        print(f"  {p:24s}: n={v['baseline']['n']:3d}, base={v['baseline']['MRR@25']:.4f}, v163={v['v163']['MRR@25']:.4f} ({v['delta_v163']:+.5f})")
    print(f"--- {tier} by primary_adduct ---")
    for p, v in np_g["splits"][tier]["by_primary_adduct"].items():
        print(f"  {p:16s}: n={v['baseline']['n']:3d}, base={v['baseline']['MRR@25']:.4f}, R1={v['baseline']['Recall@1']:.3f}, R25={v['baseline']['Recall@25']:.3f}, v163={v['v163']['MRR@25']:.4f}")

print("\n=== 3. STANDALONE SIGNALS (DC/D1/D2 all & absent_212) ===")
for k, v in np_g["standalone_signals"].items():
    print(f"  {k:38s}: DC={v['DC']['all']['delta_mrr25']:+.5f} (abs={v['DC']['all']['new_mrr25']:.4f}) | D1={v['D1']['all']['delta_mrr25']:+.5f} | D2={v['D2']['all']['delta_mrr25']:+.5f} | DC_abs212={v['DC']['canopus_absent_212']['delta_mrr25']:+.5f}")

print("\n=== 4. MULTI-SIGNAL COMBOS (R1-locked vs R1-unlocked) ===")
for k, v in np_g["multi_signal_combos"].items():
    dc, d1, d2 = v["DC"]["all"], v["D1"]["all"], v["D2"]["all"]
    dca = v["DC"]["canopus_absent_212"]
    print(f"  {k:38s}: DC={dc['delta_mrr25']:+.5f} (res={dc['rescues_total']}, dmg={dc['rank1_damage']}) | D1={d1['delta_mrr25']:+.5f} (res={d1['rescues_total']}, dmg={d1['rank1_damage']}) | D2={d2['delta_mrr25']:+.5f} (res={d2['rescues_total']}, dmg={d2['rank1_damage']}) | DC_212={dca['delta_mrr25']:+.5f}")

print("\n=== 5. FULL-POOL >25 RESCUE TESTS ===")
for k, v in np_g["fullpool_gt25_tests"].items():
    dc, d1, d2 = v["DC"]["all"], v["D1"]["all"], v["D2"]["all"]
    print(f"  {k:38s}: DC={dc['delta_mrr25']:+.5f} (gt25->1={dc['rescues_gt25_to_1']}) | D1={d1['delta_mrr25']:+.5f} (gt25->1={d1['rescues_gt25_to_1']}) | D2={d2['delta_mrr25']:+.5f} (gt25->1={d2['rescues_gt25_to_1']})")

print("\n=== 6. CONSENSUS R1 TESTS ===")
for k, v in np_g["consensus_r1_tests"].items():
    dc, d1, d2 = v["DC"]["all"], v["D1"]["all"], v["D2"]["all"]
    dca = v["DC"]["canopus_absent_212"]
    print(f"  {k:38s}: DC={dc['delta_mrr25']:+.5f} (res={dc['rescues_total']}, dmg={dc['rank1_damage']}) | D1={d1['delta_mrr25']:+.5f} (res={d1['rescues_total']}, dmg={d1['rank1_damage']}) | D2={d2['delta_mrr25']:+.5f} (res={d2['rescues_total']}, dmg={d2['rank1_damage']}) | DC_212={dca['delta_mrr25']:+.5f}")

print("\n=== 7. TIMSTOF_HOLDOUT (n=400 Enveda-180) ===")
tt = d["timstoof_holdout"]
tb = tt["baseline_top50_cache"]
print(f"base: n={tb['n']}, MRR@25={tb['MRR@25']:.5f}, R1={tb['Recall@1']:.4f}, R5={tb['Recall@5']:.4f}, R25={tb['Recall@25']:.4f}, cov50={tb['pool_coverage']:.4f}")
print(f"counts: r1={tb['n_r1']}, r2_5={tb['n_r2_5']}, r6_25={tb['n_r6_25']}, gt25(26-50)={tb['n_gt25']}, >50(cache_miss)={tb['n_absent']}")
print(f"mrr_lost: >50={tb['mrr_lost_absent']:.5f}, 26-50={tb['mrr_lost_gt25']:.5f}, r6_25={tb['mrr_lost_r6_25']:.5f}, r2_5={tb['mrr_lost_r2_5']:.5f}")
for k, v in tt["oracles"].items():
    print(f"  oracle {k:28s}: new={v['new_mrr25']:.5f} ({v['delta_mrr25']:+.5f})")
for sk, sv in tt["splits"].items():
    print(f"  split {sk}:", {kk: (vv["n"], round(vv["MRR@25"], 4), round(vv["Recall@1"], 3), round(vv["Recall@25"], 3)) for kk, vv in sv.items()})
for k, v in tt["cached_signals"].items():
    print(f"  cached {k:32s}: delta={v['delta_mrr25']:+.5f} (res={v['rescues_total']}, dmg={v['rank1_damage']})")
