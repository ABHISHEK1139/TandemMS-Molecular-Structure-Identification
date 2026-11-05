"""Sweep MS2Deep integration rules from the cached evidence.

Targets the measured structural blind spot: within a retrieved pool, the
same-formula decoys share identical mass/formula features, so the GBDT has no
discriminative signal among them. MS2Deep is the only learned spectrum-to-
spectrum signal available for those candidates.

Reads artifacts/validation/ms2deep_rule_sweep_cache.npz (produced by
scripts/evaluate_conditional_ms2deepscore_all_layers.py) so rules can be
compared in seconds rather than re-running feature extraction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache.npz"
META = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache_meta.json"
OUT = ROOT / "artifacts/validation/ms2deep_rule_sweep_results.json"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def load():
    z = np.load(CACHE)
    meta = json.loads(META.read_text())
    off = z["offsets"]
    n = len(meta)
    queries = []
    for i in range(n):
        a, b = int(off[i]), int(off[i + 1])
        queries.append({
            "direct": z["direct_sim"][a:b],
            "ms2d": z["ms2d_direct_sim"][a:b],
            "analog": z["analog_sim"][a:b],
            "fpnet": z["raw_fpnet"][a:b],
            "frag": z["frag_scores"][a:b],
            "p": z["p_gbdt"][a:b],
            "true_pos": int(z["true_pos"][i]),
            "layer": meta[i]["layer"],
            "cohort": meta[i]["cohort"],
        })
    return queries


def shielded(p, direct, ms2d, hi=0.85, soft=0.70, gate=0.75, hi_bonus=10.0, soft_bonus=1.5):
    sc = p.astype(np.float64).copy()
    if len(sc) == 0:
        return sc
    d_max = float(direct.max())
    top = int(np.argmax(direct))
    if d_max >= hi and float(ms2d[top]) >= gate:
        sc[top] += hi_bonus
    elif d_max >= soft:
        sc[top] += soft_bonus
    return sc


def metrics(queries, layer=None, cohort=None):
    rr, h1 = [], []
    for d in queries:
        if layer and d["layer"] != layer:
            continue
        if cohort and d["cohort"] != cohort:
            continue
        tp = d["true_pos"]
        sc = d["score"]
        if tp < 0:
            rr.append(0.0)
            h1.append(0.0)
        else:
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            h1.append(1.0 if rank == 1 else 0.0)
    return (float(np.mean(rr)) if rr else 0.0), (float(np.mean(h1)) if h1 else 0.0)


def evaluate(queries, builder):
    for d in queries:
        d["score"] = builder(d)
    mA = metrics(queries, layer="Layer A")
    mB = metrics(queries, layer="Layer B")
    mC = metrics(queries, layer="Layer C")
    m1 = metrics(queries, cohort="C1")
    m2 = metrics(queries, cohort="C2")
    m3 = metrics(queries, cohort="C3")
    ma, ha = mA
    return {
        "LayerA": ma, "C1": m1[0], "C2": m2[0], "C3": m3[0],
        "LayerB": mB[0], "LayerC": mC[0], "Hit1": ha,
    }


def main():
    queries = load()
    print(f"Loaded {len(queries)} cached queries.\n")

    results = {}

    def record(name, builder):
        results[name] = evaluate(queries, builder)
        r = results[name]
        print(f"{name:<52} | A {r['LayerA']:.4f} | C1 {r['C1']:.4f} | C2 {r['C2']:.4f} | C3 {r['C3']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}")
        return r

    base = record("BASE V30 (GBDT + calibrated shield)",
                  lambda d: shielded(d["p"], d["direct"], d["ms2d"]))

    print("\n--- continuous MS2Deep term: score + w * max(0, ms2d - t) gated on direct >= g ---")
    best_cont = None
    for g in (0.05, 0.15, 0.30, 0.50):
        for t in (0.40, 0.50, 0.60, 0.70):
            for w in (0.25, 0.5, 1.0, 1.5, 2.0):
                def bld(d, g=g, t=t, w=w):
                    sc = shielded(d["p"], d["direct"], d["ms2d"])
                    return sc + w * np.maximum(0.0, d["ms2d"] - t) * (d["direct"] >= g)
                r = evaluate(queries, bld)
                if best_cont is None or r["LayerA"] > best_cont[1]["LayerA"]:
                    best_cont = (f"w={w} t={t} g={g}", r)
                if r["LayerA"] > base["LayerA"] + 0.002:
                    record(f"CONT g={g} t={t} w={w}", bld)
    print(f"Best continuous: {best_cont[0]} -> LayerA {best_cont[1]['LayerA']:.4f}")

    print("\n--- direct-matched rerank: score + w * ms2d * I(direct >= g) ---")
    best_rr = None
    for g in (0.05, 0.15, 0.30, 0.50):
        for w in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            def bld(d, g=g, w=w):
                sc = shielded(d["p"], d["direct"], d["ms2d"])
                return sc + w * d["ms2d"] * (d["direct"] >= g)
            r = evaluate(queries, bld)
            if best_rr is None or r["LayerA"] > best_rr[1]["LayerA"]:
                best_rr = (f"w={w} g={g}", r)
            if r["LayerA"] > base["LayerA"] + 0.002:
                record(f"RERANK g={g} w={w}", bld)
    print(f"Best rerank: {best_rr[0]} -> LayerA {best_rr[1]['LayerA']:.4f}")

    print("\n--- ranked (tie-break) MS2Deep: score * (1 + w * ms2d) on direct-matched ---")
    for g in (0.05, 0.30):
        for w in (0.25, 0.5, 1.0):
            def bld(d, g=g, w=w):
                sc = shielded(d["p"], d["direct"], d["ms2d"])
                return sc * (1.0 + w * d["ms2d"] * (d["direct"] >= g))
            record(f"MULT g={g} w={w}", bld)

    print("\n--- shield threshold sensitivity on the V30 base ---")
    for hi in (0.80, 0.85, 0.90):
        for gate in (0.65, 0.75, 0.85):
            record(f"SHIELD hi={hi} gate={gate}",
                   lambda d, hi=hi, gate=gate: shielded(d["p"], d["direct"], d["ms2d"], hi=hi, gate=gate))

    print("\n--- add z-scored frag / fpnet residual to V30 base ---")
    for wf in (0.10, 0.25, 0.50):
        record(f"V30 + {wf}*z(frag)",
               lambda d, wf=wf: shielded(d["p"], d["direct"], d["ms2d"]) + wf * _z(d["frag"]))
    for wn in (0.25, 0.50, 1.0):
        record(f"V30 + {wn}*z(fpnet)",
               lambda d, wn=wn: shielded(d["p"], d["direct"], d["ms2d"]) + wn * _z(d["fpnet"]))

    print("\n--- combined: V30 + a*z(fpnet) + w*max(0, ms2d - t)*I(direct >= g) ---")
    best_combo = None
    for a in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        for g in (0.30, 0.50, 0.70):
            for t in (0.45, 0.50, 0.55):
                for w in (0.0, 0.5, 1.0, 1.5):
                    def bld(d, a=a, g=g, t=t, w=w):
                        sc = shielded(d["p"], d["direct"], d["ms2d"])
                        sc = sc + a * _z(d["fpnet"])
                        if w > 0:
                            sc = sc + w * np.maximum(0.0, d["ms2d"] - t) * (d["direct"] >= g)
                        return sc
                    r = evaluate(queries, bld)
                    if best_combo is None or r["LayerA"] > best_combo[1]["LayerA"]:
                        best_combo = (f"a={a} g={g} t={t} w={w}", r)
    print(f"Best combo: {best_combo[0]} -> LayerA {best_combo[1]['LayerA']:.4f} "
          f"B {best_combo[1]['LayerB']:.4f} C {best_combo[1]['LayerC']:.4f} H1 {best_combo[1]['Hit1']:.4f}")
    results["BEST COMBO " + best_combo[0]] = best_combo[1]

    print("\n--- a*z(fpnet) fine sweep on its own ---")
    for a in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        record(f"FPNET a={a}",
               lambda d, a=a: shielded(d["p"], d["direct"], d["ms2d"]) + a * _z(d["fpnet"]))

    ranked = sorted(results.items(), key=lambda kv: -kv[1]["LayerA"])
    print("\n" + "=" * 130)
    print("TOP 12 BY LAYER A (with Layer B/C guardrails)")
    print("-" * 130)
    for name, r in ranked[:12]:
        flag = "" if (r["LayerB"] >= base["LayerB"] - 0.02 and r["LayerC"] >= base["LayerC"] - 0.02) else "  <-- external regression"
        print(f"{name:<52} | A {r['LayerA']:.4f} | B {r['LayerB']:.4f} | C {r['LayerC']:.4f} | H1 {r['Hit1']:.4f}{flag}")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
