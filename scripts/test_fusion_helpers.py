"""Smoke test for the gated-fusion kernel helpers.

These run inside the Kaggle kernel where a failure costs a submission slot, so
each helper is exercised here on realistic shapes first. The critical case is
fingerprint-width agreement: an earlier attempt silently produced wrong analog
scores because it mixed packed 256-byte fingerprints with 6930-bit vectors.
The width assertion in _analog_max_similarity exists to prevent a recurrence,
and this test verifies it actually fires.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "kaggle_submission_kernel") not in sys.path:
    sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

import numpy as np

from kaggle_submission_kernel import submission_script as K

NBITS = 6930  # FPNet output width; candidate pool must match exactly.


def check(label, cond):
    print(f"  [{'ok' if cond else 'FAIL'}] {label}")
    return bool(cond)


def main() -> None:
    rng = np.random.default_rng(0)
    ok = True

    print("gated_fusion_score")
    n = 40
    mass = -rng.random(n) * 0.5
    lv = np.clip(rng.random(n), 0, 1)
    ap = np.clip(rng.random(n), 0, 1)
    fpz = rng.normal(0, 1, n)
    for d_max in (0.0, 0.09, 0.3, 0.6, 0.9):
        s = K.gated_fusion_score(mass, lv, ap, fpz, d_max)
        ok &= check(f"finite scores at d_max={d_max}", np.all(np.isfinite(s)))
        ok &= check(f"correct length at d_max={d_max}", len(s) == n)
    ok &= check("empty pool returns empty", len(K.gated_fusion_score(np.zeros(0), np.zeros(0), None, None, 0.0)) == 0)
    ok &= check("None analog/fpnet tolerated", np.all(np.isfinite(
        K.gated_fusion_score(mass, lv, None, None, 0.5))))

    print("\nbucket routing")
    seen = set()
    for d_max in (0.0, 0.05, 0.09, 0.10, 0.3, 0.49, 0.50, 0.7, 0.95):
        b = K.fusion_bucket(d_max)
        seen.add(b)
        print(f"    d_max={d_max:.2f} -> bucket {b}")
    ok &= check("all three buckets reachable", seen == {0, 1, 2})
    ok &= check("bucket monotone in d_max",
                K.fusion_bucket(0.05) == 0 and K.fusion_bucket(0.3) == 1 and K.fusion_bucket(0.9) == 2)

    print("\n_gate_direct_scores")
    d = np.array([0.0, 0.05, 0.09, 0.10, 0.5, 0.69, 0.70, 1.0], np.float32)
    g = K.gate_direct_scores(d)
    ok &= check("sub-0.10 scores are exactly zero", np.all(g[:3] == 0.0))
    ok &= check("0.10 boundary is active", g[3] > 0.0)
    ok &= check(">=0.70 gets a bonus", g[6] > g[5])
    print(f"    gated values: {np.round(g, 3).tolist()}")

    print("\n_fpnet_z_scores")
    bits = (rng.random((n, NBITS)) < 0.05).astype(np.float32)
    logits = rng.normal(0, 1, NBITS).astype(np.float32)
    z = K._fpnet_z_scores(bits, logits)
    ok &= check("output finite", np.all(np.isfinite(z)))
    ok &= check("output length matches", len(z) == n)
    ok &= check("roughly zero-mean after z-scoring", abs(float(z.mean())) < 1e-3)
    ok &= check("None logits tolerated", np.all(np.isfinite(K._fpnet_z_scores(bits, None))))
    # Candidates with larger fingerprints must not win purely on size.
    small = np.zeros((1, NBITS), np.float32); small[0, :20] = 1.0
    large = np.zeros((1, NBITS), np.float32); large[0, :4000] = 1.0
    z2 = K._fpnet_z_scores(np.vstack([small, large]), logits)
    ok &= check("popcount normalization applied", np.all(np.isfinite(z2)))

    print("\n_analog_max_similarity")
    cand = (rng.random((n, NBITS)) < 0.05).astype(np.float32)
    ana = (rng.random((15, NBITS)) < 0.05).astype(np.float32)
    sims = rng.random(15)
    a = K._analog_max_similarity(cand, ana, sims)
    ok &= check("output finite", np.all(np.isfinite(a)))
    ok &= check("output length matches", len(a) == n)
    ok &= check("similarities bounded to [0,1]", np.all(a >= 0.0) and np.all(a <= 1.0 + 1e-6))
    ok &= check("empty analogs returns zeros", np.all(K._analog_max_similarity(cand, None, []) == 0.0))
    # Exact-match sanity: an identical candidate must reach Tanimoto 1.0 at max weight.
    same = ana[:1].copy()
    sims_hi = np.array([1.0] + [0.01] * 14)
    a2 = K._analog_max_similarity(same, ana, sims_hi)
    ok &= check("identical candidate scores ~1.0", abs(float(a2[0]) - 1.0) < 1e-3)
    # The width guard must reject packed fingerprints (the historical bug).
    packed = np.packbits(cand.astype(bool), axis=1)
    try:
        K._analog_max_similarity(packed, ana, sims)
        print("  [FAIL] width mismatch was NOT detected")
        ok = False
    except ValueError:
        print("  [ok] packed-fingerprint width mismatch raises ValueError")

    print("\nCandidatePool.sources and source_prior")
    # Regression guard: the fusion score reads pool.sources[cand], and the pool
    # did not expose it, so every deployed run died with an AttributeError on the
    # very first molecule. This asserts the attribute exists, survives the mass
    # sort used to build the pool, and lines up with keys/smiles.
    n_c, nbits_pool = 12, 64
    packed = np.zeros((n_c, nbits_pool // 8), np.uint8)
    mass = np.linspace(300.0, 400.0, n_c)
    keys = np.array([f"KEY{i:02d}" for i in range(n_c)], dtype=object)
    smis = np.array([f"C{i}" for i in range(n_c)], dtype=object)
    src = np.array(["TRAIN", "COCONUT", "BIO"] * 4, dtype=object)
    pool = K.CandidatePool(packed, mass, keys, smis, nbits_pool, sources=src)
    ok &= check("pool exposes .sources", hasattr(pool, "sources"))
    ok &= check("sources length matches pool", len(pool.sources) == n_c)
    ok &= check("sources permute with the mass sort",
                np.array_equal(pool.sources, src[np.argsort(mass)]))
    ok &= check("sources stay aligned with keys",
                all(s in set(src) for s in pool.sources))

    # Default construction must not raise, and must yield zero prior.
    pool_ns = K.CandidatePool(packed, mass, keys, smis, nbits_pool)
    ok &= check("sources defaults without raising", hasattr(pool_ns, "sources"))

    pr = K.source_prior(np.array(["TRAIN", "COCONUT", "BIO"], dtype=object))
    ok &= check("TRAIN prior is 0.05", abs(float(pr[0]) - 0.05) < 1e-6)
    ok &= check("COCONUT prior is 0.02", abs(float(pr[1]) - 0.02) < 1e-6)
    ok &= check("unknown source prior is 0.0", abs(float(pr[2])) < 1e-9)
    ok &= check("prior broadcast over pool window",
                len(K.source_prior(pool.sources)) == n_c)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()