"""Enumerate molecular formulae from a neutral mass, CHNOPS + halogens.

The competition test file carries no molecular_formula, but MIST conditions on it.
Any kernel integration therefore has to infer the formula, and the honest question
is how much that inference costs relative to the oracle formula used in the
validation runs.

Enumeration is brute force with chemical-plausibility pruning (RDBE, H/C, N/C,
O/C, P, S caps). Formulae are returned sorted by absolute mass error.

Usage:
    python scripts/formula_enumerate.py report  [COHORT]   # recovery rate vs truth
    python scripts/formula_enumerate.py rewrite [COHORT]   # write labels with inferred formula
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "temp_probe" / "mist"
PROTON = 1.007276

MASS = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322,
    "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473,
}
ORDER = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]
VALENCE = {"C": 4, "H": 1, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1}


def rdbe(counts: dict) -> float:
    """Ring + double bond equivalents; -0.5 is the half-integer floor for radicals."""
    c = counts.get("C", 0)
    h = counts.get("H", 0)
    n = counts.get("N", 0)
    x = counts.get("F", 0) + counts.get("Cl", 0) + counts.get("Br", 0) + counts.get("I", 0)
    return c - (h + x) / 2.0 + n / 2.0 + 1.0


def enumerate_formulae(mass: float, ppm: float = 5.0, max_results: int = 50):
    """Return [(formula, err_ppm)] sorted by |err|, chemically pruned."""
    tol = mass * ppm / 1e6
    out = []

    # Element upper bounds scale with mass; these caps cover natural products.
    max_c = int(mass / 12.0) + 1
    for c in range(max_c + 1):
        m_c = c * MASS["C"]
        if m_c > mass + tol:
            break
        for n in range(0, min(7, int((mass - m_c) / MASS["N"]) + 1) + 1):
            m_cn = m_c + n * MASS["N"]
            if m_cn > mass + tol:
                break
            for o in range(0, min(12, int((mass - m_cn) / MASS["O"]) + 1) + 1):
                m_cno = m_cn + o * MASS["O"]
                if m_cno > mass + tol:
                    break
                for p in range(0, 4):
                    m_cnop = m_cno + p * MASS["P"]
                    if m_cnop > mass + tol:
                        break
                    for s in range(0, 4):
                        m_cnops = m_cnop + s * MASS["S"]
                        if m_cnops > mass + tol:
                            break
                        for f in range(0, 6):
                            m_f = m_cnops + f * MASS["F"]
                            if m_f > mass + tol:
                                break
                            for cl in range(0, 5):
                                m_cl = m_f + cl * MASS["Cl"]
                                if m_cl > mass + tol:
                                    break
                                for br in range(0, 4):
                                    m_br = m_cl + br * MASS["Br"]
                                    if m_br > mass + tol:
                                        break
                                    for i in range(0, 3):
                                        m_tot = m_br + i * MASS["I"]
                                        if m_tot > mass + tol:
                                            break
                                        rem = mass - m_tot
                                        h = int(round(rem / MASS["H"]))
                                        if h < 0:
                                            continue
                                        err = abs(m_tot + h * MASS["H"] - mass)
                                        if err > tol:
                                            continue
                                        counts = {"C": c, "H": h, "N": n, "O": o,
                                                  "P": p, "S": s, "F": f, "Cl": cl,
                                                  "Br": br, "I": i}
                                        if c == 0:
                                            continue
                                        # plausibility
                                        if h == 0 or h / c > 3.5 or h / c < 0.2:
                                            continue
                                        if n / c > 1.5 or o / c > 1.5:
                                            continue
                                        if rdbe(counts) < -0.5 or rdbe(counts) > 40:
                                            continue
                                        # senior rule: sum of valences even
                                        tot_val = sum(VALENCE[e] * v for e, v in counts.items())
                                        if tot_val % 2 != 0:
                                            continue
                                        out.append((fmt(counts), (m_tot + h * MASS["H"] - mass) / mass * 1e6))

    out.sort(key=lambda x: abs(x[1]))
    return out[:max_results]


def fmt(counts: dict) -> str:
    s = ""
    for e in ORDER:
        v = counts.get(e, 0)
        if v:
            s += e if v == 1 else f"{e}{v}"
    return s


def parse_formula(f: str) -> dict:
    import re
    d = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el:
            d[el] = int(num) if num else 1
    return d


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "report"
    cohort = sys.argv[2] if len(sys.argv) > 2 else "weak"
    cdir = MIST / cohort

    labels = pd.read_csv(cdir / f"{cohort}_labels.tsv", sep="\t").astype(str)
    truth = pd.read_csv(cdir / f"{cohort}_truth.tsv", sep="\t").astype(str)
    tf = dict(truth[["spec", "molecular_formula"]].values)

    rows = []
    for r in labels.itertuples(index=False):
        neutral = float(r.parentmass) - PROTON
        cands = enumerate_formulae(neutral, ppm=5.0, max_results=50)
        names = [c[0] for c in cands]
        true_f = tf.get(r.spec, "")
        rows.append(dict(
            spec=r.spec, true=true_f, n_cands=len(names),
            recovered=int(true_f in names),
            rank=(names.index(true_f) + 1) if true_f in names else -1,
            top1=names[0] if names else "",
            top1_is_true=int(bool(names) and names[0] == true_f),
        ))

    df = pd.DataFrame(rows)
    print(f"queries: {len(df)}")
    print(f"formula recovered in top-50 : {df.recovered.mean():.4f}")
    print(f"formula is the closest-mass  : {df.top1_is_true.mean():.4f}")
    print(f"median candidate formulae    : {df.n_cands.median():.0f}")
    r = df.loc[df.recovered == 1, "rank"]
    if len(r):
        print(f"truth-formula rank: median {r.median():.0f}, "
              f"<=1 {np.mean(r <= 1):.3f}, <=3 {np.mean(r <= 3):.3f}, <=5 {np.mean(r <= 5):.3f}")

    out = cdir / f"formula_recovery_{cohort}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}")

    if mode == "rewrite":
        chosen = dict(zip(df.spec, df.top1))
        outl = labels.copy()
        outl["formula"] = outl.spec.map(chosen)
        p = cdir / f"{cohort}_labels_inferred.tsv"
        outl.to_csv(p, sep="\t", index=False)
        print(f"wrote {p} (formula replaced by closest-mass candidate)")


if __name__ == "__main__":
    main()
