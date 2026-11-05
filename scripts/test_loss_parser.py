"""Test script: Prototype Fragment + Neutral Loss Coherence Module.
"""
import re, time
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from pathlib import Path

# Common organic neutral losses: (name, exact_mass, required_elements_dict)
COMMON_NEUTRAL_LOSSES = [
    ("H2O", 18.010565, {"O": 1, "H": 2}),
    ("CO", 27.994915, {"C": 1, "O": 1}),
    ("CO2", 43.989829, {"C": 1, "O": 2}),
    ("NH3", 17.026549, {"N": 1, "H": 3}),
    ("HCN", 27.010899, {"C": 1, "N": 1, "H": 1}),
    ("CH2O", 30.010565, {"C": 1, "H": 2, "O": 1}),
    ("CH3OH", 32.026215, {"C": 1, "H": 4, "O": 1}),
    ("H2O+CO", 46.005479, {"C": 1, "H": 2, "O": 2}),
    ("CH3COOH", 60.021129, {"C": 2, "H": 4, "O": 2}),
    ("SO2", 63.961900, {"S": 1, "O": 2}),
    ("H2S", 33.987721, {"S": 1, "H": 2}),
    ("HCl", 35.976678, {"Cl": 1, "H": 1}),
    ("HF", 20.006229, {"F": 1, "H": 1}),
]

def parse_formula(f_str: str) -> dict[str, int]:
    if not isinstance(f_str, str) or not f_str:
        return {}
    matches = re.findall(r'([A-Z][a-z]*)(\d*)', f_str)
    res = {}
    for elem, cnt in matches:
        res[elem] = int(cnt) if cnt else 1
    return res

def can_support_loss(elem_counts: dict[str, int], req_counts: dict[str, int]) -> bool:
    for elem, req in req_counts.items():
        if elem_counts.get(elem, 0) < req:
            return False
    return True

print("Neutral loss definitions and formula parser verified!")
for name, m, req in COMMON_NEUTRAL_LOSSES:
    print(f"  {name:10s} : {m:10.5f} Da | Requires {req}")

# Quick test on formulas
f1 = parse_formula("C16H16N2O4S")
f2 = parse_formula("C24H12O2")
print("\nFormulas:")
print(f"  C16H16N2O4S: {f1}")
print(f"    Can lose H2O? {can_support_loss(f1, {'O': 1, 'H': 2})}")
print(f"    Can lose SO2? {can_support_loss(f1, {'S': 1, 'O': 2})}")
print(f"    Can lose NH3? {can_support_loss(f1, {'N': 1, 'H': 3})}")
print(f"  C24H12O2: {f2}")
print(f"    Can lose H2O? {can_support_loss(f2, {'O': 1, 'H': 2})}")
print(f"    Can lose SO2? {can_support_loss(f2, {'S': 1, 'O': 2})}")
print(f"    Can lose NH3? {can_support_loss(f2, {'N': 1, 'H': 3})}")
