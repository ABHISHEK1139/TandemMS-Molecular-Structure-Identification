"""Prototype: Fragment and Neutral Loss Coherence.

Tests whether computing explicit neutral loss matching and functional group coherence
resolves Isobaric Formula Ambiguities (Category 5) and Isomer Direct Collisions (Category 2).
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from pathlib import Path

ROOT = Path(".")

# Common neutral loss masses
COMMON_LOSSES = {
    "H2O": 18.010565,
    "CO": 27.994915,
    "CO2": 43.989829,
    "NH3": 17.026549,
    "HCN": 27.010899,
    "CH3OH": 32.026215,
    "C2H4": 28.031300,
    "CH3COOH": 60.021129,
}

df_diag = pd.read_parquet("artifacts/validation/diagnostics_198_unresolved_errors.parquet")

# Inspect Category 5 (Isobaric Formula Ambiguity, N=25)
cat5 = df_diag[df_diag["category"] == "Category 5: Isobaric Formula Ambiguity"]
print(f"Loaded {len(cat5)} Category 5 queries.")

print("\nSample Category 5 Comparisons:")
for idx, row in cat5.head(5).iterrows():
    print(f"Query {row['query_id']} [{row['cohort']}]:")
    print(f"  True:   {row['ik']} (m0={row['m0']:.3f}) | SMILES: {row['true_smiles'][:60]}")
    print(f"  Decoy:  {row['top1_ik']} | SMILES: {str(row['top1_smiles'])[:60]}")
    print(f"  Delta FPNet: {row['delta_fpnet']:+.3f} | Delta MetFrag: {row['delta_frag']:+.3f}")
    
    m_true = Chem.MolFromSmiles(row['true_smiles'])
    m_decoy = Chem.MolFromSmiles(str(row['top1_smiles']))
    if m_true and m_decoy:
        f_true = rdMolDescriptors.CalcMolFormula(m_true)
        f_decoy = rdMolDescriptors.CalcMolFormula(m_decoy)
        print(f"  Formulas: True={f_true} vs Decoy={f_decoy}")
    print()
