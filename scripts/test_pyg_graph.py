"""Test PyG graph construction and peak tensor conversion for JESTR compatibility.
"""
import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import Chem
from torch_geometric.data import Data, Batch

# Atom feature mapping
ATOM_TYPES = [6, 7, 8, 9, 15, 16, 17, 35, 53] # C, N, O, F, P, S, Cl, Br, I

def smiles_to_graph(smi: str) -> Data:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        # Fallback empty dummy graph
        x = torch.zeros((1, 9), dtype=torch.float32)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        return Data(x=x, edge_index=edge_index)
    
    atom_feats = []
    for atom in m.GetAtoms():
        z = atom.GetAtomicNum()
        deg = atom.GetDegree()
        charge = atom.GetFormalCharge()
        aromatic = 1.0 if atom.GetIsAromatic() else 0.0
        num_h = atom.GetTotalNumHs()
        
        # One-hot-ish atom type
        z_idx = ATOM_TYPES.index(z) if z in ATOM_TYPES else 9
        feat = [
            float(z_idx),
            float(deg),
            float(charge),
            float(aromatic),
            float(num_h),
            float(atom.GetMass()),
            float(atom.GetHybridization()),
            float(atom.IsInRing()),
            1.0
        ]
        atom_feats.append(feat)
    
    x = torch.tensor(atom_feats, dtype=torch.float32)
    
    edges = []
    for bond in m.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append((i, j))
        edges.append((j, i))
    
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        
    return Data(x=x, edge_index=edge_index)

# Test on 3 smiles
smiles_list = [
    "CC(=O)Oc1ccccc1C(=O)O", # Aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", # Caffeine
    "C16H16N2O4S" # Test bad smiles
]

graphs = [smiles_to_graph(s) for s in smiles_list]
batch = Batch.from_data_list(graphs)
print(f"Batch created successfully: {batch.num_graphs} graphs, {batch.x.shape[0]} total atoms, {batch.edge_index.shape[1]} edges!")
print(f"Batch tensor devices: {batch.x.device}")
