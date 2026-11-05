import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
from casmi import frag

smiles_list = [
    "CC(=O)NC1(c2nc(C)no2)CCN(c2ccnc3ccncc23)C1",
    "CC1=CC(=O)c2c(O)c(O)ccc2C1=O",
    "COc1cc(O)c2c(c1)oc(-c1cc(O)c(O)c(OC)c1)c(O)c2=O",
    "CC(C)=CCC/C(C)=C/CO",
    "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O"
]

print("Benchmarking max_depth=1 vs max_depth=2 on sample molecules...")
for smi in smiles_list:
    t0 = time.time()
    f1 = frag.fragments_for_smiles(smi, max_depth=1)
    t1 = time.time()
    f2 = frag.fragments_for_smiles(smi, max_depth=2)
    t2 = time.time()
    print(f"SMILES: {smi[:30]}...")
    print(f"  depth=1: {len(f1)} frags ({1000*(t1-t0):.2f} ms)")
    print(f"  depth=2: {len(f2)} frags ({1000*(t2-t1):.2f} ms)")
