"""Test conditional gating of Fragment Coherence (S_direct < 0.85).
"""
import json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Let's inspect the exact results already saved
with open(ROOT / "artifacts/validation/step_b_fragment_coherence_results.json", "r") as f:
    res = json.load(f)

print("Saved results:")
for k, v in res["metrics"].items():
    print(f"{k:<45} | Layer A: {v['LayerA']:.4f} | Layer B: {v['LayerB']:.4f} | Layer C: {v['LayerC']:.4f} | Hit@1: {v['Hit1']:.4f}")
