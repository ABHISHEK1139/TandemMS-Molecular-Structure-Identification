"""Inspect degraded queries in Layer B and Layer C between A0 and D0.
"""
import json, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

# Load queries and inspect
with open(ROOT / "artifacts/validation/step_b_fragment_coherence_results.json", "r") as f:
    res = json.load(f)

print("Step B summary:")
print(json.dumps(res["metrics"], indent=2))
