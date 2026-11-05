import json, time, sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(".")

# Load Layer C
layer_c_df = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
print(f"Layer C has {len(layer_c_df)} queries.")

# Let's inspect precursor_mz, n_catalog_candidates, exact_mass
print("Candidate counts summary in Layer C:")
print(layer_c_df["n_catalog_candidates"].describe())
