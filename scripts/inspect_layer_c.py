import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(".")

# Load Layer C
layer_c_df = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
print(f"Layer C rows: {len(layer_c_df)}")
print(layer_c_df.columns.tolist())
print(layer_c_df[['query_id', 'true_inchikey14', 'observed_precursor_mz', 'observed_adduct']].head())
