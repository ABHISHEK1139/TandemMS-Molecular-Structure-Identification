import sys
import os
sys.path.append('vendor/DreaMS')

import numpy as np
from dreams.api import dreams_embeddings

# create a dummy mgf file
mgf_content = """BEGIN IONS
PEPMASS=150.0
CHARGE=1+
100.0 500
110.0 600
END IONS
"""
with open("test.mgf", "w") as f:
    f.write(mgf_content)

print("Running dreams_embeddings...")
try:
    preds = dreams_embeddings('test.mgf', store_embs=False)
    print("Predictions shape:", preds.shape)
except Exception as e:
    import traceback
    traceback.print_exc()
