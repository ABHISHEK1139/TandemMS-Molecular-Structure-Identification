import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

src = "".join(nb["cells"][6]["source"])
print(f"Cell 6 total length: {len(src)}")

# Let's see how ENG_FILES is populated
import ast

old_snippet = '\\n    p, s = analog_search(I["all"], Q, target)\\n    ana = top_analogs(p, s)'
print("Match in src:", old_snippet in src)
