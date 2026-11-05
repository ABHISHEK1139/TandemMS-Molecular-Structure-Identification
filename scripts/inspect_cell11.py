import json
import sys
import re

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb', encoding='utf-8'))
full_str = ''.join(nb['cells'][11]['source'])
print('Length of full_str:', len(full_str))

# Find all occurrences of MODULES['...']
matches = re.findall(r"MODULES\['([^']+)'\]", full_str)
print('Found modules:', matches)

# Check other variable assignments
var_matches = re.findall(r"([A-Z0-9_]+)\s*=\s*", full_str)
print('Found uppercase variables:', set(var_matches))
