import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb', encoding='utf-8'))
full_str = ''.join(nb['cells'][11]['source'])
target = "MODULES['neural_scores.py'] = "
idx = full_str.find(target)
start = idx + len(target)
# find end of string literal
quote = full_str[start]
end = full_str.find(quote + "\n", start + 1)
code = full_str[start+1:end].encode('utf-8').decode('unicode_escape')
print(code)
