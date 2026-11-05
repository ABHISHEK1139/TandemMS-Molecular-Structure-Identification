import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open('artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][11]['source'])
idx = src.find("'neural_scores.py':")
start = src.find("'", idx + len("'neural_scores.py':")) + 1
end = src.find("'\n", start)
if end == -1:
    end = src.find("',", start)
code = src[start:end].encode('utf-8').decode('unicode_escape')
print('neural_scores.py length:', len(code))
print(code[:2000])
