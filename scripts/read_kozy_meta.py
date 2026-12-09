import json
meta = json.load(open('artifacts/ref_kernels/kozykappa_casmi26-lb-0-505/kernel-metadata.json'))
print(json.dumps(meta, indent=2))
