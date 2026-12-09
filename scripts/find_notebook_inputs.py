import json
import re

def find_inputs(nb_path):
    print(f"\n=== Scanning inputs in {nb_path} ===")
    nb = json.load(open(nb_path, encoding='utf-8'))
    inputs = set()
    globs = set()
    kaggle_refs = set()
    for i, c in enumerate(nb['cells']):
        src = "".join(c.get('source', []))
        for m in re.findall(r"(/kaggle/input/[a-zA-Z0-9_\-\./*]+)", src):
            inputs.add(m)
        for g in re.findall(r"glob\([^)]+\)", src):
            globs.add(g[:80])
        for k in re.findall(r"([a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+)", src):
            if any(term in k for term in ['casmi', 'extlib', 'model', 'dataset', 'scorer', 'fingerprint', 'wheel']):
                kaggle_refs.add(k)
                
    print("Direct /kaggle/input paths:")
    for inp in sorted(inputs):
        print("  ", inp)
    print("Glob expressions:")
    for g in sorted(globs):
        print("  ", g)
    print("Kaggle dataset/kernel references:")
    for kr in sorted(kaggle_refs):
        print("  ", kr)

if __name__ == '__main__':
    find_inputs('artifacts/ref_kernels/kozykappa_casmi26-lb-0-505/casmi26-lb-0-505.ipynb')
    find_inputs('artifacts/ref_kernels/ishankarnick_casmi26-lb-0-509-47-7m-virtual-natural-products/casmi26-lb-0-509-47-7m-virtual-natural-products.ipynb')
