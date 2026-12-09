from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

datasets = [
    "agentili/casmi26-fr-reranker-blend",
    "ahmedberatozer/casmi26-spectrum-model-long",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "ishankarnick/casmi-scorer-x1full",
    "ishankarnick/casmi26-vt0",
    "ishankarnick/casmi26-vtlp",
    "metric/rdkit-2026-3-3-wheel",
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "sanpier/catalogue-experiment-saner",
    "taeyangg4/casmi26-extlib-gnps-full",
    "taeyangg4/casmi26-fr3to25-clean",
    "takumuhata/casmi26-extlib"
]

print("Checking datasets...")
for d in datasets:
    owner, slug = d.split('/')
    res = api.dataset_list(search=slug)
    found = any(getattr(x, 'ref', '') == d for x in res)
    print(f"{d}: {'EXISTS' if found else 'CHECKING_MORE'}")
