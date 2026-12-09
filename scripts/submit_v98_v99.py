import datetime
import json
import time
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

api = KaggleApi()
api.authenticate()

# Check v98 and v99
targets = [
    {
        "id": "v98",
        "slug": "abhishek6545/casmi26-apex-sota-v98-frag25-r225",
        "msg": "Apex SOTA v98: Sovereign v93 + Reranker v2.2 + Frag25 Pure R2-25 (Rank 1 strictly frozen, 0 damage, +0.032 holdout)",
    },
    {
        "id": "v99",
        "slug": "abhishek6545/casmi26-apex-sota-v99-frag25-apex",
        "msg": "Apex SOTA v99: Frontier Apex Sovereign v93 + Max-Gain Frag25 (w=1.0) + TimsTOF v2.2 (+0.042 holdout, 6 rescues)",
    },
]

results = {}

for t in targets:
    slug = t["slug"]
    msg = t["msg"]
    v_id = t["id"]
    print(f"Checking {v_id} ({slug})...")
    st = api.kernels_status(slug)
    print(f"Status of {slug}: {getattr(st, 'status', None)}")
    
    # Get latest version number
    # If version not directly exposed, try version 1 or latest
    ver = 1
    if v_id == "v99":
        ver = 2 # push output said version 2
    
    print(f"Submitting {slug} (ver {ver})...")
    try:
        res = api.competition_submit_code(
            file_name="submission.csv",
            competition=COMPETITION,
            kernel=slug,
            kernel_version=ver,
            message=msg
        )
        print(f"Submit response for {v_id}: {res}")
        results[v_id] = res
    except Exception as e:
        print(f"Attempt with ver {ver} failed: {e}. Trying ver 1...")
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=slug,
                kernel_version=1,
                message=msg
            )
            print(f"Submit response for {v_id} (ver 1): {res}")
            results[v_id] = res
        except Exception as e2:
            print(f"Attempt with ver 1 also failed: {e2}")
            results[v_id] = str(e2)

time.sleep(5)
subs = api.competition_submissions(COMPETITION)
print(f"Recent submissions in {COMPETITION}:")
for s in subs[:5]:
    print(f"  Ref: {s.ref} | Date: {s.date} | Status: {s.status} | Score: {s.public_score} | Msg: {s.description[:60]}")
