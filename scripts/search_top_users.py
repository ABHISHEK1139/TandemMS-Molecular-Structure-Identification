import sys
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

users = ['linshokaku', 'w1326627677', 'marvintmb', 'suzukaze', 'oliness', 'stevelee2531', 
         'isabe11am00re', 'dunyuanzha', 'xsmaxpc', 'wklyb1', 'amitrajan012', 'shutatakano',
         'faaizhussain', 'musaturfarazi', 'maekeso', 'howardleetw', 'devgautam007', 'nsugan',
         'mrooto', 'uki706', 'ispromashka', 'victorriposati']

print(f"Scanning {len(users)} top competitors for public assets...")
for u in users:
    try:
        nbs = api.kernels_list(user=u)
        casmi_nbs = [nb for nb in nbs if any(k in nb.ref.lower() for k in ['casmi', 'spectra', 'peak', 'enveda', 'molecule', '0.'])]
        if casmi_nbs:
            print(f"\n[User: {u}]")
            for nb in casmi_nbs:
                print(f"  Kernel: {nb.ref:<45} | {nb.title}")
    except Exception:
        pass

    try:
        ds = api.dataset_list(user=u)
        casmi_ds = [d for d in ds if any(k in d.ref.lower() for k in ['casmi', 'spectra', 'peak', 'enveda', 'molecule', 'model', 'prior', 'weights'])]
        if casmi_ds:
            print(f"\n[User Datasets: {u}]")
            for d in casmi_ds:
                print(f"  Dataset: {d.ref:<45} | {d.title}")
    except Exception:
        pass
print("\nScan complete.")
