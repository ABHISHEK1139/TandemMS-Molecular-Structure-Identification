import os
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
res = api.competition_submit_code(
    file_name='artifacts/kernel_out_v35b/submission.csv',
    competition='enveda-CASMI26-molecule-id-mass-spectra',
    kernel='abhishek6545/casmi26-sota-meta-ranker',
    kernel_version=41,
    message=('V35 parallel coverage channel: curated PubChemLite tail scored as a '
             'SEPARATE FPNet channel and merged at reserved slots [4,8,12,16,20], '
             'gated on library-match confidence <0.9. Unlike V33 (0.254) the base '
             'pool is never renormalized: verified 147/400 molecules byte-identical '
             'and rank-1 unchanged in all 400, changes confined to slots 4-25.'),
)
print('ref:', getattr(res, 'ref', res))