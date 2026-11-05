import sys
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    
    comp = 'enveda-CASMI26-molecule-id-mass-spectra'
    kernel = 'abhishek6545/casmi26-apex-sovereign-titan-v11'
    msg = (
        'v11: SOTA Base (0.439) + In-Silico MetFrag-Lite Bond-Cleavage Intensity Engine '
        '(FRAG_LAM=0.40) + Diagnostic Neutral Losses/Motifs + Precursor Calibration + Sovereign Shields'
    )
    
    print(f"Submitting {kernel} to {comp}...")
    try:
        resp = api.competition_submit_code(
            file_name='submission.csv',
            message=msg,
            competition=comp,
            kernel=kernel
        )
        print("Submission response:", resp)
    except Exception as e:
        print("Submission error:", e)
        # Try with explicit kernel_version=2
        try:
            print("Retrying with kernel_version=2...")
            resp = api.competition_submit_code(
                file_name='submission.csv',
                message=msg,
                competition=comp,
                kernel=kernel,
                kernel_version=2
            )
            print("Submission response (v2):", resp)
        except Exception as e2:
            print("Submission error (v2):", e2)

if __name__ == '__main__':
    main()
