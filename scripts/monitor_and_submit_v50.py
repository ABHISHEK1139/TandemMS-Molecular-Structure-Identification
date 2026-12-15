import argparse
import functools
import json
import os
import sys
import time
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
KERNEL_SLUG = 'abhishek6545/casmi26-apex-sota-v50-depth3-unclamped'
KERNEL_DIR = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v50_kernel'
BASELINE_LB = 0.477
RANK_10_THRESHOLD = 0.484

MESSAGE = (
    'Apex SOTA v50: 0.477 Base + Depth-3 Bond Cleavage (max_breaks=3, w3=0.30) '
    '+ Unclamped Physical Promotion (margin >= 0.060) + Sovereign Match Shield (lib_max >= 0.90)'
)


def parse_args():
    parser = argparse.ArgumentParser(description='Monitor and submit CASMI 2026 v50 kernel.')
    parser.add_argument('--push', action='store_true', help='Push kaggle_v50_kernel before monitoring.')
    parser.add_argument('--force-submit', action='store_true', help='Force a new submission even if existing submission is found.')
    parser.add_argument('--tracked-ref', type=str, default=None, help='Explicitly track a specific submission ref.')
    return parser.parse_args()


def main():
    args = parse_args()
    api = kaggle.KaggleApi()
    api.authenticate()

    print('=' * 80)
    print(f'CASMI 2026: MONITORING AND SUBMITTING {KERNEL_SLUG}')
    print('=' * 80)

    # Step 1: Optional Push
    if args.push:
        print(f'Pushing kernel from {KERNEL_DIR} to Kaggle...')
        push_res = api.kernels_push(KERNEL_DIR)
        print(f'Kernel push response: {push_res}')
        time.sleep(10)

    # Step 2: Monitor kernel execution until COMPLETE
    print(f'Checking kernel status for {KERNEL_SLUG}...')
    kernel_done = False
    for poll in range(180):  # up to 90 min
        try:
            status_obj = api.kernels_status(KERNEL_SLUG)
            status_str = str(getattr(status_obj, 'status', ''))
            err = getattr(status_obj, 'failureMessage', '') or getattr(status_obj, 'failure_message', '') or ''
            print(f'[Kernel Poll {poll:03d}] Status: {status_str} | Failure: {err}')

            if 'COMPLETE' in status_str.upper():
                print('\n>>> Kernel commit completed successfully! <<<\n')
                kernel_done = True
                break
            elif 'ERROR' in status_str.upper() or 'FAIL' in status_str.upper():
                print(f'\n>>> KERNEL EXECUTION FAILED: {err} <<<\n')
                sys.exit(1)
        except Exception as exc:
            print(f'[Kernel Poll {poll:03d}] Polling exception: {exc}')

        time.sleep(30)

    if not kernel_done:
        print('Kernel monitoring timed out.')
        sys.exit(1)

    # Step 3: Check existing submissions or submit
    tracked_ref = args.tracked_ref
    subs = api.competition_submissions(COMP)

    if not args.force_submit and tracked_ref is None and subs:
        # Check if an existing submission matches v50 kernel or Ref 57808551
        for s in subs:
            if str(s.ref) == '57808551' or (hasattr(s, 'description') and 'Apex SOTA v50' in str(s.description)):
                tracked_ref = str(s.ref)
                print(f'Found existing v50 submission Ref: {tracked_ref}')
                break

    if tracked_ref is None or args.force_submit:
        print(f'Submitting version 1 of {KERNEL_SLUG} to competition {COMP}...')
        sub_result = api.competition_submit_code(
            file_name='submission.csv',
            competition=COMP,
            kernel=KERNEL_SLUG,
            kernel_version=1,
            message=MESSAGE
        )
        print(f'Submission dispatched! Result: {sub_result}')
        time.sleep(10)
        # Fetch latest submission ref
        subs = api.competition_submissions(COMP)
        if subs:
            tracked_ref = str(subs[0].ref)
            print(f'Identified newly submitted Ref: {tracked_ref}')

    # Step 4: Monitor submission scoring until COMPLETE
    print('=' * 80)
    print(f'MONITORING SUBMISSION SCORING FOR REF: {tracked_ref}')
    print('=' * 80)

    final_sub_record = None
    for poll in range(250):  # up to 125 min
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == str(tracked_ref):
                    stat = str(s.status)
                    sc = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    print(f'[Score Poll {poll:03d}] Ref {tracked_ref} -> Status: {stat} | Score: {sc} | Err: {err}')

                    if 'COMPLETE' in stat.upper() or sc != '':
                        final_sub_record = s
                        break
                    elif 'ERROR' in stat.upper():
                        print(f'\n>>> SUBMISSION SCORING ERROR: {err} <<<\n')
                        sys.exit(1)

            if final_sub_record is not None:
                break
        except Exception as exc:
            print(f'[Score Poll {poll:03d}] API check warning: {exc}')

        time.sleep(30)

    if final_sub_record is None:
        print(f'Timed out waiting for scoring on Ref {tracked_ref}')
        sys.exit(1)

    public_score = float(final_sub_record.public_score)
    delta = public_score - BASELINE_LB
    top_10_reached = public_score >= RANK_10_THRESHOLD

    print('\n' + '=' * 80)
    print('FINAL EVALUATED KAGGLE SCORE SUMMARY')
    print('=' * 80)
    print(f'Submission Ref      : {tracked_ref}')
    print(f'Kernel Slug         : {KERNEL_SLUG}')
    print(f'Status              : {final_sub_record.status}')
    print(f'Public Score        : {public_score:.3f}')
    print(f'Baseline LB (v44)   : {BASELINE_LB:.3f}')
    print(f'Delta vs Baseline   : {delta:+.3f}')
    print(f'Rank 10 Threshold   : {RANK_10_THRESHOLD:.3f}')
    print(f'Top 10 Reached?     : {"YES" if top_10_reached else "NO (R4 Iteration Required)"}')
    print('=' * 80 + '\n')

    # Step 5: Save complete submission json
    os.makedirs('artifacts/validation', exist_ok=True)
    out_data = {
        'experiment_id': 'EXP-V50-DEPTH3-UNCLAMPED',
        'kernel': KERNEL_SLUG,
        'kernel_version': 1,
        'submission_ref': tracked_ref,
        'submitted_at_utc': str(final_sub_record.date),
        'message': MESSAGE,
        'status': str(final_sub_record.status),
        'public_score': public_score,
        'baseline_lb': BASELINE_LB,
        'delta_vs_baseline': delta,
        'rank_10_threshold': RANK_10_THRESHOLD,
        'top_10_reached': top_10_reached,
        'root_cause_analysis': (
            'v50 loosened the physical promotion threshold from margin >= 0.095 '
            'and oldmargin >= 0.028 down to margin >= 0.060 without oldmargin check. '
            'While depth-3 bond cleavage (max_breaks=3, w3=0.30) provides genuine physical '
            'discrimination, lowering the margin clamp to 0.060 caused excessive promotions '
            'of borderline isomer candidates over neural/mass-spec rank-1 predictions, '
            'costing -0.004 on the hidden test set (0.473 vs 0.477 baseline).'
        ),
        'next_iteration_candidates': [
            'v51 Candidate A: Re-clamp physical promotion threshold to conservative margin >= 0.095 (or 0.100) while keeping depth-3 bond cleavage intact (as in v49 which preserved 0.477).',
            'v52 Candidate B: Calibrated Multi-Collision Energy Fusion with tightened energy-specific weights (tested in v48 at 0.476).',
            'v53 Candidate C: Sovereign Match Shield expansion to high-confidence analog thresholds + depth-3 fragment filtering.'
        ]
    }

    out_path = 'artifacts/validation/v50_submission.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    print(f'Successfully recorded submission outcome to {out_path}')


if __name__ == '__main__':
    main()
