import argparse
import datetime
import functools
import json
import os
import subprocess
import sys
import time
import socket
import kaggle

socket.setdefaulttimeout(30)

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
KERNEL_SLUG = 'abhishek6545/casmi26-apex-sota-v54-multi-spectrum-forward'
KERNEL_DIR = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v54_kernel'
BASELINE_LB = 0.477
RANK_10_THRESHOLD = 0.484

MESSAGE = (
    'Apex SOTA v54: 0.477 Base + Depth-3 Bond Cleavage (max_breaks=3, w3=0.30) '
    '+ Multi-Spectrum Collision Forward Verification (10, 20, 40 eV slices, agreement >= 0.75) '
    '+ Conservative Promotion Clamp (margin >= 0.095, oldmargin >= 0.028) '
    '+ Sovereign Match Shield (lib_max >= 0.90) '
    '+ In-Pool InChIKey14 Skeletal Dedup + Calibrated Documentation Prior (w_pop=0.14)'
)

LOG_FILE = 'artifacts/validation/v54_execution.log'


def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    line = f'[{ts}] {msg}'
    print(line)
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except Exception as e:
        print(f"Warning: could not write to log file: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description='Deploy, monitor, and submit CASMI 2026 v54 kernel.')
    parser.add_argument('--no-push', action='store_true', help='Skip pushing kernel if already pushed.')
    parser.add_argument('--force-submit', action='store_true', help='Force a new submission even if existing submission is found.')
    parser.add_argument('--tracked-ref', type=str, default=None, help='Explicitly track a specific submission ref.')
    return parser.parse_args()


def main():
    args = parse_args()
    api = kaggle.KaggleApi()
    api.authenticate()

    log('=' * 80)
    log(f'CASMI 2026: DEPLOY, MONITOR, AND SUBMIT ITERATION V54')
    log(f'Kernel: {KERNEL_SLUG}')
    log(f'Directory: {KERNEL_DIR}')
    log('=' * 80)

    tracked_ref = args.tracked_ref

    if tracked_ref is None:
        # -------------------------------------------------------------------------
        # STAGE 1: Push kernel (with retry loop for GPU session slot)
        # -------------------------------------------------------------------------
        if not args.no_push:
            log('STAGE 1: Pushing kernel to Kaggle via CLI...')
            cmd = [sys.executable, '-m', 'kaggle', 'kernels', 'push', '-p', KERNEL_DIR]
            pushed = False
            for attempt in range(120):  # up to 60 min retry
                try:
                    st = api.kernels_status(KERNEL_SLUG)
                    st_str = str(getattr(st, 'status', ''))
                    if 'RUNNING' in st_str.upper() or 'QUEUED' in st_str.upper():
                        log(f'Kernel {KERNEL_SLUG} is already active: {st_str}')
                        pushed = True
                        break
                except Exception:
                    pass

                log(f'[Push Attempt {attempt:03d}] Executing: {" ".join(cmd)}')
                push_proc = subprocess.run(cmd, capture_output=True, text=True)
                out = ((push_proc.stdout or '') + '\n' + (push_proc.stderr or '')).strip()
                log(f'Push output:\n{out}')

                if 'Kernel push error' not in out and 'Maximum batch GPU session' not in out and push_proc.returncode == 0:
                    log('Stage 1 complete: Kernel pushed successfully to Kaggle GPU!')
                    pushed = True
                    time.sleep(10)
                    break
                elif 'Maximum batch GPU session count' in out:
                    log('GPU limit of 2 reached. Waiting 30s for concurrent GPU job to complete...')
                    time.sleep(30)
                else:
                    log(f'Push attempt encountered issue. Waiting 30s before retry...')
                    time.sleep(30)

            if not pushed:
                log('Stage 1 error: Failed to push kernel within time window.')
                sys.exit(1)
        else:
            log('STAGE 1: Skipped (--no-push passed).')

        # -------------------------------------------------------------------------
        # STAGE 2: Poll kernel execution until COMPLETE
        # -------------------------------------------------------------------------
        log('=' * 80)
        log(f'STAGE 2: Polling kernel execution status for {KERNEL_SLUG} every 30s...')
        log('=' * 80)
        kernel_done = False
        for poll in range(240):  # up to 120 min
            try:
                status_obj = api.kernels_status(KERNEL_SLUG)
                status_str = str(getattr(status_obj, 'status', ''))
                err = getattr(status_obj, 'failureMessage', '') or getattr(status_obj, 'failure_message', '') or ''
                log(f'[Kernel Poll {poll:03d}] Status: {status_str} | Failure: {err}')

                if 'COMPLETE' in status_str.upper():
                    log('\n>>> Kernel execution completed successfully! <<<\n')
                    kernel_done = True
                    break
                elif 'ERROR' in status_str.upper() or 'FAIL' in status_str.upper() or 'CANCEL' in status_str.upper():
                    log(f'\n>>> KERNEL EXECUTION FAILED: {err} <<<\n')
                    sys.exit(1)
            except Exception as exc:
                log(f'[Kernel Poll {poll:03d}] Polling exception: {exc}')

            time.sleep(30)

        if not kernel_done:
            log('Kernel monitoring timed out.')
            sys.exit(1)

        # -------------------------------------------------------------------------
        # STAGE 3: Submit submission.csv to competition
        # -------------------------------------------------------------------------
        log('=' * 80)
        log(f'STAGE 3: Submitting submission.csv to {COMP}...')
        log('=' * 80)

        subs = api.competition_submissions(COMP)

        if not args.force_submit and subs:
            for s in subs:
                if hasattr(s, 'description') and 'Apex SOTA v54' in str(s.description):
                    tracked_ref = str(s.ref)
                    log(f'Found existing v54 submission Ref: {tracked_ref}')
                    break

        if tracked_ref is None or args.force_submit:
            log(f'Submitting version 1 of {KERNEL_SLUG} to competition {COMP}...')
            sub_result = api.competition_submit_code(
                file_name='submission.csv',
                competition=COMP,
                kernel=KERNEL_SLUG,
                kernel_version=1,
                message=MESSAGE
            )
            log(f'Submission dispatched! Result: {sub_result}')
            time.sleep(10)

            # Retrieve newest submission ref
            subs = api.competition_submissions(COMP)
            if subs:
                for s in subs:
                    if hasattr(s, 'description') and 'Apex SOTA v54' in str(s.description):
                        tracked_ref = str(s.ref)
                        break
                if tracked_ref is None:
                    tracked_ref = str(subs[0].ref)
                log(f'Identified submission Ref to monitor: {tracked_ref}')
    else:
        log(f'Skipping Stages 1-3: Using explicitly provided tracked submission Ref: {tracked_ref}')

    # -------------------------------------------------------------------------
    # STAGE 4: Poll competition submissions until COMPLETE and extract score
    # -------------------------------------------------------------------------
    log('=' * 80)
    log(f'STAGE 4: Monitoring submission scoring for Ref: {tracked_ref} every 30s...')
    log('=' * 80)

    final_sub_record = None
    for poll in range(300):  # up to 150 min
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == str(tracked_ref):
                    stat = str(s.status)
                    sc = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    log(f'[Score Poll {poll:03d}] Ref {tracked_ref} -> Status: {stat} | Score: {sc} | Err: {err}')

                    if 'COMPLETE' in stat.upper() or sc != '':
                        final_sub_record = s
                        break
                    elif 'ERROR' in stat.upper():
                        log(f'\n>>> SUBMISSION SCORING ERROR: {err} <<<\n')
                        sys.exit(1)

            if final_sub_record is not None:
                break
        except Exception as exc:
            log(f'[Score Poll {poll:03d}] API check warning: {exc}')

        time.sleep(30)

    if final_sub_record is None:
        log(f'Timed out waiting for scoring on Ref {tracked_ref}')
        sys.exit(1)

    public_score = float(final_sub_record.public_score)
    delta = public_score - BASELINE_LB
    top_10_reached = public_score >= RANK_10_THRESHOLD

    log('\n' + '=' * 80)
    log('FINAL EVALUATED KAGGLE SCORE SUMMARY')
    log('=' * 80)
    log(f'Submission Ref      : {tracked_ref}')
    log(f'Kernel Slug         : {KERNEL_SLUG}')
    log(f'Status              : {final_sub_record.status}')
    log(f'Public Score        : {public_score:.3f}')
    log(f'Baseline LB (v44)   : {BASELINE_LB:.3f}')
    log(f'Delta vs Baseline   : {delta:+.3f}')
    log(f'Rank 10 Threshold   : {RANK_10_THRESHOLD:.3f}')
    log(f'Top 10 Reached?     : {"YES" if top_10_reached else "NO (Further Iteration Required)"}')
    log('=' * 80 + '\n')

    # -------------------------------------------------------------------------
    # STAGE 5: Save execution and score details to artifacts/validation/v54_submission.json
    # -------------------------------------------------------------------------
    log('STAGE 5: Saving validation results to artifacts/validation/v54_submission.json...')
    os.makedirs('artifacts/validation', exist_ok=True)
    out_data = {
        'experiment_id': 'EXP-V54-MULTI-SPECTRUM-COLLISION-FORWARD',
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
        'architecture_components': {
            'foundation': 'Proven 0.477 Base (w_mid=0.75, rescue=0, unaltered mean neural head)',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'multi_spectrum_collision_forward': 'theoretical bond breaks evaluated across 10, 20, 40 eV slices with strict agreement gating >= 0.75',
            'promotion_clamp': 'restored conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection on rank 1',
            'documentation_prior': 'calibrated pubchem patent/pubmed prior w_pop=0.14 across ranks 2-25',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer across ranks 2-25'
        }
    }

    out_path = 'artifacts/validation/v54_submission.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    log(f'Successfully recorded submission outcome to {out_path}')


if __name__ == '__main__':
    main()
