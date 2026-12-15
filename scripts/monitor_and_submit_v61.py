import argparse
import datetime
import functools
import json
import os
import subprocess
import sys
import time
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
KERNEL_SLUG = 'abhishek6545/casmi26-apex-sota-v61-calibrated-continuous-fusion'
KERNEL_DIR = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v61_kernel'
BASELINE_LB = 0.478
RANK_10_THRESHOLD = 0.486

MESSAGE = (
    'Apex SOTA v61: Restored 0.478 v55 Base (CUSTOM w_mid=0.75, Depth-3 Clamp, Sovereign Shield lib_max>=0.90, '
    'w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02) + Calibrated Continuous Multi-Engine RRF '
    '(Engine 2 Analog w_e2=0.10) + Query-Normalized Neural Score Modulation (w_nz=0.02) + In-Pool Dedup on (CUSTOM, V2)'
)

LOG_FILE = 'artifacts/validation/v61_execution.log'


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
    parser = argparse.ArgumentParser(description='Deploy, monitor, and submit CASMI 2026 v61 kernel.')
    parser.add_argument('--no-push', action='store_true', help='Skip pushing kernel if already pushed.')
    parser.add_argument('--force-submit', action='store_true', help='Force a new submission even if existing submission is found.')
    parser.add_argument('--tracked-ref', type=str, default=None, help='Explicitly track a specific submission ref.')
    parser.add_argument('--kernel-version', type=int, default=1, help='Specific kernel version to submit (default: 1).')
    return parser.parse_args()


def main():
    args = parse_args()
    api = kaggle.KaggleApi()
    api.authenticate()

    log('=' * 80)
    log(f'CASMI 2026: DEPLOY, MONITOR, AND SUBMIT ITERATION V61')
    log(f'Kernel: {KERNEL_SLUG}')
    log(f'Directory: {KERNEL_DIR}')
    log('=' * 80)

    # -------------------------------------------------------------------------
    # STAGE 1: Push kernel (with retry for GPU slot availability)
    # -------------------------------------------------------------------------
    if not args.no_push:
        log('STAGE 1: Pushing kernel to Kaggle via CLI (retrying until GPU slot is available)...')
        cmd = [sys.executable, '-m', 'kaggle', 'kernels', 'push', '-p', KERNEL_DIR]
        pushed = False
        for attempt in range(180):  # up to 90 min waiting for GPU slot
            push_proc = subprocess.run(cmd, capture_output=True, text=True)
            out_str = (push_proc.stdout + '\n' + push_proc.stderr).strip()
            log(f'[Push Attempt {attempt:03d}] {out_str}')
            if 'successfully' in out_str.lower() or 'your kernel version has been created' in out_str.lower():
                log('Stage 1 complete: Kernel pushed successfully.')
                pushed = True
                break
            elif 'maximum batch gpu session count' in out_str.lower():
                log('GPU slots currently full (2/2 running). Waiting 30s for next available slot...')
                time.sleep(30)
            else:
                log(f'Push response: {out_str}. Retrying in 20s...')
                time.sleep(20)

        if not pushed:
            log('Timed out waiting for an available GPU slot to push kernel.')
            sys.exit(1)
        time.sleep(10)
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
    # STAGE 3: Submit code to competition
    # -------------------------------------------------------------------------
    log('=' * 80)
    log('STAGE 3: Submitting code output to competition...')
    log('=' * 80)
    tracked_ref = args.tracked_ref

    if tracked_ref is None or args.force_submit:
        log(f'Dispatching submission with message: {MESSAGE}...')
        sub_kwargs = {
            'file_name': 'submission.csv',
            'competition': COMP,
            'kernel': KERNEL_SLUG,
            'message': MESSAGE
        }
        if args.kernel_version is not None:
            sub_kwargs['kernel_version'] = args.kernel_version
            
        sub_result = None
        while sub_result is None:
            try:
                sub_result = api.competition_submit_code(**sub_kwargs)
                log(f'Submission dispatched! Result: {sub_result}')
            except Exception as e:
                err_msg = str(e).lower()
                if 'limit reached' in err_msg or 'quota' in err_msg or 'too many' in err_msg or '400' in err_msg:
                    log(f'Submission blocked by daily quota: {e}. Sleeping 10 minutes before retrying at UTC reset...')
                    time.sleep(600)
                else:
                    log(f'Submission exception: {e}. Retrying in 60s...')
                    time.sleep(60)
        time.sleep(10)

        subs = api.competition_submissions(COMP)
        if subs:
            for s in subs:
                if hasattr(s, 'description') and 'Apex SOTA v61' in str(s.description):
                    tracked_ref = str(s.ref)
                    break
            if tracked_ref is None:
                tracked_ref = str(subs[0].ref)
            log(f'Identified submission Ref to monitor: {tracked_ref}')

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
    log(f'Baseline LB (v55)   : {BASELINE_LB:.3f}')
    log(f'Delta vs Baseline   : {delta:+.3f}')
    log(f'Rank 10 Threshold   : {RANK_10_THRESHOLD:.3f}')
    log(f'Top 10 Reached?     : {"YES" if top_10_reached else "NO (Further Iteration Required)"}')
    log('=' * 80 + '\n')

    # -------------------------------------------------------------------------
    # STAGE 5: Save execution and score details to artifacts/validation/v61_submission.json
    # -------------------------------------------------------------------------
    log('STAGE 5: Saving validation results to artifacts/validation/v61_submission.json...')
    os.makedirs('artifacts/validation', exist_ok=True)
    out_data = {
        'experiment_id': 'EXP-V61-CALIBRATED-CONTINUOUS-FUSION',
        'version': 'v61',
        'title': 'v61: Restored 0.478 v55 Base with Calibrated Continuous Multi-Channel Fusion',
        'kernel': KERNEL_SLUG,
        'kernel_version': 1,
        'submission_ref': tracked_ref,
        'submitted_at_utc': str(final_sub_record.date),
        'completed_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'message': MESSAGE,
        'status': str(final_sub_record.status),
        'public_score': public_score,
        'baseline_lb': BASELINE_LB,
        'delta_vs_baseline': delta,
        'rank_10_threshold': RANK_10_THRESHOLD,
        'top_10_reached': top_10_reached,
        'architecture_components': {
            'foundation': 'Restored 0.478 Base (v55 Orthogonal Rank Fusion)',
            'cell1_invariant': 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)',
            'cell8_invariant': 'combined.mean(0) unaltered neural scan pooling',
            'cell10_depth3_clamp': 'max_breaks=3, w3=0.30, margin >= 0.095, oldmargin >= 0.028',
            'cell15_sovereign_shield': 'lib_max >= 0.90 authentic reference match protection',
            'cell15_baseline_weights': 'w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.02',
            'continuous_analog_rrf': 'Engine 2 analog propagation rank term w_e2=0.10 / (3.0 + e2r)',
            'continuous_neural_modulation': 'Query-standardized continuous neural modulation w_nz=0.02 * tanh(z_scores / 3.0)',
            'saturated_pop_prior': 'min(p_val, 20.0) / 20.0 bounded normalization',
            'dedup_backfill_source': 'Strictly restricted to (submission_CUSTOM.csv, submission_V2.csv)'
        }
    }

    out_path = 'artifacts/validation/v61_submission.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out_data, f, indent=2)
    log(f'Successfully recorded submission outcome to {out_path}')


if __name__ == '__main__':
    main()
