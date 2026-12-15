"""Deployment, Monitoring, and Submission Automation Script for CASMI 2026 Kernels v66 and v67.

Candidate 1 (v66): Canonical Tautomer-Skeletal Deduplication & Saturated Multi-Channel Anchor
Candidate 2 (v67): 5-Gate Orthogonally-Gated Class-2 Leader Promotion + Canonical Tautomer Dedup

Pushes both kernels to Kaggle GPU queue, monitors remote execution,
downloads and verifies submission.csv files, dispatches competition submissions,
monitors scoring, and records validation outcomes.
"""
import argparse
import datetime
import functools
import json
import os
import subprocess
import sys
import time
import pandas as pd
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
BASELINE_LB = 0.478
RANK_10_THRESHOLD = 0.486

LOG_FILE = 'artifacts/validation/v66_v67_execution.log'

TARGETS = [
    {
        'version': 'v66',
        'slug': 'abhishek6545/casmi26-apex-sota-v66-canonical-tautomer-dedup',
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v66_kernel',
        'message': 'Apex SOTA v66: Canonical Tautomer-Skeletal Deduplication (TautomerEnumerator().Canonicalize + RemoveStereochemistry) + Formula-Consistent Slot Reclaim on (CUSTOM, V2) + Golden Prior Balance (w_phys=0.20, w_pop=0.14, w_spec=0.05, w_np=0.03, w_e2=0.06)',
        'json_path': 'artifacts/validation/v66_submission.json',
        'out_dir': 'artifacts/kernel_out_v66',
        'title': 'CASMI26 Apex SOTA v66 Canonical Tautomer Dedup',
        'experiment_id': 'EXP-V66-CANONICAL-TAUTOMER-DEDUP',
        'hypothesis': 'Canonical Tautomer-Skeletal Deduplication with official competition scorer identity eliminates redundant tautomers and reclaims slots with formula-consistent candidates'
    },
    {
        'version': 'v67',
        'slug': 'abhishek6545/casmi26-apex-sota-v67-5gate-leader-promotion',
        'dir': 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel',
        'message': 'Apex SOTA v67: Strict 5-Gate Orthogonally-Gated Class-2 Leader Promotion (Class-2 lib_max < 0.85, same formula, frag margin >= 0.080, neural nr_c2==1 & nr_c1>=3, energy votes >= 70%) + Sub-Threshold Library Damping + Canonical Tautomer Dedup',
        'json_path': 'artifacts/validation/v67_submission.json',
        'out_dir': 'artifacts/kernel_out_v67',
        'title': 'CASMI26 Apex SOTA v67 5Gate Leader Promotion',
        'experiment_id': 'EXP-V67-5GATE-LEADER-PROMOTION',
        'hypothesis': 'Strict 5-Gate orthogonally-gated leader promotion breaks the frozen rank-1 deadlock on Class-2 queries without damaging Class-1 library matches'
    }
]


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


def verify_submission_file(csv_path):
    """Rigorous verification of submission.csv format according to competition rules."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Submission file {csv_path} does not exist.")
    
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    
    # 1. Column names
    if list(df.columns) != ['molecule_id', 'smiles']:
        raise ValueError(f"Invalid columns: {list(df.columns)}, expected ['molecule_id', 'smiles']")
    
    # 2. Row count
    if len(df) != 400:
        raise ValueError(f"Row count mismatch: {len(df)}, expected exactly 400 rows")
    
    # 3. Unique, non-empty molecule_id
    if not df['molecule_id'].is_unique:
        raise ValueError("molecule_id contains duplicate values")
    if (df['molecule_id'] == '').any():
        raise ValueError("molecule_id contains empty strings")
    
    # 4. Valid SMILES format per row
    for idx, row in df.iterrows():
        mid = row['molecule_id']
        s_val = row['smiles']
        if not s_val or len(s_val.strip()) == 0:
            raise ValueError(f"Row {idx} (mid {mid}) has empty smiles")
        smis = s_val.split(';')
        if not (1 <= len(smis) <= 25):
            raise ValueError(f"Row {idx} (mid {mid}) has {len(smis)} SMILES (must be 1-25)")
        if len(set(smis)) != len(smis):
            raise ValueError(f"Row {idx} (mid {mid}) has duplicate SMILES in candidate list")
        if any(len(s.strip()) == 0 for s in smis):
            raise ValueError(f"Row {idx} (mid {mid}) has empty SMILES tokens")
            
    log(f"Verification PASSED for {csv_path}: 400 rows, unique IDs, 1-25 unique SMILES/row.")
    return True


def try_push_kernel(k_dir, slug):
    """Attempt pushing kernel via Kaggle CLI. Return (success: bool, rate_limited: bool, msg: str)."""
    cmd = [sys.executable, '-m', 'kaggle', 'kernels', 'push', '-p', k_dir]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = (proc.stdout + '\n' + proc.stderr).strip()
        low = out.lower()
        if 'successfully' in low or 'kernel version has been created' in low:
            return True, False, out
        if 'maximum batch gpu session count' in low or 'rate limit' in low:
            return False, True, out
        return False, False, out
    except Exception as exc:
        return False, False, str(exc)


def get_kernel_status(api, slug):
    """Retrieve kernel status via API with CLI fallback."""
    try:
        k_stat = api.kernels_status(slug)
        status_str = str(getattr(k_stat, 'status', '')).upper()
        failure_msg = str(getattr(k_stat, 'failureMessage', '') or getattr(k_stat, 'failure_message', '') or '')
        if status_str and status_str != 'UNKNOWN':
            return status_str, failure_msg
    except Exception:
        pass

    try:
        cmd = [sys.executable, '-m', 'kaggle', 'kernels', 'status', slug]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        out = (proc.stdout + ' ' + proc.stderr).upper()
        if 'COMPLETE' in out:
            return 'COMPLETE', ''
        if 'RUNNING' in out or 'QUEUED' in out:
            return 'RUNNING', ''
        if 'ERROR' in out or 'FAIL' in out:
            return 'ERROR', proc.stdout + ' ' + proc.stderr
        return out.strip(), ''
    except Exception as exc2:
        return 'UNKNOWN', str(exc2)


def download_output_with_retry(api, slug, out_dir, max_attempts=5):
    """Download kernel output with retries on transient network errors."""
    os.makedirs(out_dir, exist_ok=True)
    for attempt in range(max_attempts):
        try:
            log(f"Downloading output for {slug} to {out_dir} (attempt {attempt+1}/{max_attempts})...")
            api.kernels_output(slug, path=out_dir, file_pattern=r'submission\.csv', page_size=100)
            sub_file = os.path.join(out_dir, 'submission.csv')
            if os.path.isfile(sub_file) and os.path.getsize(sub_file) > 1000:
                log(f"Successfully downloaded output via API: {sub_file} ({os.path.getsize(sub_file)} bytes)")
                return True
        except Exception as exc:
            log(f"API output download exception: {exc}")
        
        try:
            cmd = [sys.executable, '-m', 'kaggle', 'kernels', 'output', slug, '-p', out_dir]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            sub_file = os.path.join(out_dir, 'submission.csv')
            if os.path.isfile(sub_file) and os.path.getsize(sub_file) > 1000:
                log(f"Successfully downloaded output via CLI: {sub_file} ({os.path.getsize(sub_file)} bytes)")
                return True
            else:
                log(f"CLI output download output: {proc.stdout} {proc.stderr}")
        except Exception as exc2:
            log(f"CLI output download exception: {exc2}")
        
        time.sleep(10)
    return False


def main():
    parser = argparse.ArgumentParser(description="Deploy, monitor, verify, and submit v66 and v67.")
    parser.add_argument('--poll-interval', type=int, default=30, help="Seconds between polls (default: 30)")
    parser.add_argument('--skip-push', action='store_true', help="Skip pushing if already pushed")
    args = parser.parse_args()

    api = kaggle.KaggleApi()
    api.authenticate()

    log("=" * 80)
    log("CASMI 2026: APEX SOTA DEPLOYMENT & SCORING PIPELINE (v66 & v67)")
    log("=" * 80)

    state = {}
    existing_subs = []
    try:
        existing_subs = api.competition_submissions(COMP)
    except Exception as e:
        log(f"Warning: could not fetch existing submissions at startup: {e}")

    for t in TARGETS:
        ver = t['version']
        found_ref = None
        for s in existing_subs:
            desc = getattr(s, 'description', '') or ''
            if f"Apex SOTA {ver}" in str(desc):
                found_ref = str(s.ref)
                break

        if found_ref:
            state[ver] = {
                'status': 'SUBMITTED',
                'push_attempts': 1,
                'pushed_at': None,
                'completed_at': None,
                'submission_ref': found_ref,
                'public_score': None,
                'error': None,
                'note': f'Detected existing submission (Ref: {found_ref})'
            }
            log(f"[{ver}] Found existing active submission Ref: {found_ref}")
        else:
            state[ver] = {
                'status': 'UNPUSHED' if not args.skip_push else 'RUNNING',
                'push_attempts': 0,
                'pushed_at': None,
                'completed_at': None,
                'submission_ref': None,
                'public_score': None,
                'error': None,
                'note': ''
            }

    max_concurrent_gpus = 2

    # Main orchestration loop
    while True:
        all_terminal = True
        active_running_count = 0

        for t in TARGETS:
            ver = t['version']
            st = state[ver]['status']
            if st in ('RUNNING', 'PUSHING'):
                active_running_count += 1
            if st not in ('SCORED', 'FAILED'):
                all_terminal = False

        if all_terminal:
            log("\n>>> BOTH TARGETS (v66 & v67) HAVE REACHED TERMINAL STATE! <<<\n")
            break

        # Stage A: Push eligible UNPUSHED kernels
        for t in TARGETS:
            ver = t['version']
            if state[ver]['status'] == 'UNPUSHED':
                if active_running_count < max_concurrent_gpus:
                    log(f"Attempting to push {ver} ({t['slug']})... [Active batch GPUs: {active_running_count}/{max_concurrent_gpus}]")
                    state[ver]['push_attempts'] += 1
                    ok, rate_limited, out_msg = try_push_kernel(t['dir'], t['slug'])
                    if ok:
                        log(f">>> {ver} PUSHED SUCCESSFULLY! Output: {out_msg}")
                        state[ver]['status'] = 'RUNNING'
                        state[ver]['pushed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        state[ver]['note'] = 'Kernel pushed and running on GPU'
                        active_running_count += 1
                    elif rate_limited:
                        log(f"{ver} push hit GPU batch limit: {out_msg}. Waiting for a running session to finish.")
                        state[ver]['note'] = 'Queued: Waiting for GPU slot'
                        break
                    else:
                        log(f"{ver} push unexpected response: {out_msg}. Retrying next cycle.")
                        state[ver]['note'] = f"Push retry: {out_msg[:50]}"
                else:
                    state[ver]['note'] = f'Waiting for active GPUs ({active_running_count}/2 occupied)'

        # Stage B: Check running kernels
        for t in TARGETS:
            ver = t['version']
            slug = t['slug']
            if state[ver]['status'] == 'RUNNING':
                try:
                    status_str, failure_msg = get_kernel_status(api, slug)
                    log(f"[{ver}] Kernel Status: {status_str} | Failure: {failure_msg}")

                    if 'COMPLETE' in status_str:
                        log(f">>> [{ver}] Remote execution COMPLETE! Proceeding to download and verify output...")
                        state[ver]['status'] = 'KERNEL_COMPLETE'
                        state[ver]['completed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        state[ver]['note'] = 'Execution COMPLETE, ready for output download'
                    elif 'ERROR' in status_str or 'FAIL' in status_str or 'CANCEL' in status_str:
                        log(f">>> [{ver}] Kernel execution FAILED with error: {failure_msg}")
                        state[ver]['status'] = 'FAILED'
                        state[ver]['error'] = failure_msg
                        state[ver]['note'] = f"Execution failed: {failure_msg}"
                    else:
                        state[ver]['note'] = f"Executing on GPU ({status_str})"
                except Exception as exc:
                    log(f"[{ver}] Polling exception: {exc}")

        # Stage C: Download output, verify, and submit to competition
        for t in TARGETS:
            ver = t['version']
            slug = t['slug']
            if state[ver]['status'] == 'KERNEL_COMPLETE':
                out_dir = t['out_dir']
                downloaded = download_output_with_retry(api, slug, out_dir)
                if not downloaded:
                    log(f"[{ver}] FAILED to download output after multiple attempts.")
                    state[ver]['status'] = 'FAILED'
                    state[ver]['error'] = 'Output download failed'
                    continue

                sub_path = os.path.join(out_dir, 'submission.csv')
                try:
                    verify_submission_file(sub_path)
                    log(f"[{ver}] Output verification succeeded! Dispatching to competition...")
                except Exception as e:
                    log(f"[{ver}] Output verification FAILED: {e}")
                    state[ver]['status'] = 'FAILED'
                    state[ver]['error'] = f'Verification failed: {e}'
                    continue

                # Submit to competition with retry logic
                sub_dispatched = False
                for sub_attempt in range(10):
                    try:
                        sub_kwargs = {
                            'file_name': 'submission.csv',
                            'competition': COMP,
                            'kernel': slug,
                            'kernel_version': 1,
                            'message': t['message']
                        }
                        sub_res = api.competition_submit_code(**sub_kwargs)
                        log(f"[{ver}] Competition submit dispatched! Result: {sub_res}")
                        sub_dispatched = True
                        break
                    except Exception as e:
                        err_msg = str(e).lower()
                        if 'limit reached' in err_msg or 'quota' in err_msg or 'too many' in err_msg:
                            log(f"[{ver}] Submission quota limit encountered: {e}. Retrying in 60s...")
                            time.sleep(60)
                        else:
                            log(f"[{ver}] Submission exception: {e}. Retrying in 30s...")
                            time.sleep(30)

                if not sub_dispatched:
                    log(f"[{ver}] Could not dispatch submission to competition.")
                    state[ver]['status'] = 'FAILED'
                    state[ver]['error'] = 'Competition dispatch failed'
                    continue

                time.sleep(10)

                # Identify submission ref
                subs = api.competition_submissions(COMP)
                tracked_ref = None
                if subs:
                    for s in subs:
                        desc = getattr(s, 'description', '') or ''
                        if f"Apex SOTA {ver}" in str(desc):
                            tracked_ref = str(s.ref)
                            break
                    if tracked_ref is None and subs:
                        tracked_ref = str(subs[0].ref)

                state[ver]['submission_ref'] = tracked_ref
                state[ver]['status'] = 'SUBMITTED'
                state[ver]['note'] = f'Submitted to competition (Ref: {tracked_ref})'
                log(f"[{ver}] Tracked submission Ref: {tracked_ref}")

        # Stage D: Monitor competition submissions until scored
        for t in TARGETS:
            ver = t['version']
            ref = state[ver]['submission_ref']
            if state[ver]['status'] == 'SUBMITTED' and ref:
                try:
                    subs = api.competition_submissions(COMP)
                    for s in subs:
                        if str(s.ref) == str(ref):
                            sub_stat = str(s.status).upper()
                            score_val = getattr(s, 'public_score', None)
                            if score_val is None:
                                score_val = getattr(s, 'publicScore', None)
                            err_desc = getattr(s, 'error_description', '') or getattr(s, 'errorDescription', '') or ''

                            log(f"[{ver}] Ref {ref} -> Status: {sub_stat} | Score: {score_val} | Err: {err_desc}")

                            if 'COMPLETE' in sub_stat or (score_val is not None and str(score_val).strip() != ''):
                                score_float = float(score_val)
                                delta = score_float - BASELINE_LB
                                top_10 = score_float >= RANK_10_THRESHOLD
                                state[ver]['public_score'] = score_float
                                state[ver]['status'] = 'SCORED'
                                state[ver]['note'] = f"Scored: {score_float:.3f}"

                                log("\n" + "=" * 80)
                                log(f"OFFICIAL SCORE RECORDED FOR {ver.upper()}: {score_float:.3f} (Delta: {delta:+.3f})")
                                log(f"Top 10 Reached? {'YES!' if top_10 else 'No'}")
                                log("=" * 80 + "\n")

                                out_rec = {
                                    'experiment_id': t['experiment_id'],
                                    'version': ver,
                                    'title': t['title'],
                                    'hypothesis': t['hypothesis'],
                                    'kernel': t['slug'],
                                    'kernel_version': 1,
                                    'submission_ref': ref,
                                    'submitted_at_utc': str(getattr(s, 'date', '')),
                                    'completed_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                                    'message': t['message'],
                                    'status': str(s.status),
                                    'public_score': score_float,
                                    'baseline_lb': BASELINE_LB,
                                    'delta_vs_baseline': delta,
                                    'rank_10_threshold': RANK_10_THRESHOLD,
                                    'top_10_reached': top_10,
                                    'verification': {
                                        'row_count': 400,
                                        'columns': ['molecule_id', 'smiles'],
                                        'unique_ids': True,
                                        'smiles_per_row_bounds': [1, 25],
                                        'no_nans_or_empty': True
                                    }
                                }
                                with open(t['json_path'], 'w', encoding='utf-8') as jf:
                                    json.dump(out_rec, jf, indent=2)
                                log(f"Saved {ver} outcome record to {t['json_path']}")
                                break
                            elif 'ERROR' in sub_stat or 'FAIL' in sub_stat:
                                state[ver]['status'] = 'FAILED'
                                state[ver]['error'] = err_desc or 'Scoring failed'
                                state[ver]['note'] = f"Scoring failed: {err_desc}"
                                log(f"[{ver}] Ref {ref} FAILED scoring: {err_desc}")
                                break
                except Exception as exc:
                    log(f"[{ver}] Submission polling exception: {exc}")

        log("-" * 60)
        log(f"Cycle summary: v66=[{state['v66']['status']}] v67=[{state['v67']['status']}] | Next poll in {args.poll_interval}s")
        log("-" * 60)
        time.sleep(args.poll_interval)


if __name__ == '__main__':
    main()
