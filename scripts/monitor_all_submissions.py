import datetime
import functools
import json
import os
import socket
import sys
import time

socket.setdefaulttimeout(30)
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
BASELINE_LB = 0.477
RANK_10_THRESHOLD = 0.484
NORTH_STAR = 0.700

LOG_FILE = 'artifacts/validation/unified_submissions_execution.log'
STATUS_FILE = 'artifacts/validation/unified_submissions_status.json'

TRACKED_SUBMISSIONS = {
    '57845909': {
        'version': 'v51',
        'title': 'v51: Sovereign Dedup + DocPrior',
        'kernel': 'abhishek6545/casmi26-apex-sota-v51-sovereign-dedup-docprior',
        'experiment_id': 'EXP-V51-SOVEREIGN-DEDUP-DOCPRIOR',
        'target_regime': 'Tautomer/Skeletal Dedup + NP Literature Prior (w_pop=0.14)',
        'features': {
            'foundation': '0.477 Base (w_mid=0.75, rescue=0, unaltered neural head)',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'promotion_clamp': 'conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection',
            'documentation_prior': 'w_pop=0.14 natural product literature frequency prior',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer'
        }
    },
    '57846424': {
        'version': 'v52',
        'title': 'v52: Multi-Engine Consensus (~0.517 target)',
        'kernel': 'abhishek6545/casmi26-apex-sota-v52-top-competitor-consensus',
        'experiment_id': 'EXP-V52-TOP-COMPETITOR-CONSENSUS',
        'target_regime': 'Direct Top-1 Competitor Consensus Ensemble (~0.517 LB)',
        'features': {
            'foundation': '0.477 Base + Top-Competitor Multi-Engine Consensus',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'promotion_clamp': 'conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection',
            'formula_gated_isomers': 'tight formula-gated isomer consensus ranking',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer'
        }
    },
    '57846420': {
        'version': 'v54',
        'title': 'v54: Multi-Spectrum Forward Verification',
        'kernel': 'abhishek6545/casmi26-apex-sota-v54-multi-spectrum-forward',
        'experiment_id': 'EXP-V54-MULTI-SPECTRUM-FORWARD',
        'target_regime': 'Multi-Spectrum Collision Energy Forward Verification (10, 20, 40 eV)',
        'features': {
            'foundation': '0.477 Base + Multi-Spectrum Collision Forward Verification',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'forward_verification': 'multi-collision energy forward verification (agreement >= 0.75)',
            'promotion_clamp': 'conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection',
            'documentation_prior': 'w_pop=0.14 natural product literature prior',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer'
        }
    },
    '57847184': {
        'version': 'v55',
        'title': 'v55: Orthogonal Rank-Fusion Ensemble',
        'kernel': 'abhishek6545/casmi26-apex-sota-v55-orthogonal-rank-fusion',
        'experiment_id': 'EXP-V55-ORTHOGONAL-RANK-FUSION',
        'target_regime': 'Multi-Channel Orthogonal Rank Fusion (Physical + Neural + Library)',
        'features': {
            'foundation': '0.477 Base + Multi-Channel Orthogonal Rank Fusion',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'orthogonal_fusion': 'reciprocal rank fusion over physical, neural, and library channels',
            'promotion_clamp': 'conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer'
        }
    },
    '57847334': {
        'version': 'v53',
        'title': 'v53: Class-2 Adduct-Shifted Analog',
        'kernel': 'abhishek6545/casmi26-apex-sota-v53-class2-adduct-shifted-analog',
        'experiment_id': 'EXP-V53-CLASS2-ADDUCT-SHIFTED-ANALOG',
        'target_regime': 'Class-2 Generalization (~84% test set regime: no library match)',
        'features': {
            'foundation': '0.477 Base + Class-2 Generalization',
            'depth3_physical_engine': 'max_breaks=3, w3=0.30 fragment simulation',
            'class2_same_polarity_analog': 'same-polarity analog propagation boost + analog-neural coherence bonus',
            'adduct_shifted_library': 'adduct-shifted library matching bonus (+0.008 Class-1 gain)',
            'promotion_clamp': 'conservative clamp (margin >= 0.095, oldmargin >= 0.028)',
            'sovereign_match_shield': 'lib_max >= 0.90 high-confidence library match protection',
            'skeletal_deduplication': 'in-pool InChIKey14 deduplication preserving highest-confidence tautomer'
        }
    }
}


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


def write_submission_artifact(ref, meta, sub_obj, score):
    v = meta['version']
    out_file = f'artifacts/validation/{v}_submission.json'
    if os.path.exists(out_file):
        return  # already written

    delta = score - BASELINE_LB
    top_10 = score >= RANK_10_THRESHOLD
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    data = {
        'experiment_id': meta['experiment_id'],
        'version': v,
        'title': meta['title'],
        'kernel': meta['kernel'],
        'submission_ref': ref,
        'submitted_at_utc': str(sub_obj.date),
        'completed_at_utc': now_utc,
        'message': str(sub_obj.description),
        'status': str(sub_obj.status),
        'public_score': score,
        'baseline_lb': BASELINE_LB,
        'delta_vs_baseline': delta,
        'rank_10_threshold': RANK_10_THRESHOLD,
        'top_10_reached': top_10,
        'target_regime': meta['target_regime'],
        'features': meta['features']
    }

    try:
        os.makedirs('artifacts/validation', exist_ok=True)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        log(f'>>> SUCCESS: Saved structured score artifact for {v} (Ref {ref}) -> {out_file}')
    except Exception as exc:
        log(f'ERROR writing submission artifact {out_file}: {exc}')


def write_status_snapshot(state):
    try:
        os.makedirs('artifacts/validation', exist_ok=True)
        with open(STATUS_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Unified submission monitor')
    parser.add_argument('--once', action='store_true', help='Run a single poll cycle and exit')
    parser.add_argument('--interval', type=int, default=30, help='Polling interval in seconds')
    args = parser.parse_args()

    log('=' * 80)
    log('UNIFIED SUBMISSION MONITOR: TRACKING 5 DAILY QUOTA SUBMISSIONS')
    log(f'Competition        : {COMP}')
    log(f'Baseline LB        : {BASELINE_LB:.3f}')
    log(f'Top-10 Cutoff      : {RANK_10_THRESHOLD:.3f}')
    log(f'North Star Target  : {NORTH_STAR:.3f}')
    log('Tracked Submissions:')
    for ref, item in TRACKED_SUBMISSIONS.items():
        log(f'  - Ref {ref}: {item["title"]} [{item["kernel"]}]')
    log('=' * 80)

    api = kaggle.KaggleApi()
    api.authenticate()

    state = {
        'updated_at_utc': None,
        'all_completed': False,
        'submissions': {}
    }
    for ref, meta in TRACKED_SUBMISSIONS.items():
        state['submissions'][ref] = {
            'ref': ref,
            'version': meta['version'],
            'title': meta['title'],
            'status': 'PENDING',
            'public_score': None,
            'error': None,
            'completed': False
        }

    poll = 0
    max_polls = 360  # 360 * 30s = 3 hours maximum
    while poll < max_polls:
        poll += 1
        ts_now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        state['updated_at_utc'] = ts_now

        try:
            # Single API call per cycle to get all submissions
            subs = api.competition_submissions(COMP)
            subs_by_ref = {str(s.ref): s for s in subs}

            completed_count = 0
            lines = []
            for ref, meta in TRACKED_SUBMISSIONS.items():
                s = subs_by_ref.get(ref)
                sub_state = state['submissions'][ref]
                if s is not None:
                    raw_stat = str(s.status)
                    sc_str = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()

                    sub_state['status'] = raw_stat
                    sub_state['error'] = err if err else None

                    is_done = False
                    if sc_str != '':
                        try:
                            score_val = float(sc_str)
                            sub_state['public_score'] = score_val
                            is_done = True
                            sub_state['completed'] = True
                            write_submission_artifact(ref, meta, s, score_val)
                        except ValueError:
                            pass
                    elif 'COMPLETE' in raw_stat.upper():
                        is_done = True
                        sub_state['completed'] = True
                    elif 'ERROR' in raw_stat.upper():
                        is_done = True
                        sub_state['completed'] = True
                        log(f'>>> SUBMISSION ERROR for {meta["version"]} (Ref {ref}): {err}')

                    if is_done:
                        completed_count += 1

                    lines.append(f"  {meta['version']:4s} (Ref {ref}) | Status: {raw_stat:26s} | Score: {sc_str:6s} | Err: {err}")
                else:
                    lines.append(f"  {meta['version']:4s} (Ref {ref}) | NOT FOUND IN API RESPONSE")

            log(f'[Poll {poll:03d} | {ts_now}] Tracking {len(TRACKED_SUBMISSIONS)} submissions ({completed_count}/{len(TRACKED_SUBMISSIONS)} finished):')
            for line in lines:
                log(line)

            write_status_snapshot(state)

            if completed_count == len(TRACKED_SUBMISSIONS):
                state['all_completed'] = True
                write_status_snapshot(state)
                log('\n' + '=' * 80)
                log('ALL 5 STRATEGIC SUBMISSIONS HAVE COMPLETED SCORING!')
                log('=' * 80)
                for ref, meta in TRACKED_SUBMISSIONS.items():
                    s_info = state['submissions'][ref]
                    sc = s_info['public_score']
                    sc_fmt = f"{sc:.3f}" if sc is not None else "N/A"
                    log(f"{meta['version']:4s} ({meta['title']}) -> Score: {sc_fmt} | Status: {s_info['status']}")
                log('=' * 80)
                break

            if args.once:
                log("Completed single poll (--once mode). Exiting.")
                break

        except Exception as exc:
            log(f'[Poll {poll:03d} | {ts_now}] Kaggle API check warning: {exc}')

        time.sleep(args.interval)

    log('Unified Submission Monitor exiting cleanly.')


if __name__ == '__main__':
    main()
