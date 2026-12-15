"""Autonomous Resume Orchestrator for CASMI 2026 Apex SOTA: v111 to v115."""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "artifacts" / "validation" / "v111_to_v115_results.json"

VARIATIONS_LOOKUP = {
    "v111": {
        "id": "v111",
        "name": "Apex SOTA v111 Bipartite Network (Test + Reference Scaffold Voting)",
        "slug": "abhishek6545/casmi26-apex-sota-v111-bipartite-network",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v111_kernel"),
        "message": "Apex SOTA v111: Bipartite Network (N-1c LAM=0.35, ExtLib Reference Scaffold Consensus BETA=0.45, Shielded R1)",
    },
    "v112": {
        "id": "v112",
        "name": "Apex SOTA v112 Dual Spectrum Model Ensemble",
        "slug": "abhishek6545/casmi26-apex-sota-v112-dual-spectrum-model",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v112_kernel"),
        "message": "Apex SOTA v112: Dual Spectrum Model Ensemble (Saner v1 + Ahmed Berat Long-Schedule 40x2000, LAM=0.35)",
    },
    "v113": {
        "id": "v113",
        "name": "Apex SOTA v113 Hub-Damped Density-Calibrated Network",
        "slug": "abhishek6545/casmi26-apex-sota-v113-hub-damped-network",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v113_kernel"),
        "message": "Apex SOTA v113: Hub-Damped Network (K_max=8 neighbors, p=3.5, LAM=0.38, Sovereign Shielded R1)",
    },
    "v114": {
        "id": "v114",
        "name": "Apex SOTA v114 Neutral Loss Fragment Consistency Verification",
        "slug": "abhishek6545/casmi26-apex-sota-v114-frag-consistency",
        "dir": str(ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v114_kernel"),
        "message": "Apex SOTA v114: Fragment Consistency Verification (Major Neutral Losses H2O/CO/CO2/Hexose on R2-25)",
    },
    "v115": {
        "id": "v115",
        "name": "Apex SOTA v115 Grand Synergy Frontier",
        "slug": "abhishek6545/casmi26-apex-sota-v115-apex-grand-synergy",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v115_kernel"),
        "message": "Apex SOTA v115: Grand Synergy (Bipartite Network + Hub Damping + timsTOF -1.5ppm Mass Offset + Sovereign Shield)",
    },
}


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def push_kernel_with_retry(api: KaggleApi, kernel_dir: str, kernel_slug: str) -> str:
    log(f"Pushing kernel from {kernel_dir} -> {kernel_slug}...")
    abs_dir = os.path.abspath(kernel_dir)
    for attempt in range(5):
        try:
            res = api.kernels_push(abs_dir)
            log(f"Push response: {res}")
            real_slug = kernel_slug
            if hasattr(res, "ref") and res.ref:
                real_slug = res.ref.replace("/code/", "")
            elif isinstance(res, dict) and "ref" in res:
                real_slug = res["ref"].replace("/code/", "")
            log(f"Resolved active kernel slug: {real_slug}")
            return real_slug
        except Exception as e:
            log(f"Attempt {attempt+1} push error for {kernel_slug}: {e}")
            time.sleep(6)
    raise RuntimeError(f"Failed to push {kernel_slug} after 5 attempts")


def submit_kernel_to_competition(api: KaggleApi, kernel_slug: str, message: str, version: int = 1):
    log(f"Dispatching competition submission: {kernel_slug} (version {version}) -> {COMPETITION}")
    sub_ref = None
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=kernel_slug,
                kernel_version=version,
                message=message,
            )
            log(f"competition_submit_code response: {res}")
            if hasattr(res, "ref") and res.ref:
                sub_ref = res.ref
            elif isinstance(res, dict) and "ref" in res:
                sub_ref = res["ref"]
            break
        except Exception as e:
            log(f"competition_submit_code attempt {attempt+1} notice: {e}")
            time.sleep(10)

    time.sleep(8)
    try:
        subs = api.competition_submissions(COMPETITION)
        if sub_ref:
            matched = [s for s in subs if str(s.ref) == str(sub_ref)]
            if matched:
                sub = matched[0]
                return sub.ref, str(sub.status), str(sub.date)
            return sub_ref, "SubmissionStatus.PENDING", str(datetime.datetime.now(datetime.timezone.utc))
        matched = [s for s in subs if s.description == message]
        if matched:
            sub = matched[0]
            log(f">>> Official Submission Registered: Ref {sub.ref} | Status {sub.status} | Date {sub.date} <<<")
            return sub.ref, str(sub.status), str(sub.date)
    except Exception as e:
        log(f"Subs lookup warning: {e}")
        if sub_ref:
            return sub_ref, "SubmissionStatus.PENDING", str(datetime.datetime.now(datetime.timezone.utc))
    return None, "FAILED_MATCH", None


def main():
    api = KaggleApi()
    api.authenticate()

    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    running: dict[str, dict] = {}
    queue: list[dict] = []

    # Determine running and queued items
    for v_id, meta in VARIATIONS_LOOKUP.items():
        rec = records[v_id]
        if rec.get("submission_ref"):
            log(f"[{v_id}] Already submitted as Ref {rec['submission_ref']}.")
            continue
        # Check kernel status
        try:
            st = api.kernels_status(meta["slug"])
            raw = str(getattr(st, "_status", None) or getattr(st, "status", None)).upper()
            if "COMPLETE" in raw:
                log(f"[{v_id}] Kernel COMPLETE! Submitting now...")
                ref, status, date = submit_kernel_to_competition(api, meta["slug"], meta["message"], version=1)
                rec["submission_ref"] = ref
                rec["submission_status"] = status
                rec["submission_date"] = date
                rec["kernel_status"] = "COMPLETE"
                with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2)
            elif "RUNNING" in raw or "QUEUED" in raw:
                log(f"[{v_id}] Active on Kaggle: {raw}")
                running[v_id] = meta
                rec["kernel_status"] = raw
            else:
                queue.append(meta)
        except Exception as e:
            log(f"[{v_id}] Status check exception: {e}. Adding to queue.")
            queue.append(meta)

    log(f"Initial state: Running={list(running.keys())}, Queued={[q['id'] for q in queue]}")
    start_time = time.time()
    max_wait_seconds = 14400

    while (queue or running) and (time.time() - start_time < max_wait_seconds):
        # Fill open GPU slots up to 2
        while len(running) < 2 and len(queue) > 0:
            var = queue.pop(0)
            v_id = var["id"]
            slug = var["slug"]
            k_dir = var["dir"]
            try:
                real_slug = push_kernel_with_retry(api, k_dir, slug)
                var["slug"] = real_slug
                records[v_id]["slug"] = real_slug
                records[v_id]["kernel_status"] = "RUNNING"
                running[v_id] = var
                log(f"Slot filled: {v_id} ({real_slug}) is RUNNING. Active GPU slots: {len(running)}/2")
                time.sleep(5)
            except Exception as e:
                log(f"Failed to push {v_id}: {e}")
                records[v_id]["kernel_status"] = f"PUSH_ERROR: {e}"

        # Poll running kernels
        completed_ids = []
        for v_id, var in list(running.items()):
            slug = var["slug"]
            try:
                st = api.kernels_status(slug)
                raw_st = str(getattr(st, "_status", None) or getattr(st, "status", None)).upper()
                msg = getattr(st, "_failure_message", None) or getattr(st, "failure_message", None)

                if "COMPLETE" in raw_st:
                    log(f"Kernel {v_id} ({slug}) SUCCEEDED! Status: {raw_st}")
                    records[v_id]["kernel_status"] = "COMPLETE"

                    # Submit immediately
                    ref, sub_status, sub_date = submit_kernel_to_competition(
                        api=api,
                        kernel_slug=slug,
                        message=var["message"],
                        version=1,
                    )
                    records[v_id]["submission_ref"] = ref
                    records[v_id]["submission_status"] = sub_status
                    records[v_id]["submission_date"] = sub_date

                    if ref:
                        completed_ids.append(v_id)
                        log(f"Successfully registered submission for {v_id}: Ref {ref}")
                    else:
                        log(f"Submission failed for {v_id}, will retry submission next cycle...")

                elif "ERROR" in raw_st or "FAILED" in raw_st:
                    log(f"Kernel {v_id} ({slug}) FAILED: {msg}")
                    records[v_id]["kernel_status"] = f"FAILED: {msg}"
                    completed_ids.append(v_id)
                else:
                    log(f"Kernel {v_id} is {raw_st}")

            except Exception as exc:
                log(f"Error checking {v_id}: {exc}")

        for v_id in completed_ids:
            running.pop(v_id, None)
            log(f"Slot released by {v_id}. Remaining in queue: {len(queue)}, Running: {len(running)}")

        # Save state
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if queue or running:
            time.sleep(25)

    log("=" * 70)
    log("All 5 kernels dispatched. Now monitoring public LB scoring...")
    log("=" * 70)

    score_start = time.time()
    while time.time() - score_start < 14400:
        all_scored = True
        try:
            subs = api.competition_submissions(COMPETITION)
            for v_id, rec in records.items():
                ref = rec.get("submission_ref")
                if not ref:
                    continue
                matched = [s for s in subs if str(s.ref) == str(ref)]
                if matched:
                    sub = matched[0]
                    rec["submission_status"] = str(sub.status)
                    score = getattr(sub, "public_score", None)
                    if score is not None and str(score).strip() != "":
                        rec["public_score"] = float(score)
                        log(f"*** SCORED: {v_id} ({rec['slug']}) Ref {ref} -> SCORE = {score} ***")
                    else:
                        all_scored = False
        except Exception as e:
            log(f"Score check error: {e}")
            all_scored = False

        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        valid_count = len([r for r in records.values() if r.get("submission_ref")])
        scored_count = len([r for r in records.values() if r.get("public_score") is not None])
        log(f"Scoring Progress: {scored_count}/{valid_count} scored.")

        if all_scored and valid_count == 5:
            log("ALL 5 SUBMISSIONS HAVE SCORED ON LEADERBOARD!")
            break

        time.sleep(60)

    log("=" * 70)
    log("DEPLOYMENT COMPLETE. SUMMARY:")
    for v_id, rec in records.items():
        log(f"  [{v_id}] {rec['slug']} | Ref: {rec.get('submission_ref')} | Score: {rec.get('public_score')}")
    log("=" * 70)


if __name__ == "__main__":
    main()
