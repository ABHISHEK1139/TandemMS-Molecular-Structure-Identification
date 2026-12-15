"""Autonomous Orchestrator for CASMI 2026 Apex SOTA v117 to v120 Deployments."""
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
RESULTS_FILE = ROOT / "artifacts" / "validation" / "v117_to_v120_results.json"

VARIATIONS = [
    {
        "id": "v117",
        "name": "Apex SOTA v117 MEGx Secondary Metabolite Prior",
        "slug": "abhishek6545/casmi26-apex-sota-v117-megx-natural-product-prior",
        "dir": str(ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v117_kernel"),
        "message": "Apex SOTA v117: MEGx Secondary Metabolite Prior (analyticon_megx.parquet beta=5.0 + Sovereign Shield + N-1c Network)",
    },
    {
        "id": "v118",
        "name": "Apex SOTA v118 RR3 Isomer Graph Transformer",
        "slug": "abhishek6545/casmi26-apex-sota-v118-rr3-isomer-transformer",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v118_kernel"),
        "message": "Apex SOTA v118: RR3 Graph-Transformer Isomer Reranker (casmi26-rr-v3 + training-structure correction + Sovereign Shield)",
    },
    {
        "id": "v119",
        "name": "Apex SOTA v119 FRIGID Class-3 De-Novo Generation",
        "slug": "abhishek6545/casmi26-apex-sota-v119-frigid-denovo-class3",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v119_kernel"),
        "message": "Apex SOTA v119: FRIGID De-Novo Class-3 Engine (E1 predicted fingerprints, Rank-2 hedge for lib_max<0.90)",
    },
    {
        "id": "v120",
        "name": "Apex SOTA v120 Grand Frontier Apex",
        "slug": "abhishek6545/casmi26-apex-sota-v120-grand-frontier-apex",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v120_kernel"),
        "message": "Apex SOTA v120: Grand Frontier Apex (MEGx NP Prior + FRIGID De-Novo Rank-2 Hedge + Sovereign Shield + N-1c Network)",
    },
]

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

def submit_kernel_to_competition(api: KaggleApi, kernel_slug: str, message: str, version: int | None = None):
    log(f"Dispatching competition submission: {kernel_slug} (version {version or 'latest'}) -> {COMPETITION}")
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

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        records = {}

    for var in VARIATIONS:
        v_id = var["id"]
        if v_id not in records:
            records[v_id] = {
                "id": v_id,
                "name": var["name"],
                "slug": var["slug"],
                "message": var["message"],
                "kernel_status": "QUEUED",
                "submission_ref": None,
                "submission_status": None,
                "public_score": None,
                "submission_date": None,
            }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    running: dict[str, dict] = {}
    queue: list[dict] = []

    for var in VARIATIONS:
        v_id = var["id"]
        rec = records[v_id]
        if rec.get("submission_ref"):
            log(f"[{v_id}] Already submitted as Ref {rec['submission_ref']}.")
            continue
        queue.append(var)

    log(f"Initial state: Queue={[q['id'] for q in queue]}, Running={list(running.keys())}")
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
                        version=None,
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

        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if queue or running:
            time.sleep(25)

    log("=" * 70)
    log("All kernels dispatched. Monitoring public LB scoring...")
    log("=" * 70)

    score_start = time.time()
    while time.time() - score_start < 28800:  # 8 hours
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

        if all_scored and valid_count == 4:
            log("ALL 4 SUBMISSIONS HAVE SCORED ON LEADERBOARD!")
            break

        time.sleep(60)

    log("=" * 70)
    log("DEPLOYMENT COMPLETE. SUMMARY:")
    for v_id, rec in records.items():
        log(f"  [{v_id}] {rec['slug']} | Ref: {rec.get('submission_ref')} | Score: {rec.get('public_score')}")
    log("=" * 70)

if __name__ == "__main__":
    main()
