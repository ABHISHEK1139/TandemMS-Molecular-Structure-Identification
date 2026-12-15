"""Deploy, monitor, verify, and submit CASMI 2026 Apex Frontier Kernels v72–v75 to Kaggle.

Manages all 4 frontier submissions with:
  - GPU batch quota handling and throttling.
  - Offline execution monitoring.
  - Output verification (submission.csv 400 rows, 1-25 valid SMILES).
  - Kaggle competition code submission dispatch via API.
  - Tracking of submission ref IDs and scores.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import kaggle
import pandas as pd

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = ROOT / "artifacts" / "validation" / "v72_v75_deployment.log"
STATUS_FILE = ROOT / "artifacts" / "validation" / "v72_v75_submission_status.json"

TARGETS = [
    {
        "version": "v72",
        "slug": "abhishek6545/casmi26-apex-v72-pure-v2-482",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v72_kernel"),
        "message": "Apex SOTA v72: Pure V2 Consensus Leader Order + Sovereign Match Shield (lib_max >= 0.90) + CUSTOM (0.25/0.75) Ranks 2-25",
    },
    {
        "version": "v73",
        "slug": "abhishek6545/casmi26-apex-v73-481-physical-merge",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v73_kernel"),
        "message": "Apex SOTA v73: Variant M Physical Leader Merge with Hedged Leader Pinning [p[0], v[0]] + Sovereign Match Shield (lib_max >= 0.90)",
    },
    {
        "version": "v74",
        "slug": "abhishek6545/casmi26-apex-v74-np-library-conditional",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v74_kernel"),
        "message": "Apex SOTA v74: LOTUS NP-Augmented Prior + Sovereign Match Shield (lib_max >= 0.90) + In-Pool Canonical Tautomer Dedup",
    },
    {
        "version": "v75",
        "slug": "abhishek6545/casmi26-apex-v75-class3-conditional",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v75_kernel"),
        "message": "Apex SOTA v75: Class-2/3 Conditional Weight Policy + Sovereign Match Shield (lib_max >= 0.90) + In-Pool Canonical Tautomer Dedup",
    },
]


def log(msg: str) -> None:
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{now_str}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def verify_submission_file(csv_path: str) -> bool:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Submission file {csv_path} does not exist.")
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Invalid columns: {list(df.columns)}")
    if len(df) != 400:
        raise ValueError(f"Row count mismatch: {len(df)}, expected 400")
    if not df["molecule_id"].is_unique:
        raise ValueError("Duplicate molecule_ids")
    for idx, row in df.iterrows():
        s_val = row["smiles"]
        if not s_val or len(s_val.strip()) == 0:
            raise ValueError(f"Empty smiles at row {idx}")
        smis = s_val.split(";")
        if not (1 <= len(smis) <= 25):
            raise ValueError(f"Row {idx} has {len(smis)} SMILES (must be 1-25)")
        if len(set(smis)) != len(smis):
            raise ValueError(f"Row {idx} has duplicate SMILES")
    log(f"Verification PASSED for {csv_path}: 400 rows, valid format.")
    return True


def try_push_kernel(k_dir: str, slug: str) -> tuple[bool, bool, str]:
    cmd = [sys.executable, "-m", "kaggle", "kernels", "push", "-p", k_dir]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        low = out.lower()
        if "successfully" in low or "kernel version has been created" in low:
            return True, False, out
        if "maximum batch gpu session count" in low or "rate limit" in low:
            return False, True, out
        return False, False, out
    except Exception as exc:
        return False, False, str(exc)


def get_kernel_status(api: kaggle.KaggleApi, slug: str) -> tuple[str, str]:
    try:
        k_stat = api.kernels_status(slug)
        status_str = str(getattr(k_stat, "status", "")).upper()
        failure_msg = str(getattr(k_stat, "failureMessage", "") or getattr(k_stat, "failure_message", "") or "")
        if status_str and status_str != "UNKNOWN":
            return status_str, failure_msg
    except Exception:
        pass
    try:
        cmd = [sys.executable, "-m", "kaggle", "kernels", "status", slug]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        out = (proc.stdout + " " + proc.stderr).upper()
        if "COMPLETE" in out:
            return "COMPLETE", ""
        if "RUNNING" in out or "QUEUED" in out:
            return "RUNNING", ""
        if "ERROR" in out or "FAIL" in out:
            return "ERROR", proc.stdout + " " + proc.stderr
        return out.strip(), ""
    except Exception as exc2:
        return "UNKNOWN", str(exc2)


def download_output_with_retry(api: kaggle.KaggleApi, slug: str, out_dir: str, max_attempts: int = 5) -> bool:
    os.makedirs(out_dir, exist_ok=True)
    for attempt in range(max_attempts):
        try:
            log(f"Downloading output for {slug} to {out_dir} (attempt {attempt+1}/{max_attempts})...")
            api.kernels_output(slug, path=out_dir)
            sub_file = os.path.join(out_dir, "submission.csv")
            if os.path.isfile(sub_file) and os.path.getsize(sub_file) > 1000:
                log(f"Successfully downloaded output via API: {sub_file} ({os.path.getsize(sub_file)} bytes)")
                return True
        except Exception as exc:
            log(f"API output download exception: {exc}")
        time.sleep(10)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy, monitor, verify, and submit v72–v75.")
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--push-only", action="store_true")
    args = parser.parse_args()

    api = kaggle.KaggleApi()
    api.authenticate()

    log("=" * 80)
    log("CASMI 2026: APEX SOTA FRONTIER FLEET DEPLOYMENT (v72–v75)")
    log("=" * 80)

    state: dict[str, dict] = {}
    for t in TARGETS:
        ver = t["version"]
        slug = t["slug"]
        init_status = "UNPUSHED"
        if not args.skip_push:
            try:
                k_stat, _ = get_kernel_status(api, slug)
                if "RUNNING" in k_stat or "QUEUED" in k_stat:
                    init_status = "RUNNING"
                elif "COMPLETE" in k_stat:
                    init_status = "RUNNING"  # Will trigger download & submit in Stage B
            except Exception:
                pass
        else:
            init_status = "RUNNING"

        log(f"Initial state for {ver} ({slug}): {init_status}")
        state[ver] = {
            "status": init_status,
            "slug": slug,
            "push_attempts": 1 if init_status == "RUNNING" else 0,
            "pushed_at": datetime.datetime.now(datetime.timezone.utc).isoformat() if init_status == "RUNNING" else None,
            "completed_at": None,
            "submission_ref": None,
            "public_score": None,
            "error": None,
            "note": "Detected running" if init_status == "RUNNING" else "",
        }

    # If push-only requested, push eligible targets and exit
    if args.push_only:
        log("Executing PUSH ONLY for v72–v75...")
        for t in TARGETS:
            ver = t["version"]
            log(f"Pushing {ver} ({t['slug']})...")
            ok, rate_limited, out_msg = try_push_kernel(t["dir"], t["slug"])
            log(f"  Result: ok={ok}, rate_limited={rate_limited}, msg={out_msg}")
            state[ver]["pushed"] = ok
            state[ver]["note"] = out_msg
        STATUS_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return

    # Main deployment and submission loop
    cycle = 0
    while True:
        cycle += 1
        all_terminal = True
        for t in TARGETS:
            ver = t["version"]
            st = state[ver]["status"]
            if st not in ("SCORED", "SUBMITTED", "FAILED"):
                all_terminal = False

        if all_terminal:
            log(">>> ALL TARGETS HAVE REACHED A TERMINAL OR DISPATCHED STATE! <<<")
            break

        # Stage A: Push UNPUSHED kernels (respecting Kaggle GPU batch slot limit)
        for t in TARGETS:
            ver = t["version"]
            if state[ver]["status"] == "UNPUSHED":
                log(f"Attempting push for {ver} ({t['slug']})...")
                state[ver]["push_attempts"] += 1
                ok, rate_limited, out_msg = try_push_kernel(t["dir"], t["slug"])
                if ok:
                    log(f">>> {ver} PUSHED SUCCESSFULLY! Output: {out_msg}")
                    state[ver]["status"] = "RUNNING"
                    state[ver]["pushed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    state[ver]["note"] = "Kernel pushed and running on GPU"
                elif rate_limited:
                    log(f"{ver} push hit GPU batch limit: {out_msg}. Waiting for available slot...")
                    state[ver]["note"] = "Queued: Waiting for GPU slot"
                else:
                    log(f"{ver} push error: {out_msg}")
                    state[ver]["note"] = f"Push error: {out_msg[:60]}"

        # Stage B: Monitor RUNNING kernels
        for t in TARGETS:
            ver = t["version"]
            if state[ver]["status"] == "RUNNING":
                slug = t["slug"]
                k_status, failure_msg = get_kernel_status(api, slug)
                log(f"[{ver}] Kernel Status: {k_status}")

                if "COMPLETE" in k_status:
                    log(f"[{ver}] Kernel completed on GPU! Verifying output and submitting...")
                    state[ver]["status"] = "VERIFYING"
                    state[ver]["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

                    out_dir = str(ROOT / "artifacts" / f"kernel_out_{ver}")
                    dl_ok = download_output_with_retry(api, slug, out_dir)
                    sub_file = os.path.join(out_dir, "submission.csv")

                    if dl_ok and os.path.isfile(sub_file):
                        try:
                            verify_submission_file(sub_file)
                        except Exception as e:
                            log(f"[{ver}] Output verification FAILED: {e}")
                            state[ver]["status"] = "FAILED"
                            state[ver]["error"] = f"Verification failed: {e}"
                            continue
                    else:
                        log(f"[{ver}] Output download failed or submission.csv missing.")
                        state[ver]["status"] = "FAILED"
                        state[ver]["error"] = "Output download failed"
                        continue

                    # Dispatch to competition
                    log(f"[{ver}] Submitting to competition: {COMPETITION}...")
                    sub_dispatched = False
                    for attempt in range(5):
                        try:
                            sub_res = api.competition_submit_code(
                                file_name="submission.csv",
                                competition=COMPETITION,
                                kernel=slug,
                                kernel_version=1,
                                message=t["message"],
                            )
                            sub_ref = getattr(sub_res, "ref", None)
                            log(f"[{ver}] Submitted successfully! Ref: {sub_ref}")
                            state[ver]["submission_ref"] = sub_ref
                            state[ver]["status"] = "SUBMITTED"
                            sub_dispatched = True
                            break
                        except Exception as e:
                            log(f"[{ver}] Submit attempt {attempt+1} failed: {e}")
                            time.sleep(15)

                    if not sub_dispatched:
                        state[ver]["status"] = "FAILED"
                        state[ver]["error"] = "Submission dispatch failed"

                elif "ERROR" in k_status or "CANCEL" in k_status:
                    log(f"[{ver}] Kernel failed with status: {k_status}, error: {failure_msg}")
                    state[ver]["status"] = "FAILED"
                    state[ver]["error"] = failure_msg

        # Stage C: Check SUBMITTED scoring
        for t in TARGETS:
            ver = t["version"]
            if state[ver]["status"] == "SUBMITTED" and state[ver]["public_score"] is None:
                sub_ref = state[ver]["submission_ref"]
                if sub_ref:
                    try:
                        subs = api.competition_submissions(COMPETITION)
                        for s in subs:
                            if str(s.ref) == str(sub_ref):
                                s_status = str(s.status)
                                log(f"[{ver}] Submission ref {sub_ref} status: {s_status}")
                                if "COMPLETE" in s_status:
                                    score = float(s.public_score)
                                    log(f"🎉🎉🎉 [{ver}] SCORED: {score:.5f} (Ref: {sub_ref}) 🎉🎉🎉")
                                    state[ver]["public_score"] = score
                                    state[ver]["status"] = "SCORED"
                                elif "ERROR" in s_status:
                                    log(f"❌ [{ver}] Submission error: {s.error_description}")
                                    state[ver]["status"] = "FAILED"
                                    state[ver]["error"] = s.error_description
                                break
                    except Exception as e:
                        log(f"[{ver}] Checking submission status exception: {e}")

        STATUS_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
