"""Safe Deployment Orchestrator for FIXED v142 & v145 (Remaining 2/5 Nov 29 Quota).

CRITICAL SAFETY INVARIANT:
- Previously queued `abhishek6545/casmi26-sota-v142-spec2mol-np-full` (v1) and
  `abhishek6545/casmi26-sota-v143-spec2mol-tail-rescue` (v1) contain the unfixed
  `s2m_fp` dilution and outsider kit parity bug.
- This script NEVER submits v1 of v142 or v143!
- It waits for the old queued batch GPU sessions (`v142` v1 / `v143` v1) to drain,
  RE-PUSHES the fixed `kaggle_v142_kernel` (requiring version >= 2) and fixed
  `kaggle_v145_kernel` (fresh v1), submits ONLY those newly verified builds using
  the remaining 2/5 daily quota, and records all scores (including `v141` pending
  submissions `59117499`, `59117515`, `59117681`).
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261129_fixed.json"

OLD_WATCH_SLUGS = [
    "abhishek6545/casmi26-sota-v142-spec2mol-np-full",
    "abhishek6545/casmi26-sota-v143-spec2mol-tail-rescue",
]

TARGETS = [
    {
        "id": "v142_fixed",
        "slug": "abhishek6545/casmi26-sota-v142-spec2mol-np-full",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v142_kernel",
        "min_version": 2,  # MUST be >= 2 so old v1 is never submitted!
        "message": "Research SOTA v142-fixed: DreamsFP D2(dot+tan+dn) + FPA(dot+tan) + x1full + Spec2Mol-NP contrastive",
        "repushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "WAITING_FOR_GPU_SLOT",
    },
    {
        "id": "v145_fixed",
        "slug": "abhishek6545/casmi26-sota-v145-gold-spec2mol-apex",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v145_kernel",
        "min_version": 1,
        "message": "Research SOTA v145-fixed: Ozertuu Gold + calibrated DreamsFP D2 + Spec2Mol-NP contrastive + x1full",
        "repushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "WAITING_FOR_GPU_SLOT",
    },
]

V141_REFS = ["59117499", "59117515", "59117681"]


def log(msg: str):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{now} UTC] {msg}", flush=True)


def save_state(v141_scores: dict):
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "v141_submissions": v141_scores,
                "targets": TARGETS,
            },
            f,
            indent=2,
            default=str,
        )


def try_push(api: KaggleApi, item: dict) -> bool:
    k_dir = str(ROOT / item["dir"])
    log(f"Attempting push for {item['id']} from {k_dir}...")
    try:
        res = api.kernels_push(k_dir)
        log(f"Push response for {item['id']}: {res}")
        err = getattr(res, "error", None)
        kid = int(getattr(res, "kernelId", 0) or 0)
        if err or kid <= 0:
            log(f"Push not accepted for {item['id']}: {err}")
            return False
        ver = int(getattr(res, "versionNumber", None) or getattr(res, "version_number", None) or 0)
        if ver < item["min_version"]:
            log(f"WARNING: {item['id']} versionNumber={ver} < min_version={item['min_version']}! Refusing.")
            return False
        ref = str(getattr(res, "ref", "") or "")
        if ref.startswith("/code/"):
            item["slug"] = ref[len("/code/"):]
        item["kernel_version"] = ver
        item["repushed"] = True
        item["status"] = "RUNNING"
        return True
    except Exception as e:
        log(f"Push exception for {item['id']}: {e}")
        return False


def submit_target(api: KaggleApi, item: dict) -> bool:
    assert item["repushed"] and item["kernel_version"] >= item["min_version"], "Refusing un-repushed kernel!"
    log(f"Submitting {item['id']} ({item['slug']} v{item['kernel_version']})...")
    for attempt in range(3):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=item["slug"],
                kernel_version=item["kernel_version"],
                message=item["message"],
            )
            log(f"Submit response for {item['id']}: {res}")
            time.sleep(5)
            subs = api.competition_submissions(COMPETITION)
            for s in subs[:10]:
                if s.description == item["message"]:
                    item["submitted"] = True
                    item["sub_ref"] = str(s.ref)
                    item["status"] = str(s.status)
                    log(f"SUCCESS: Submitted {item['id']} -> Ref {s.ref}")
                    return True
            item["submitted"] = True
            item["status"] = "SUBMITTED_PENDING"
            return True
        except Exception as e:
            log(f"Submit attempt {attempt+1} failed for {item['id']}: {e}")
            time.sleep(15)
    return False


def main():
    api = KaggleApi()
    api.authenticate()
    log("Safe Fixed v142 & v145 Orchestrator started.")
    v141_scores = {r: {"status": "PENDING", "score": None} for r in V141_REFS}
    save_state(v141_scores)

    while True:
        # 1. Poll v141 + target submission scores
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {str(s.ref): s for s in subs[:25]}
            for r in V141_REFS:
                if r in sub_map:
                    s = sub_map[r]
                    sc = float(s.public_score) if (s.public_score is not None and str(s.public_score).strip()) else None
                    old = v141_scores[r].get("score")
                    v141_scores[r] = {"status": str(s.status), "score": sc}
                    if sc is not None and old != sc:
                        log(f"v141 Ref {r} SCORED: {sc}!")
            for item in TARGETS:
                if item["sub_ref"] and str(item["sub_ref"]) in sub_map:
                    s = sub_map[str(item["sub_ref"])]
                    item["status"] = str(s.status)
                    if s.public_score is not None and str(s.public_score).strip():
                        old = item["score"]
                        item["score"] = float(s.public_score)
                        if old != item["score"]:
                            log(f"{item['id']} (Ref {s.ref}) SCORED: {item['score']}!")
        except Exception as e:
            log(f"Submission poll error: {e}")

        # 2. Check active batch GPU count across old queued slugs & repushed targets
        active_gpus = 0
        for item in TARGETS:
            if item["repushed"] and not item["submitted"]:
                try:
                    st = api.kernels_status(item["slug"])
                    sv = str(getattr(st, "status", ""))
                    log(f"{item['id']} (v{item['kernel_version']}) status: {sv}")
                    if "RUNNING" in sv or "QUEUED" in sv:
                        active_gpus += 1
                    elif "COMPLETE" in sv:
                        submit_target(api, item)
                    elif any(err in sv for err in ("FAILED", "ERROR", "CANCEL")):
                        fm = str(getattr(st, "failure_message", ""))
                        log(f"{item['id']} FAILED: {fm}")
                        item["status"] = "FAILED"
                        item["failure_message"] = fm
                        item["submitted"] = True
                except Exception as e:
                    log(f"Status check error for {item['id']}: {e}")

        # Count any still-active old v1 builds so we know if a GPU slot is free
        repushed_slugs = {item["slug"] for item in TARGETS if item["repushed"]}
        for old_slug in OLD_WATCH_SLUGS:
            if old_slug in repushed_slugs:
                continue
            try:
                st = api.kernels_status(old_slug)
                sv = str(getattr(st, "status", ""))
                if "RUNNING" in sv or "QUEUED" in sv:
                    active_gpus += 1
                    log(f"Old unfixed {old_slug.split('/')[-1]} still occupying GPU slot: {sv}")
            except Exception:
                pass

        # 3. Push next fixed target whenever active_gpus < 2
        if active_gpus < 2:
            for item in TARGETS:
                if not item["repushed"]:
                    if try_push(api, item):
                        active_gpus += 1
                    if active_gpus >= 2:
                        break

        save_state(v141_scores)

        targets_done = all(
            item["submitted"] and (item["score"] is not None or "COMPLETE" in str(item["status"]) or "FAILED" in str(item["status"]))
            for item in TARGETS
        )
        if targets_done:
            log("Both fixed target submissions complete and scored!")
            break

        time.sleep(60)


if __name__ == "__main__":
    main()
