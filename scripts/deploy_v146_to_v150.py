"""Deploy, verify, and submit CASMI 2026 v146 - v150 controlled ablation suite (respecting GPU concurrency)."""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
OUT_PATH = ROOT / "artifacts" / "validation" / "v146_v150_submissions.json"

TARGETS = [
    {
        "id": "v146",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v146_kernel",
        "slug": "abhishek6545/casmi26-sota-v146-vt-d2-s2m-isolated",
        "message": "CASMI26 SOTA v146: Isolated VT upgrade (scale-locked D2 + v2/x1 + 0.20 Spec2MolNP ct; Main v1+v80 & PC untouched)",
        "pushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v147",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v147_kernel",
        "slug": "abhishek6545/casmi26-sota-v147-main-contrastive-only",
        "message": "CASMI26 SOTA v147: Isolated Main pure-contrastive (0.55 v1+v80 + 0.25 x1full + 0.20 Spec2MolNP ct; zero D2/FPA; PC & VT untouched)",
        "pushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v148",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v148_kernel",
        "slug": "abhishek6545/casmi26-sota-v148-main-contrastive-d2cal",
        "message": "CASMI26 SOTA v148: Isolated Main contrastive + calibrated D2 (0.50 v1+v80 + 0.20 x1 + 0.15 s2m_ct + 0.10 D2_tan + 0.10 D2_cos; PC & VT untouched)",
        "pushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v149",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v149_kernel",
        "slug": "abhishek6545/casmi26-sota-v149-pc-scalelocked-d2",
        "message": "CASMI26 SOTA v149: Isolated scale-locked PubChem DreamsFP D2 (drop_fold0=False, cal_factor=0.91; Main & VT untouched)",
        "pushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v150",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v150_kernel",
        "slug": "abhishek6545/casmi26-sota-v150-clean-synergy-s2m-d2",
        "message": "CASMI26 SOTA v150: Clean synergy (v146 VT + v148 Main contrastive/D2Cal + v149 scale-locked PC on 0.509 base)",
        "pushed": False,
        "kernel_version": None,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
]


def log(msg: str):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{now} UTC] {msg}", flush=True)


def save_state():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "targets": TARGETS}, indent=2, default=str), encoding="utf-8")


def wait_dataset_ready(api: KaggleApi, dataset: str = "abhishek6545/casmi26-spec2mol-np", timeout_s: int = 300):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = str(api.dataset_status(dataset)).lower()
        log(f"Dataset {dataset} status={st}")
        if "ready" in st:
            return
        if "error" in st:
            raise RuntimeError(f"Dataset error: {st}")
        time.sleep(10)
    raise TimeoutError(f"Timed out waiting for dataset {dataset}")


def try_push(api: KaggleApi, item: dict) -> bool:
    k_dir = str(ROOT / item["dir"])
    try:
        res = api.kernels_push(k_dir)
        err = getattr(res, "error", None)
        kid = int(getattr(res, "kernelId", 0) or 0)
        if err or kid <= 0:
            log(f"Push deferred for {item['id']}: {err}")
            return False
        ver = int(getattr(res, "versionNumber", None) or getattr(res, "version_number", None) or 0)
        ref = str(getattr(res, "ref", "") or "")
        if ref.startswith("/code/"):
            item["slug"] = ref[len("/code/"):]
        item["kernel_version"] = ver
        item["pushed"] = True
        item["status"] = "RUNNING"
        log(f"Pushed {item['id']} -> {item['slug']} v{ver}")
        save_state()
        return True
    except Exception as exc:
        log(f"Push exception for {item['id']}: {exc}")
        return False


def submit_item(api: KaggleApi, item: dict):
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
            item["submitted"] = True
            item["sub_ref"] = str(getattr(res, "ref", res))
            item["status"] = "SUBMITTED"
            log(f"Submitted {item['id']}: ref={item['sub_ref']}")
            save_state()
            return
        except Exception as exc:
            log(f"Submit attempt {attempt+1} failed for {item['id']}: {exc}")
            time.sleep(15)


def main():
    api = KaggleApi()
    api.authenticate()
    wait_dataset_ready(api)

    t0 = time.time()
    while time.time() - t0 < 10800:  # up to 3h max for all commits + submissions
        # 1. Poll running pushed kernels
        running = [it for it in TARGETS if it["pushed"] and not it["submitted"] and it["status"] == "RUNNING"]
        for it in running:
            st = api.kernels_status(it["slug"])
            s_str = str(getattr(st, "status", st)).upper()
            if "COMPLETE" in s_str:
                it["status"] = "COMPLETE"
                log(f"Commit COMPLETE: {it['id']} ({it['slug']} v{it['kernel_version']})")
                save_state()
                submit_item(api, it)
            elif "ERROR" in s_str or "CANCEL" in s_str:
                it["status"] = f"FAILED: {s_str} {getattr(st, 'failureMessage', '')}"
                log(f"Commit FAILED: {it['status']}")
                save_state()

        # 2. Push queued kernels while active running < 2
        running_now = sum(1 for it in TARGETS if it["pushed"] and it["status"] == "RUNNING")
        for it in TARGETS:
            if not it["pushed"] and running_now < 2:
                if try_push(api, it):
                    running_now += 1
                else:
                    break

        # 3. Check if all pushed+complete/failed and submitted
        if all((it["submitted"] or str(it["status"]).startswith("FAILED")) for it in TARGETS):
            break
        time.sleep(25)

    # 4. Also poll leaderboard scoring up to 90 min so final JSON records scores if complete
    log("All 5 commits processed; polling leaderboard scores...")
    while time.time() - t0 < 10800:
        subs = api.competition_submissions(COMPETITION)
        by_desc = {}
        for s in subs[:25]:
            desc = str(getattr(s, "description", "") or "")
            for it in TARGETS:
                if it["id"] in desc and it["message"][:35] in desc and it["id"] not in by_desc:
                    by_desc[it["id"]] = s
        pending_scores = []
        for it in TARGETS:
            if it["submitted"]:
                s = by_desc.get(it["id"])
                if s is not None:
                    it["sub_ref"] = str(getattr(s, "ref", it["sub_ref"]))
                    st_name = str(getattr(s, "status", ""))
                    ps = getattr(s, "publicScore", None)
                    it["lb_status"] = st_name
                    it["score"] = float(ps) if ps not in (None, "", "None") else None
                    if "COMPLETE" not in st_name.upper() and "ERROR" not in st_name.upper():
                        pending_scores.append(it["id"])
                else:
                    pending_scores.append(it["id"])
        save_state()
        log("LB poll: " + ", ".join(f"{it['id']}={it.get('score') or it.get('lb_status') or it['status']}" for it in TARGETS))
        if not pending_scores:
            break
        time.sleep(60)

    log("Finished deploy_v146_to_v150.")


if __name__ == "__main__":
    main()
