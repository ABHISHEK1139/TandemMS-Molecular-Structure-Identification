"""Streamlined Monitor for CASMI 2026 Fleet Submissions (2026-11-05 UTC).

Monitors:
  - Submissions currently in scoring: v71, v74, v75
  - Kernels currently running on Tesla T4 GPUs: v72, v73
Dispatches submissions immediately upon kernel completion without downloading heavy files.
"""
from __future__ import annotations
import sys
import time
import json
from pathlib import Path
import datetime

sys.stdout.reconfigure(encoding="utf-8")
import kaggle

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "artifacts" / "validation" / "fleet_today_results.json"

fleet = {
    "v71": {
        "type": "submission",
        "ref": "58006864",
        "desc": "Apex SOTA v71: 0.480 Neural Ensemble + Unblocked Hedged Moves + Canonical Tautomer Dedup + Outsider Fill",
        "status": "PENDING",
        "score": None,
    },
    "v74": {
        "type": "submission",
        "ref": "58007026",
        "desc": "Apex SOTA v74: LOTUS NP-Augmented Prior + Sovereign Match Shield + In-Pool Canonical Tautomer Dedup",
        "status": "PENDING",
        "score": None,
    },
    "v75": {
        "type": "submission",
        "ref": "58007031",
        "desc": "Apex SOTA v75: Class-2/3 Conditional Weight Policy + Sovereign Match Shield + In-Pool Canonical Tautomer Dedup",
        "status": "PENDING",
        "score": None,
    },
    "v72": {
        "type": "kernel",
        "slug": "abhishek6545/casmi26-apex-v72-pure-v2-482",
        "desc": "Apex SOTA v72: Pure V2 Consensus Leader Order + Sovereign Match Shield (lib_max >= 0.90) + CUSTOM (0.25/0.75) Ranks 2-25",
        "status": "SUBMITTED",
        "sub_ref": 58007525,
        "score": None,
    },
    "v73": {
        "type": "kernel",
        "slug": "abhishek6545/casmi26-apex-v73-481-physical-merge",
        "desc": "Apex SOTA v73: Variant M Physical Leader Merge with Hedged Leader Pinning [p[0], v[0]] + Sovereign Match Shield (lib_max >= 0.90)",
        "status": "SUBMITTED",
        "sub_ref": 58007514,
        "score": None,
    },
}

def log(msg: str) -> None:
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{now}] {msg}", flush=True)

def main():
    api = kaggle.KaggleApi()
    api.authenticate()
    log("=== Starting CASMI26 Today's Fleet Monitor (v71, v72, v73, v74, v75) ===")

    while True:
        all_done = True
        
        # 1. Check Submissions Status
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_dict = {str(s.ref): s for s in subs}
        except Exception as e:
            log(f"Warning: competition_submissions API glitch: {e}")
            time.sleep(15)
            continue

        for tag, item in fleet.items():
            if item["score"] is not None:
                continue
            all_done = False

            # Existing submissions or newly submitted kernels
            ref_to_check = item.get("ref") or item.get("sub_ref")
            if ref_to_check and str(ref_to_check) in sub_dict:
                sub_obj = sub_dict[str(ref_to_check)]
                s_stat = str(sub_obj.status)
                if "COMPLETE" in s_stat:
                    sc = float(sub_obj.public_score)
                    log(f"🎉🎉🎉 [{tag}] SCORED: {sc:.5f} (Ref: {ref_to_check}) 🎉🎉🎉")
                    item["status"] = "COMPLETE"
                    item["score"] = sc
                elif "ERROR" in s_stat:
                    log(f"❌ [{tag}] Submission failed: {sub_obj.error_description}")
                    item["status"] = "ERROR"
                    item["score"] = -1.0
                else:
                    item["status"] = "PENDING"

            # Kernel monitoring and automated submission dispatch
            elif item["type"] == "kernel" and item["sub_ref"] is None:
                slug = item["slug"]
                try:
                    k_stat = api.kernels_status(slug)
                    stat_str = str(getattr(k_stat, "status", "")).upper()
                except Exception as e:
                    log(f"[{tag}] kernels_status API glitch: {e}")
                    continue

                log(f"[{tag}] Kernel status: {stat_str}")
                if "COMPLETE" in stat_str:
                    log(f"--> [{tag}] Kernel completed on GPU! Dispatching submission via Kaggle API...")
                    try:
                        res = api.competition_submit_code(
                            file_name="submission.csv",
                            competition=COMPETITION,
                            kernel=slug,
                            kernel_version=2,  # Pushed version 2
                            message=item["desc"],
                        )
                        sub_ref = getattr(res, "ref", None)
                        log(f"--> [{tag}] Submitted successfully! Ref: {sub_ref}")
                        item["sub_ref"] = sub_ref
                        item["status"] = "SUBMITTED"
                    except Exception as e:
                        # Try without kernel_version or version 1 fallback
                        try:
                            res = api.competition_submit_code(
                                file_name="submission.csv",
                                competition=COMPETITION,
                                kernel=slug,
                                message=item["desc"],
                            )
                            sub_ref = getattr(res, "ref", None)
                            log(f"--> [{tag}] Submitted (fallback)! Ref: {sub_ref}")
                            item["sub_ref"] = sub_ref
                            item["status"] = "SUBMITTED"
                        except Exception as e2:
                            log(f"Error submitting {tag}: {e2}")
                elif "ERROR" in stat_str or "CANCEL" in stat_str:
                    log(f"❌ [{tag}] Kernel run failed: {stat_str}")
                    item["status"] = "FAILED"
                    item["score"] = -1.0

        # Save progress
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE.write_text(json.dumps(fleet, indent=2), encoding="utf-8")

        summary_str = " | ".join(f"{tag}: {item['status']}" + (f" ({item['score']:.4f})" if item['score'] is not None else "") for tag, item in fleet.items())
        log(f"Fleet Status: {summary_str}")

        if all_done:
            log("=== ALL FLEET SUBMISSIONS COMPLETE AND SCORED! ===")
            break

        time.sleep(30)

if __name__ == "__main__":
    main()
