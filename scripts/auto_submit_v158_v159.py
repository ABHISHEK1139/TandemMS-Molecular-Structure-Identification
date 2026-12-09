"""Auto-submit v158/v159 the moment their commit runs finish.

Idempotent: each kernel version is submitted at most once, tracked in a JSON
state file. Never submits a kernel whose status is ERROR/CANCEL.

Rationale: a code-competition submission needs the kernel to have produced
submission.csv first. Polling by hand burned quota last time (the submitter had
already fired while the machine slept and the state file looked stale), so this
script is the single owner of the submit action.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
STATE = os.path.join("artifacts", "validation", "v158_v159_submit_status.json")

JOBS = [
    ("abhishek6545/casmi26-v158-strat-prean2",
     "v158: STRAT weak-group revert to pre-AN2 snapshot (keep formula-consensus overlay, drop AN2+ICE/GL)"),
    ("abhishek6545/casmi26-v159-strat-preicegl2",
     "v159: STRAT weak-group revert to pre-ICE/GL snapshot (keep overlay+AN2, drop ICE/GL)"),
]

POLL_SECONDS = 180
MAX_HOURS = 10.0


def load_state() -> dict:
    if os.path.isfile(STATE):
        try:
            return json.load(open(STATE, encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump(state, open(tmp, "w", encoding="utf-8"), indent=2)
    os.replace(tmp, STATE)


def status_of(api: KaggleApi, kernel: str) -> str:
    try:
        s = api.kernels_status(kernel)
        raw = getattr(s, "status", s)
        return str(raw).split(".")[-1].upper()
    except Exception as exc:  # transient API/network errors must not kill the loop
        return f"UNKNOWN({type(exc).__name__})"


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    state = load_state()
    for kernel, msg in JOBS:
        state.setdefault(kernel, {"submitted": False, "ref": None, "message": msg})
    save_state(state)

    deadline = time.time() + MAX_HOURS * 3600
    while time.time() < deadline:
        pending = []
        for kernel, msg in JOBS:
            rec = state[kernel]
            if rec.get("submitted"):
                continue
            st = status_of(api, kernel)
            rec["status"] = st
            rec["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if st == "COMPLETE":
                try:
                    api.competition_submit_code(
                        file_name="submission.csv",
                        message=msg[:255],
                        competition=COMP,
                        kernel=kernel,
                        kernel_version=1,
                    )
                    rec["submitted"] = True
                    rec["submitted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    print(f"[submit] OK {kernel}", flush=True)
                except Exception as exc:
                    rec["last_error"] = f"{type(exc).__name__}: {exc}"
                    print(f"[submit] FAIL {kernel}: {exc}", flush=True)
                    pending.append(kernel)
            elif st in {"ERROR", "CANCEL_ACKNOWLEDGED", "CANCELREQUESTED"}:
                rec["terminal_failure"] = True
                print(f"[submit] skip {kernel}: status {st}", flush=True)
            else:
                pending.append(kernel)
        save_state(state)
        if not pending:
            print("[submit] all jobs resolved", flush=True)
            return
        print(f"[submit] {datetime.now(timezone.utc):%H:%M:%S} waiting on {len(pending)}: "
              f"{[p.split('/')[-1] for p in pending]}", flush=True)
        time.sleep(POLL_SECONDS)
    print("[submit] deadline reached", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
