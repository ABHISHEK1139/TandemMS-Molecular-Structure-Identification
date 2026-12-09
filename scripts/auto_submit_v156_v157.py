"""Auto-submit v156/v157 the moment each kernel version completes.

Polls Kaggle kernel status; on COMPLETE submits that kernel version to the
competition and records the submission ref. On ERROR/CANCEL it records the
failure and moves on. Idempotent: never submits the same kernel twice.
"""
import json
import os
import time
import datetime

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
STATE = os.path.join("artifacts", "validation", "v156_v157_submit_status.json")
TARGETS = [
    ("v156", "abhishek6545/casmi26-v156-frontier-0-524-replay", 1,
     "v156: public-frontier 0.524 replay (V66AG base + formula-consensus overlay + AN2 + guarded ICE+GL + STRAT)"),
    ("v157", "abhishek6545/casmi26-v157-frontier-530-fclc-sdr", 1,
     "v157: frontier 0.530 superset (+ NLC + C1 + FCLC + SDR) on the 0.524 lineage"),
]
TERMINAL_OK = {"COMPLETE"}
TERMINAL_BAD = {"ERROR", "CANCEL"}


def load():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as fh:
            return json.load(fh)
    return {"started": datetime.datetime.utcnow().isoformat() + "Z", "kernels": {}}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2)


def main():
    api = KaggleApi()
    api.authenticate()
    st = load()
    pending = {k: (slug, ver, msg) for k, slug, ver, msg in TARGETS}

    for _ in range(120):  # up to ~4h at 120s
        for key in list(pending):
            slug, ver, msg = pending[key]
            rec = st["kernels"].setdefault(key, {"slug": slug, "version": ver})
            if rec.get("submitted"):
                pending.pop(key, None)
                continue
            try:
                s = api.kernels_status(slug)
                status = str(getattr(s, "status", s)).split(".")[-1]
            except Exception as exc:  # transient API hiccup
                rec["last_error"] = f"{type(exc).__name__}: {exc}"
                continue

            rec["last_status"] = status
            rec["checked"] = datetime.datetime.utcnow().isoformat() + "Z"
            save(st)

            if status in TERMINAL_BAD:
                rec["failed"] = True
                pending.pop(key, None)
                continue
            if status not in TERMINAL_OK:
                continue

            try:
                api.competition_submit_code(
                    file_name="submission.csv",
                    message=msg,
                    competition=COMP,
                    kernel=slug,
                    kernel_version=ver,
                )
                rec["submitted"] = True
                rec["submitted_at"] = datetime.datetime.utcnow().isoformat() + "Z"
                print(f"[{key}] submitted {slug} v{ver}", flush=True)
            except Exception as exc:
                rec["submit_error"] = f"{type(exc).__name__}: {exc}"
                print(f"[{key}] submit failed: {exc}", flush=True)
            save(st)
            pending.pop(key, None)

        if not pending:
            break
        time.sleep(120)

    st["finished"] = datetime.datetime.utcnow().isoformat() + "Z"
    st["still_pending"] = list(pending)
    save(st)
    print("done", json.dumps(st, indent=2), flush=True)


if __name__ == "__main__":
    main()
