"""Exact frozen preparation replay, compare-only outputs, additive metadata JSON recovery."""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import Executor
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/"scripts/experiment_mist2026_sparse_prepare_corrected.py").is_file())
sys.path.insert(0,str(ROOT/"scripts"))
import experiment_mist2026_sparse_prepare_corrected as original
OUT=original.OUT
FROZEN_SHA="891d2bf85aa8202b0943b6035b092429144f74c56cd3ee112e9439d971ddd863"
PARTIAL_SHA="6da16ec43a3b1b77bd875bf0c8fd7ddfcbfe8142c2900696a4d991dbe640694e"
OUTPUTS=("representations.json","subformulae.json","identities.json","features.npz","candidate_fingerprints.npz","exclusions.json","proposals.json","executed_prepare.py")


def replay(workers):
    if (OUT/"prepared_complete.json").exists() or (OUT/"preparation_recovery.json").exists():
        raise FileExistsError("Recovery is exclusive")
    target=(OUT/"prepared.json").resolve()
    if target != (ROOT/"artifacts/mist2026_sparse_finetune_20261212/corrected_preparation/prepared.json").resolve():
        raise RuntimeError("Unexpected canonical recovery target")
    source=Path(original.__file__)
    if original.sha(source)!=FROZEN_SHA or original.sha(OUT/"executed_prepare.py")!=FROZEN_SHA or original.sha(OUT/"prepared.json")!=PARTIAL_SHA:
        raise RuntimeError("Frozen source/snapshot/partial changed")
    con=original.load(OUT/"contract.json")
    for rel,value in con["hashes"].items():
        if original.sha(ROOT/rel)!=value:raise RuntimeError(f"Frozen source binding changed: {rel}")
    before={name:original.sha(OUT/name) for name in OUTPUTS}
    before["contract.json"]=original.sha(OUT/"contract.json")
    before["prepared.json"]=original.sha(OUT/"prepared.json")
    cache=original.load(OUT/"identities.json")
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="prepare")
    body=ast.get_source_segment(source.read_text(),node)
    changes=[('    if OUT.exists():\n        raise FileExistsError(f"Exclusive output directory already exists: {OUT}")','    if not OUT.is_dir():\n        raise FileNotFoundError(OUT)'),('    OUT.mkdir(parents=True, exist_ok=False)','    assert OUT.is_dir()'),('    with (OUT / "executed_prepare.py").open("xb") as snapshot:\n        snapshot.write(Path(__file__).read_bytes())','    assert sha(OUT / "executed_prepare.py") == FROZEN_SHA')]
    for a,b in changes:
        if body.count(a)!=1:raise RuntimeError("Unexpected preparation source envelope")
        body=body.replace(a,b)
    calls=[];verified_json=[];verified_npz=[];replaced=[];final={}
    class CachedExecutor:
        def __init__(self,max_workers):pass
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def map(self,function,iterable,chunksize=1):
            if function is not original.canonical:raise RuntimeError("Only identity calls may use frozen cache")
            for literal in iterable:
                if literal not in cache:raise RuntimeError(f"Identity missing from complete frozen cache: {literal}")
                calls.append(literal)
                yield literal,cache[literal]
    class CompareNumpy:
        def __getattr__(self,name):return getattr(np,name)
        def savez_compressed(self,path,**arrays):
            filename=Path(path).name
            if filename not in ("features.npz","candidate_fingerprints.npz"):raise RuntimeError("Unexpected NPZ write")
            with np.load(path,allow_pickle=False) as stored:
                if set(stored.files)!=set(arrays):raise RuntimeError("Recovered NPZ keys changed")
                for key,value in arrays.items():
                    if stored[key].shape!=value.shape or stored[key].dtype!=value.dtype:raise RuntimeError("Recovered NPZ schema changed")
                    np.testing.assert_array_equal(stored[key],value,err_msg=f"Recovered NPZ changed: {filename}/{key}")
            verified_npz.append(filename)
    def reject_nonfinite(value,path=""):
        if isinstance(value,dict):
            for k,v in value.items():
                if isinstance(k,(float,np.floating)) and not math.isfinite(k):raise RuntimeError(f"Unexpected nonfinite dictionary key at {path}")
                reject_nonfinite(v,f"{path}/{k}")
        elif isinstance(value,(list,tuple)):
            for i,v in enumerate(value):reject_nonfinite(v,f"{path}/{i}")
        elif isinstance(value,(float,np.floating)) and not math.isfinite(value):
            raise RuntimeError(f"Unexpected nonfinite value at {path}")
    def compare_save(path,value):
        filename=Path(path).name
        if filename=="contract.json":
            old=original.load(path)
            expected=dict(value)
            expected["created_utc"]=old["created_utc"]
            if old!=expected:raise RuntimeError("Replayed contract changed")
            verified_json.append(filename);return
        if filename=="prepared.json":
            for i,row in enumerate(value["rows"]):
                instrument=row.get("instrument_type")
                if isinstance(instrument,(float,np.floating)) and not math.isfinite(instrument):
                    if not math.isnan(instrument):raise RuntimeError("Infinite instrument metadata is unexpected")
                    _,_,_,_,chem=original.imports()
                    saved=np.load(OUT/"features.npz",allow_pickle=False)["instruments"][i]
                    if not chem.get_instr_idx(instrument)==chem.get_instr_idx(None)==int(saved)==4:
                        raise RuntimeError("Instrument null correction changes model index")
                    replaced.append({"positive_row":i,"source_absolute_row":row["source_absolute_row"],"key":row["key"],"field":"instrument_type","source_type":"float NaN","replacement":None,"unchanged_model_instrument_index":int(saved)})
                    row["instrument_type"]=None
            # Auxiliary instrument histogram must use an explicit JSON-string missing key.
            from collections import Counter
            _,_,_,_,chem=original.imports()
            old_by_index=Counter()
            for raw,count in value["instrument_counts"].items():
                old_by_index[chem.get_instr_idx(raw)]+=count
            normalized=Counter("unknown" if r["instrument_type"] is None else r["instrument_type"] for r in value["rows"])
            new_by_index=Counter()
            for label,count in normalized.items():new_by_index[chem.get_instr_idx(label)]+=count
            with np.load(OUT/"features.npz",allow_pickle=False) as stored:
                saved_by_index=Counter(map(int,stored["instruments"]))
            if sum(normalized.values())!=4096 or old_by_index!=new_by_index or old_by_index!=saved_by_index:
                raise RuntimeError("Instrument histogram model-index counts changed")
            value["instrument_counts"]=dict(normalized)
            reject_nonfinite(value)
            final.update(value);return
        if filename not in OUTPUTS or filename.endswith(".npz"):
            raise RuntimeError(f"Unexpected replay output: {filename}")
        reject_nonfinite(value)
        if original.load(path)!=value:raise RuntimeError(f"Completed JSON changed: {filename}")
        verified_json.append(filename)
    namespace=vars(original).copy()
    namespace.update(ProcessPoolExecutor=CachedExecutor,np=CompareNumpy(),save=compare_save,FROZEN_SHA=FROZEN_SHA)
    exec(compile(body,str(source)+"::compare_only_replay","exec"),namespace)
    started=time.monotonic();namespace["prepare"](workers)
    if set(verified_npz)!={"features.npz","candidate_fingerprints.npz"} or set(verified_json)!={"contract.json","representations.json","subformulae.json","identities.json","exclusions.json","proposals.json"}:
        raise RuntimeError("Incomplete output comparison proof")
    if len(final.get("rows",[]))!=4096 or not replaced:raise RuntimeError("Unexpected recovered cohort")
    for name,value in before.items():
        if original.sha(OUT/name)!=value:raise RuntimeError(f"Immutable completed output changed: {name}")
    serialized=json.dumps(final,indent=2,allow_nan=False)+"\n"
    # Root-authorized replacement of this exact partial file only, after preservation.
    preserved=OUT/"prepared_failed_serialization.json"
    with preserved.open("xb") as f:f.write(target.read_bytes())
    if original.sha(preserved)!=PARTIAL_SHA or original.sha(target)!=PARTIAL_SHA:
        raise RuntimeError("Partial manifest preservation failed")
    failure={"status":"FAILED_FINAL_JSON_SERIALIZATION","job_id":"pwsh-de86d9be56544ad7","exit_code":1,"source_sha256":FROZEN_SHA,"partial_sha256":PARTIAL_SHA,"preserved_partial_sha256":original.sha(preserved),"partial_bytes":target.stat().st_size,"exact_exception":"ValueError: Out of range float values are not JSON compliant: nan","failing_selected_row":37,"failing_key":"FVOOJOUHCOIGKP","failing_source_absolute_row":1580254,"field":"instrument_type","source_value_type":"float NaN","instrument_null_correction_count":len(replaced),"unknown_index_raw_None_stored":4,"optimizer_steps":0,"NP_scores_read":False,"outputs_verified_before_recovery":True,"recovery_source_sha256":original.sha(Path(__file__))}
    original.save(OUT/"preparation_serialization_failure.json",failure)
    with target.open("w",encoding="utf-8") as f:
        f.write(serialized)
    receipt={"created_utc":datetime.now(timezone.utc).isoformat(),"all_checks_passed":True,"method":"Exact frozen prepare function replay, unchanged core body; only output-envelope operations replaced. Ordered canonical calls serviced from COMPLETE frozen identity file and fail on any missing literal. Every completed JSON semantically equal and every NPZ key/dtype/shape/array exactly equal; original files remain byte-immutable. Only nonfinite instrument_type source NaN becomes JSON null with raw/None/stored instrument index identical; all other nonfinites reject.","source_sha256":original.sha(Path(__file__)),"frozen_prepare_source_sha256":FROZEN_SHA,"partial_prepared_sha256":PARTIAL_SHA,"contract_sha256":original.sha(OUT/"contract.json"),"identity_cache_sha256":before["identities.json"],"identity_cache_selection_used":False,"canonical_call_count":len(calls),"unique_canonical_calls":len(set(calls)),"cached_call_order_sha256":original.digest_json(calls),"verified_json":verified_json,"verified_npz":verified_npz,"original_output_hashes":before,"instrument_null_corrections":replaced,"instrument_null_correction_count":len(replaced),"instrument_histogram_missing_key":"unknown","instrument_histogram_model_indices_unchanged":True,"prevalidated_complete_JSON":True,"all_model_tensors_unchanged":True,"all_identity_representations_unchanged":True,"new_prepared_sha256":original.sha(target),"preserved_partial_sha256":original.sha(preserved),"serialization_failure_sha256":original.sha(OUT/"preparation_serialization_failure.json"),"exact_replaced_path":str(target),"optimizer_steps":0,"NP_scores_read":False,"seconds":time.monotonic()-started}
    original.save(OUT/"preparation_recovery.json",receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!="instrument_null_corrections"},indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args();replay(args.workers)
