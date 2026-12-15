"""Frozen custom-checkpoint NP export, official feature conversion, no truth access."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts/experiment_mist2026_sparse_prepare_corrected.py").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_mist2026_sparse_prepare_corrected as stage0
from experiment_mist2026 import score_candidate_plan
OUT = ROOT / "artifacts/mist2026_sparse_finetune_20261212/corrected_preparation"
LABELS = stage0.NP_ROOT / "inference/multi_labels.tsv"
SUBFORMS = stage0.NP_ROOT / "inference/subforms"
PLAN = stage0.NP_ROOT / "inference/candidate_plan.json"
PLAN_SHA = "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
LABELS_SHA = "ea1251048a7bac3f0faec80da802715b8359dbdc3b4829f387785fd2fec0084e"
SUBFORMS_SHA = "e8acb75f831edb29796c715711083f101576881731a1f17c001606c5c42367d4"
sha, load, save = stage0.sha, stage0.load, stage0.save


def make_feature(row, tree, max_fragments=10):
    """Six fixed-width model tensors; label formulas come only from the candidate plan."""
    if max_fragments != 10:
        raise ValueError("Frozen 10-fragment cap required")
    _, _, _, _, chem = stage0.imports()
    if str(row["formula"]) != tree["cand_form"] or str(row["ionization"]) != tree["cand_ion"]:
        raise ValueError(f"Label/tree formula or ion mismatch: {row['spec']}")
    table = tree.get("output_tbl")
    if table is None:
        forms, ions, intens = [], [], []
    else:
        n = len(table["mz"])
        if any(len(table[field]) != n for field in ("formula", "ions", "ms2_inten")):
            raise ValueError("Misaligned assigned subformula table")
        order = np.argsort(np.asarray(table["ms2_inten"], dtype=float))[::-1][:10]
        forms = [table["formula"][i] for i in order]
        ions = [table["ions"][i] for i in order]
        intens = [table["ms2_inten"][i] for i in order]
    forms += [tree["cand_form"]]
    ions += [tree["cand_ion"]]
    length = len(forms)
    dense = np.asarray([chem.formula_to_dense(f) for f in forms], dtype=np.float32)
    if np.any(dense < 0) or np.any(dense >= 255) or any(i not in chem.ION_LST for i in ions):
        raise ValueError("Unsupported formula counts or ion in frozen plan")
    result = {"form_vec": np.zeros((11,18), np.float32), "ion_vec": np.zeros(11,np.int64),
              "intens": np.zeros(11,np.float32), "types": np.zeros(11,np.int64),
              "num_peaks": np.int64(length), "instruments": np.int64(chem.get_instr_idx(row["instrument"]))}
    result["form_vec"][:length] = dense
    result["ion_vec"][:length] = [chem.get_ion_idx(i) for i in ions]
    result["intens"][:length] = np.asarray([*intens,1.],dtype=np.float32).astype(np.float16).astype(np.float32)
    result["types"][length-1] = 3
    return result


def build_features():
    if sha(PLAN) != PLAN_SHA or sha(LABELS) != LABELS_SHA or stage0.rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Frozen plan, labels or RDKit changed")
    labels = pd.read_csv(LABELS, sep="\t", dtype=str, keep_default_na=False,
                         usecols=["spec","formula","ionization","instrument"])
    plan = load(PLAN)
    formula_of = {name:f for record in plan for f,name in record["prediction_name"].items()}
    if len(plan) != 1619 or len(formula_of) != 6282 or labels.spec.duplicated().any() or set(labels.spec) != set(formula_of):
        raise RuntimeError("Incomplete or duplicated fixed NP formula pairs")
    _, PeakFormula, Spectra, _, _ = stage0.imports()
    class Store:
        raw = ""
        def read(self,key): return self.raw
    store = Store()
    official = object.__new__(PeakFormula)
    official.max_peaks=10; official.subformula_ppm=20.; official.merge_collision_energies=False; official.spectrum_store=store
    names, features, historical_mismatches = [], [], 0
    combined = hashlib.sha256()
    for row in labels.to_dict("records"):
        name=row["spec"]
        if row["formula"] != formula_of[name]:
            raise RuntimeError("Candidate-plan formula differs from prediction label")
        raw=(SUBFORMS/f"{name}.json").read_bytes()
        combined.update(name.encode()+b"\0"+raw)
        tree=json.loads(raw); feature=make_feature(row,tree)
        store.raw=raw.decode()
        ref=official.featurize(Spectra(spectra_name=name,spectra_formula=row["formula"],ionization=row["ionization"],instrument=row["instrument"]))
        n=len(ref["ion_vec"])
        reference={"form_vec":np.zeros((11,18),np.float32),"ion_vec":np.zeros(11,np.int64),"intens":np.zeros(11,np.float32),"types":np.zeros(11,np.int64),"num_peaks":np.int64(n),"instruments":np.int64(ref["instrument"])}
        for a,b in (("form_vec","form_vec"),("ion_vec","ion_vec"),("types","peak_type")):
            reference[a][:n]=ref[b]
        reference["intens"][:n]=ref["frag_intens"].astype(np.float16).astype(np.float32)
        for field in reference:
            np.testing.assert_array_equal(feature[field],reference[field],err_msg=f"NP official parity {name}/{field}")
        table=tree.get("output_tbl")
        order=[] if table is None else np.argsort(np.asarray(table["ms2_inten"],dtype=float))[::-1][:10]
        old=np.asarray([*([table["ms2_inten"][i] for i in order] if table else []),1.],dtype=np.float16).astype(np.float32)
        historical_mismatches += int(np.count_nonzero(old != feature["intens"][:n]))
        names.append(name);features.append(feature)
    if combined.hexdigest() != SUBFORMS_SHA:
        raise RuntimeError("Frozen subformula collection changed")
    return names,features,{"all_six_inputs_exact":True,"official_feature_parity_checked_inputs":len(names),"old_adapter_different_intensity_cells":historical_mismatches,"subform_combined_sha256":combined.hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control",action="store_true",help="Fixed strict source-MSG control, same corrected features")
    parser.add_argument("--run",action="store_true",help="Execute only after lead approval")
    args=parser.parse_args()
    con=load(OUT/"train_export_contract.json")
    if sha(Path(__file__)) != con["export_source_sha256"]:
        raise RuntimeError("Export source changed after addendum")
    for rel,value in con["bindings"].items():
        if sha(ROOT/rel) != value: raise RuntimeError(f"Bound export prerequisite changed: {rel}")
    if not args.run:
        print("Validated frozen export prerequisites; no inference requested")
        return
    training=load(OUT/"training.json")
    if training["selection_used_NP"] is not False or training["train_export_contract_sha256"] != sha(OUT/"train_export_contract.json"):
        raise RuntimeError("Training selection or addendum binding invalid")
    if not training["selected_validation_MRR25"] > training["initial_validation_MRR25"] or training["selected_epoch"] <= 0:
        raise RuntimeError("Epoch-zero gate rejected; no NP inference allowed")
    checkpoint=stage0.CHECKPOINT if args.control else OUT/"selected.pt"
    expected=stage0.CHECKPOINT_SHA if args.control else training["checkpoint_sha256"]
    if sha(checkpoint) != expected: raise RuntimeError("Selected/source checkpoint changed")
    export=OUT/("source_control" if args.control else "np_export")
    if export.exists(): raise FileExistsError("Export is exclusive")
    names,features,parity=build_features()
    if args.control and parity["old_adapter_different_intensity_cells"] == 0:
        raise RuntimeError("Corrected source control is unnecessary when NP inputs are byte-identical")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from mist.models.scaled_mist import ScaledMIST
    torch.set_num_threads(2);torch.manual_seed(stage0.SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if ck["config"]["model"] != con["model_config"]: raise RuntimeError("Strict model configuration differs")
    model=ScaledMIST(**ck["config"]["model"])
    model.load_state_dict(ck["ema_model"],strict=True)
    if sum(p.numel() for p in model.parameters()) != 72296996: raise RuntimeError("Wrong parameter count")
    model.float().cuda().eval();del ck
    predictions=[];started=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(features),8):
            rows=features[offset:offset+8]
            batch={k:torch.from_numpy(np.stack([r[k] for r in rows])).cuda() for k in rows[0]}
            values=model(batch)[0].float().cpu().numpy()
            if values.shape != (len(rows),4096) or not np.isfinite(values).all(): raise RuntimeError("Invalid NP predictions")
            predictions.append(values)
            if offset%256==0: print(f"[export] {offset+len(rows)}/{len(features)} seconds={time.monotonic()-started:.1f}",flush=True)
    predictions=np.concatenate(predictions)
    export.mkdir(exist_ok=False)
    with (export/"predictions.npz").open("xb") as f: np.savez_compressed(f,names=np.asarray(names),preds=predictions)
    audit=score_candidate_plan(SimpleNamespace(candidate_plan=PLAN,limit=0),export,names,predictions)
    if audit["scored_molecules"]!=1619 or audit["scored_candidates"]!=98624: raise RuntimeError("Score coverage changed")
    report={"checkpoint_sha256":expected,"init_checkpoint_sha256":stage0.CHECKPOINT_SHA,"training_sha256":sha(OUT/"training.json"),"export_source_sha256":sha(Path(__file__)),"train_export_contract_sha256":sha(OUT/"train_export_contract.json"),"contract_sha256":sha(OUT/"contract.json"),"prepared_sha256":sha(OUT/"prepared.json"),"scores_sha256":sha(export/"scores.json"),"predictions_sha256":sha(export/"predictions.npz"),"candidate_plan_sha256":PLAN_SHA,"labels_sha256":sha(LABELS),"formula_source":"candidate_pool","formula_pairs":6282,"active_records":1619,"score_count":98624,"all_formula_pairs_predicted":True,"all_plan_molecules_scored":True,"model_state":"ema_model strict=True","parameter_count":72296996,"precision":"fp32","batch":8,"control":args.control,"truth_read":False,"selection_used_NP":False,"seconds":time.monotonic()-started,**parity}
    save(export/"inference.json",report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__": main()
