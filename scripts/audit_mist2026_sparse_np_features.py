"""Independently check every frozen NP pair's actual new-export six model inputs.

Reads only candidate formula plan/labels/subformulae and released source code.
No checkpoint is loaded; no NP truth, ranks, outcomes, weights or gates are read.
Historical input differences are descriptive and require a matched source-MSG
control when nonzero. Closed adapters, scores and receipts are never changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/mist2026_sparse_finetune_20261212/corrected_preparation"
REPO = ROOT / "artifacts/external_models/mist2026/MIST-main"
COHORT = ROOT / "artifacts/mist_np_gate_20261212/inference"
LABELS, PLAN, SUBFORMS = COHORT/"multi_labels.tsv", COHORT/"candidate_plan.json", COHORT/"subforms"
EXPORT = OUT / "executed_export.py"
HISTORICAL = ROOT / "scripts/experiment_mist2026.py"
PLAN_SHA = "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
LABELS_SHA = "ea1251048a7bac3f0faec80da802715b8359dbdc3b4829f387785fd2fec0084e"
SUBFORMS_SHA = "e8acb75f831edb29796c715711083f101576881731a1f17c001606c5c42367d4"
HISTORICAL_SHA = "2b2aee8ec02bc82fca83e1caebc3ff42f81785184460e936566f8e6038ac3d42"
FIELDS = ("form_vec", "ion_vec", "intens", "types", "num_peaks", "instruments")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(export_sha):
    started = time.monotonic()
    destination = OUT/"peer_review_np_features.json"
    if destination.exists():
        raise FileExistsError(destination)
    assert rdBase.rdkitVersion == "2026.03.3"
    for path, expected in ((PLAN,PLAN_SHA),(LABELS,LABELS_SHA),(HISTORICAL,HISTORICAL_SHA),(EXPORT,export_sha)):
        assert sha(path) == expected, path
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    labels = pd.read_csv(LABELS,sep="\t",dtype=str,keep_default_na=False)
    formula_of = {name:formula for row in plan for formula,name in row["prediction_name"].items()}
    assert len(plan) == 1619 and len(formula_of) == len(labels) == 6282
    assert labels.spec.is_unique and set(labels.spec) == set(formula_of)
    sys.path.insert(0,str(REPO/"src"))
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from mist.utils import chem_utils
    spec = importlib.util.spec_from_file_location("sparse_np_feature_export_under_review",EXPORT)
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    assert sha(EXPORT) == export_sha
    class Store:
        raw = ""
        def read(self,key):
            return self.raw
    store = Store()
    official = object.__new__(PeakFormula)
    official.max_peaks=10
    official.subformula_ppm=20.
    official.merge_collision_energies=False
    official.spectrum_store=store
    combined=hashlib.sha256()
    new_digest,historical_digest,reference_digest = hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
    tree_hashes, changed_pairs = {}, []
    difference_counts=Counter({field:0 for field in FIELDS})
    checked_cells=Counter({field:0 for field in FIELDS})
    max_error=0.
    mismatch_examples=[]
    for number,row in enumerate(labels.to_dict("records"),1):
        name=row["spec"]
        assert row["formula"] == formula_of[name]
        raw=(SUBFORMS/f"{name}.json").read_bytes()
        tree_hashes[name]=hashlib.sha256(raw).hexdigest()
        combined.update(name.encode("utf-8")+b"\0"+raw)
        tree=json.loads(raw)
        assert tree["cand_form"] == formula_of[name] and tree["cand_ion"] == row["ionization"]
        actual=export.make_feature(row,tree,max_fragments=10)
        assert tuple(actual) == FIELDS
        store.raw=raw.decode("utf-8")
        value=official.featurize(Spectra(spectra_name=name,spectra_formula=row["formula"],instrument=row["instrument"],ionization=row["ionization"]))
        n=len(value["ion_vec"])
        reference={"form_vec":np.zeros((11,18),np.float32),"ion_vec":np.zeros(11,np.int64),"intens":np.zeros(11,np.float32),"types":np.zeros(11,np.int64),"num_peaks":np.int64(n),"instruments":np.int64(value["instrument"])}
        for target,source in (("form_vec","form_vec"),("ion_vec","ion_vec"),("types","peak_type")):
            reference[target][:n]=value[source]
        reference["intens"][:n]=value["frag_intens"].astype(np.float16).astype(np.float32)
        table=tree.get("output_tbl")
        if table is None:
            fragments,ions,intensity=[],[],[]
        else:
            order=np.argsort(np.asarray(table["ms2_inten"],dtype=float))[::-1][:10]
            fragments=[table["formula"][i] for i in order]
            ions=[table["ions"][i] for i in order]
            intensity=[float(table["ms2_inten"][i]) for i in order]
        forms=fragments+[tree["cand_form"]]
        ions=ions+[tree["cand_ion"]]
        assert len(forms)==n
        historical={"form_vec":np.zeros((11,18),np.float32),"ion_vec":np.zeros(11,np.int64),"intens":np.zeros(11,np.float32),"types":np.zeros(11,np.int64),"num_peaks":np.int64(n),"instruments":np.int64(chem_utils.get_instr_idx(row["instrument"]))}
        historical["form_vec"][:n]=np.asarray([chem_utils.formula_to_dense(f) for f in forms],dtype=np.float32)
        historical["ion_vec"][:n]=[chem_utils.get_ion_idx(ion) for ion in ions]
        historical["intens"][:n]=np.asarray([*intensity,1.],dtype=np.float16).astype(np.float32)
        historical["types"][n-1]=3
        changed=False
        for field in FIELDS:
            ours,ref,old=np.asarray(actual[field]),np.asarray(reference[field]),np.asarray(historical[field])
            assert ours.dtype == ref.dtype and ours.shape==ref.shape
            np.testing.assert_array_equal(ours,ref,err_msg=f"all6282 upstream parity {name}/{field}")
            checked_cells[field]+=ours.size
            differences=np.flatnonzero((ours!=old).ravel())
            difference_counts[field]+=len(differences)
            if len(differences):
                changed=True
                delta=float(np.max(np.abs(ours.astype(float)-old.astype(float))))
                max_error=max(max_error,delta)
                if len(mismatch_examples)<20:
                    for index in differences[:20-len(mismatch_examples)]:
                        mismatch_examples.append({"name":name,"tensor":field,"flat_index":int(index),"historical":float(old.ravel()[index]),"official":float(ours.ravel()[index])})
            for digest,array in ((new_digest,ours),(reference_digest,ref),(historical_digest,old)):
                digest.update(name.encode()+b"\0"+field.encode()+b"\0"+str(array.dtype).encode()+b"\0"+str(array.shape).encode()+b"\0"+array.tobytes())
        if changed:
            changed_pairs.append(name)
        if number%1000==0:
            print(f"[independent NP features] {number}/6282 historical_changed_cells={sum(difference_counts.values())}",flush=True)
    assert combined.hexdigest()==SUBFORMS_SHA
    assert new_digest.hexdigest()==reference_digest.hexdigest()
    assert all(difference_counts[field]==0 for field in FIELDS if field!="intens")
    assert sha(EXPORT)==export_sha and sha(HISTORICAL)==HISTORICAL_SHA
    source_paths=[EXPORT,HISTORICAL,LABELS,PLAN,Path(__file__),REPO/"src/mist/data/featurizers.py",REPO/"src/mist/data/compact.py",REPO/"src/mist/utils/chem_utils.py"]
    report={"created_utc":datetime.now(timezone.utc).isoformat(),"all_checks_passed":True,"method":"Independent all6282pair actual exporter make_feature call compared with released PeakFormula float32 output, compact float16 storage and float32 collation; separate full historical-adapter six-input reconstruction. No checkpoint, truth, scores or ranks loaded.","formula_pairs":6282,"active_records":1619,"all_six_inputs_exact":True,"tensor_groups_checked":6282*6,"tensor_cells_checked":dict(checked_cells),"old_adapter_different_cells_by_tensor":dict(difference_counts),"old_adapter_different_intensity_cells":difference_counts["intens"],"old_adapter_changed_pairs":len(changed_pairs),"old_adapter_changed_pair_names":changed_pairs,"old_adapter_max_input_difference":max_error,"difference_examples":mismatch_examples,"source_MSG_matched_control_required":bool(changed_pairs),"new_official_feature_combined_sha256":new_digest.hexdigest(),"reference_feature_combined_sha256":reference_digest.hexdigest(),"historical_feature_combined_sha256":historical_digest.hexdigest(),"subform_combined_sha256":combined.hexdigest(),"individual_subform_sha256":tree_hashes,"bindings":{str(path.relative_to(ROOT)):sha(path) for path in source_paths},"export_source_sha256":export_sha,"no_model_or_checkpoint_loaded":True,"no_NP_truth_or_outcomes_read":True,"no_NP_parameter_selection":True,"inherited_source_exposure":"Initialization has515/612 NP released-MSG train identities; 576 any source,36 absent/33stable. Feature parity cannot erase inherited exposure.","seconds":time.monotonic()-started,"limits":"Exact statement covers only the6282 frozen formula-spectrum pairs and frozen source hashes. A nonzero historical cell difference requires matched original-MSG inference with the same new official features; neither control nor NP outcomes may select weights or gates."}
    with destination.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,indent=2,allow_nan=False);handle.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("individual_subform_sha256","old_adapter_changed_pair_names")},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-sha",required=True)
    main(parser.parse_args().export_sha)
