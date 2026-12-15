"""Full-encoder sparse adaptation. Default validates only; --run needs lead approval."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/"scripts/experiment_mist2026_sparse_prepare_corrected.py").is_file())
sys.path.insert(0,str(ROOT/"scripts"))
import experiment_mist2026_sparse_prepare_corrected as stage0
OUT=ROOT/"artifacts/mist2026_sparse_finetune_20261212/corrected_preparation"
sha,load,save=stage0.sha,stage0.load,stage0.save
EXPECTED_TRAINING={"seed":20261212,"lr":1e-5,"weight_decay":0.01,"batch":8,"accum":8,"max_epochs":8,"patience":3,"clip_norm":5.,"precision":"fp32","optimizer":"AdamW","foreach":False,"fused":False,"schedule":"constant","training_population":"decoy-eligible training positives only","validation_population":"all fixed validation positives, zero-decoy RR0","ties":"worst","loss":{"cosine_weight":1.,"tanimoto_weight":.1,"iterative_weight":.4},"intermediate_reduction":"sum","additional_augmentation":False,"requires_grad_all_parameters":True}


def verify():
    if stage0.rdBase.rdkitVersion!="2026.03.3": raise RuntimeError("RDKit changed")
    con=load(OUT/"train_export_contract.json")
    if con["training"]!=EXPECTED_TRAINING or con["training_source_sha256"]!=sha(Path(__file__)):
        raise RuntimeError("Frozen training source or hyperparameters changed")
    for rel,value in con["bindings"].items():
        if sha(ROOT/rel)!=value: raise RuntimeError(f"Prerequisite changed: {rel}")
    prepared=load(OUT/"prepared.json")
    if prepared["decision"]!="PREPARED_AWAIT_REVIEW" or prepared["contract_sha256"]!=sha(OUT/"contract.json"):
        raise RuntimeError("Preparation is not eligible")
    for rel,value in prepared["output_hashes"].items():
        if sha(OUT/rel)!=value: raise RuntimeError(f"Prepared data changed: {rel}")
    return con,prepared


def evaluate(model,torch,arrays,collate,prepared,fp_of,epoch):
    """Every validation structure has weight one, including zero-decoy structures."""
    ids=[r["row"] for r in prepared["rows"] if r["split"]=="val"]
    model.eval();predictions={}
    with torch.inference_mode():
        for offset in range(0,len(ids),8):
            batch_ids=ids[offset:offset+8]
            records=[{k:arrays[k][i] for k in arrays.files} for i in batch_ids]
            batch={k:v.cuda() for k,v in collate(records).items()}
            pred=model(batch)[0].float().cpu().numpy()
            if pred.shape!=(len(batch_ids),4096) or not np.isfinite(pred).all(): raise RuntimeError("Invalid validation predictions")
            predictions.update(zip(batch_ids,pred))
    result=[]
    for i in ids:
        row=prepared["rows"][i];decoys=prepared["decoys"][row["key"]]
        if not decoys:
            result.append({"key":row["key"],"rank":None,"RR25":0.,"eligible":False,"decoys":0})
            continue
        keys=[row["key"],*[d["key"] for d in decoys]]
        p=np.asarray(predictions[i],dtype=np.float64)
        norm=np.linalg.norm(p)
        if not norm>0: raise RuntimeError("Zero validation prediction norm")
        scores=[]
        for key in keys:
            bits=fp_of[key]
            denom=norm*math.sqrt(int(bits.sum()))
            if denom<=0: raise RuntimeError("Zero candidate fingerprint")
            scores.append(float(p[bits].sum()/denom))
        rank=int(np.count_nonzero(np.asarray(scores)>=scores[0]))
        result.append({"key":row["key"],"rank":rank,"RR25":1./rank if rank<=25 else 0.,"eligible":True,"decoys":len(decoys)})
    if len(result)!=len(ids) or not result: raise RuntimeError("Validation denominator changed")
    eligible=[r for r in result if r["eligible"]]
    report={"epoch":epoch,"MRR25":float(np.mean([r["RR25"] for r in result])),"eligible_MRR25":float(np.mean([r["RR25"] for r in eligible])) if eligible else 0.,"structures":len(result),"eligible_structures":len(eligible),"zero_decoy_structures":len(result)-len(eligible),"rank1":sum(r["rank"]==1 for r in result)/len(result),"denominator":"all fixed validation structures","ties":"worst","selection_used_NP":False,"rows":result}
    save(OUT/f"validation_epoch_{epoch:02d}.json",report)
    return report


def save_checkpoint(torch,config,state,epoch,path):
    payload={"config":config,"ema_model":{k:v.detach().cpu().clone() for k,v in state.items()},"source_checkpoint_sha256":stage0.CHECKPOINT_SHA,"selected_epoch":epoch,"parameter_count":72296996,"state_semantics":"selected raw fine-tuned model, serialized under strict-compatible ema_model key; no additional EMA copy"}
    with path.open("xb") as f:torch.save(payload,f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="Begin only after explicit lead authorization")
    args=parser.parse_args()
    con,prepared=verify()
    if not args.run:
        print("Validated training prerequisites; optimizer not created")
        return
    if (OUT/"training.json").exists() or (OUT/"validation_epoch_00.json").exists():
        raise FileExistsError("Training already started; no overwrite or resume")
    torch,model,config=stage0.setup_model()
    if config["model"]!=con["model_config"]: raise RuntimeError("Strict source model configuration changed")
    from mist.metrics import fingerprint_loss
    _,_,_,collate,_=stage0.imports()
    arrays=np.load(OUT/"features.npz",allow_pickle=False)
    fps=np.load(OUT/"candidate_fingerprints.npz",allow_pickle=False)
    fp_of={str(k):np.unpackbits(v,bitorder="little").astype(bool) for k,v in zip(fps["keys"],fps["fingerprints"])}
    train_ids=np.asarray([r["row"] for r in prepared["rows"] if r["split"]=="train" and prepared["decoys"][r["key"]]],dtype=np.int64)
    if len(train_ids)<2000 or prepared["summary"]["val"]["eligible_structures"]<200: raise RuntimeError("Frozen eligibility minimum failed")
    model.requires_grad_(True)
    initial=evaluate(model,torch,arrays,collate,prepared,fp_of,0)
    best=initial["MRR25"];best_epoch=0;best_path=None;stale=0;history=[];optimizer_steps=0
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01,foreach=False,fused=False)
    rng=np.random.default_rng(stage0.SEED)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    for epoch in range(1,9):
        model.train();order=rng.permutation(train_ids);epoch_loss=0.;observed=0
        for offset in range(0,len(order),64):
            group=order[offset:offset+64];optimizer.zero_grad(set_to_none=True)
            for micro in range(0,len(group),8):
                ids=group[micro:micro+8]
                records=[{k:arrays[k][i] for k in arrays.files} for i in ids]
                batch={k:v.cuda() for k,v in collate(records).items()}
                prediction,aux=model(batch)
                loss,parts=fingerprint_loss(prediction,batch["targets"],aux["intermediate_predictions"],**EXPECTED_TRAINING["loss"])
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
                (loss*(len(ids)/len(group))).backward()
                epoch_loss+=float(loss.detach())*len(ids);observed+=len(ids)
            inactive=[name for name,p in model.named_parameters() if p.grad is None]
            if inactive!=["encoder.instrument_embedder"] or model.encoder.embed_instrument:
                raise RuntimeError(f"Unexpected missing gradients: {inactive}")
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            if not torch.isfinite(norm):raise RuntimeError("Nonfinite active gradients")
            optimizer.step();optimizer_steps+=1
            if optimizer_steps%20==0: print(f"[train] epoch={epoch} structures={observed}/{len(order)} steps={optimizer_steps} seconds={time.monotonic()-started:.1f}",flush=True)
        if observed!=len(train_ids):raise RuntimeError("Epoch exposure count changed")
        if any(not torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError("Nonfinite trained parameters")
        validation=evaluate(model,torch,arrays,collate,prepared,fp_of,epoch)
        improved=validation["MRR25"]>best
        if improved:
            best=validation["MRR25"];best_epoch=epoch;stale=0;best_path=OUT/f"best_epoch_{epoch:02d}.pt"
            save_checkpoint(torch,config,model.state_dict(),epoch,best_path)
        else:stale+=1
        item={"epoch":epoch,"loss":epoch_loss/observed,"validation_MRR25":validation["MRR25"],"validation_eligible_MRR25":validation["eligible_MRR25"],"strict_improvement":improved,"best_epoch":best_epoch,"optimizer_steps":optimizer_steps,"train_structures":observed,"seconds":time.monotonic()-started}
        history.append(item);save(OUT/f"epoch_{epoch:02d}.json",item)
        print(json.dumps(item),flush=True)
        if stale>=3:break
    if best_path is None:
        source=torch.load(stage0.CHECKPOINT,map_location="cpu",weights_only=False)
        save_checkpoint(torch,source["config"],source["ema_model"],0,OUT/"selected.pt")
        del source
    else:
        with best_path.open("rb") as src,(OUT/"selected.pt").open("xb") as dest:
            while block:=src.read(1<<20):dest.write(block)
    selected=torch.load(OUT/"selected.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(selected["ema_model"],strict=True)
    if selected["selected_epoch"]!=best_epoch:raise RuntimeError("Selected epoch serialization failed")
    report={"checkpoint_sha256":sha(OUT/"selected.pt"),"init_checkpoint_sha256":stage0.CHECKPOINT_SHA,"contract_sha256":sha(OUT/"contract.json"),"prepared_sha256":sha(OUT/"prepared.json"),"feature_sha256":sha(OUT/"features.npz"),"source_sha256":sha(Path(__file__)),"train_export_contract_sha256":sha(OUT/"train_export_contract.json"),"selected_epoch":best_epoch,"initial_validation_MRR25":float(initial["MRR25"]),"selected_validation_MRR25":float(best),"selection_used_NP":False,"parameter_count":72296996,"active_gradient_parameter_count":72296960,"structurally_inactive_parameters":{"encoder.instrument_embedder":36},"seed":stage0.SEED,"lr":1e-5,"weight_decay":.01,"batch":8,"accum":8,"max_epochs":8,"epochs_completed":len(history),"patience":3,"gradient_clip":5.,"optimizer":"AdamW(foreach=False,fused=False)","precision":"fp32","loss":EXPECTED_TRAINING["loss"],"intermediate_reduction":"sum","additional_augmentation":False,"dropout":"upstream configured training dropout only","training_structures":len(train_ids),"validation_structures":initial["structures"],"validation_eligible_structures":initial["eligible_structures"],"validation_denominator":"all fixed validation structures; zero-decoy RR0","tie_policy":"worst","optimizer_steps":optimizer_steps,"history":history,"gpu_model_copies":1,"gpu_extra_ema_copy":False,"selected_state":"raw selected model serialized as ema_model; no extra EMA","max_allocated_bytes":torch.cuda.max_memory_allocated(),"max_reserved_bytes":torch.cuda.max_memory_reserved(),"seconds":time.monotonic()-started,"decision":"SELECTED_AWAIT_NP_GATE" if best_epoch>0 and best>initial["MRR25"] else "REJECT_NO_VALIDATION_IMPROVEMENT"}
    save(OUT/"training.json",report);print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":main()
