"""Reviewed add-only gradient smoke; exact inactive upstream instrument exception."""
from pathlib import Path
import sys
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"scripts/experiment_mist2026_sparse_prepare_corrected.py").is_file())
sys.path.insert(0,str(ROOT/"scripts"))
from experiment_mist2026_sparse_prepare_corrected import *

def smoke():
    if (OUT / "smoke.json").exists():
        raise FileExistsError("Immutable smoke evidence already exists")
    prepared, con = load(OUT / "prepared.json"), load(OUT / "contract.json")
    if prepared["decision"] != "PREPARED_AWAIT_REVIEW" or prepared["contract_sha256"] != sha(OUT / "contract.json"):
        raise RuntimeError("Preparation is not eligible or contract binding failed")
    addendum=load(OUT / "memory_smoke_addendum.json")
    if addendum["smoke_source_sha256"] != sha(Path(__file__)) or addendum["contract_sha256"] != sha(OUT/"contract.json") or addendum["prepared_sha256"] != sha(OUT/"prepared.json"):
        raise RuntimeError("Smoke addendum source/contract/prepared binding failed")
    if not load(OUT/"peer_review_data.json")["all_checks_passed"] or addendum["peer_review_data_sha256"] != sha(OUT/"peer_review_data.json"):
        raise RuntimeError("Independent data review required before smoke")
    for path, value in con["hashes"].items():
        if sha(ROOT / path) != value:
            raise RuntimeError(f"Source binding changed: {path}")
    for path, value in prepared["output_hashes"].items():
        if sha(OUT / path) != value:
            raise RuntimeError(f"Prepared output changed: {path}")
    torch, model, config = setup_model()
    from mist.metrics import fingerprint_loss
    _, _, _, collate, _ = imports()
    arrays = np.load(OUT / "features.npz", allow_pickle=False)
    ids = [r["row"] for r in prepared["rows"] if r["split"] == "train" and prepared["decoys"][r["key"]]][:8]
    records = [{name: arrays[name][i] for name in arrays.files} for i in ids]
    batch = {k: v.cuda() for k, v in collate(records).items()}
    # Compare direct adapter collation to source tensors before the frozen forward.
    mapping = {"form_vec": "form_vec", "ion_vec": "ion_vec", "intens": "intens", "peak_type": "types", "lengths": "num_peaks", "instruments": "instruments"}
    manual = {dst: torch.from_numpy(arrays[src][ids].astype(np.float32 if src in ("form_vec", "intens") else np.int64)).cuda() for src, dst in mapping.items()}
    for name in mapping.values():
        torch.testing.assert_close(manual[name], batch[name], rtol=0, atol=0)
    model.eval()
    with torch.inference_mode():
        first, _ = model(batch)
        second, _ = model(manual)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        if not torch.isfinite(first).all() or first.shape != (8, 4096):
            raise RuntimeError("Frozen forward parity failed")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model.train().requires_grad_(True)
    prediction, auxiliary = model(batch)
    loss, parts = fingerprint_loss(prediction, batch["targets"], auxiliary["intermediate_predictions"], **con["initialization"]["loss"])
    (loss / 8).backward()
    torch.cuda.synchronize()
    inactive={name:p.numel() for name,p in model.named_parameters() if p.requires_grad and p.grad is None}
    if inactive != {"encoder.instrument_embedder":36} or model.encoder.embed_instrument or not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError(f"Unexpected structurally inactive gradient parameters: {inactive}")
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Full active-parameter FP32 gradient smoke failed")
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    optimizer_estimate = 2 * sum(p.numel()*p.element_size() for p in model.parameters())
    largest_parameter_bytes=max(p.numel()*p.element_size() for p in model.parameters())
    adam_step_temporaries_estimate=3*largest_parameter_bytes
    free, total = torch.cuda.mem_get_info()
    result = {"stage": "NO_OPTIMIZER_FULL_GRADIENT_SMOKE", "optimizer_steps": 0, "seed": SEED, "device": torch.cuda.get_device_name(), "torch": torch.__version__, "model_config": config["model"], "parameters": sum(p.numel() for p in model.parameters()), "batch_size": len(ids), "precision": "fp32", "all_six_inputs_exact": True, "frozen_forward_exact": True, "finite_gradients": True, "gradient_tensors": len(gradients), "loss": float(loss), "loss_parts": {k: float(v) for k,v in parts.items()}, "seconds": time.monotonic()-started, "max_allocated_bytes": allocated, "max_reserved_bytes": reserved, "adam_two_state_additional_bytes_estimate": optimizer_estimate, "gpu_total_bytes": total, "gpu_free_after_backward_bytes": free, "estimated_peak_with_adam_states_bytes": allocated + optimizer_estimate + adam_step_temporaries_estimate, "adam_step_temporaries_estimate_bytes": adam_step_temporaries_estimate, "largest_parameter_bytes":largest_parameter_bytes, "gpu_model_copies":1, "gpu_extra_ema_copy":False, "structurally_inactive_parameters":inactive, "inactive_parameter_names":list(inactive), "inactive_parameter_count":sum(inactive.values()), "active_gradient_parameter_count":sum(p.numel() for p in model.parameters() if p.grad is not None), "all_parameters_require_grad":True, "smoke_source_sha256":sha(Path(__file__)), "memory_smoke_addendum_sha256":sha(OUT/"memory_smoke_addendum.json"), "contract_sha256": sha(OUT / "contract.json"), "prepared_sha256": sha(OUT / "prepared.json"), "checkpoint_sha256": CHECKPOINT_SHA, "model_was_updated": False, "next": "Lead must approve contract and memory evidence; future training reloads strict EMA from scratch"}
    save(OUT / "smoke.json", result)
    print(json.dumps(result, indent=2), flush=True)

if __name__=="__main__": smoke()
