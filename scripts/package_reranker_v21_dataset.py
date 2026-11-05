"""Package and verify CrossModalRerankerV2.1 weights bundle."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.core.config import ARTIFACTS_DIR
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder

BUNDLE_DIR = ARTIFACTS_DIR / "datasets" / "casmi26-reranker-v21"
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

spec_ckpt = ARTIFACTS_DIR / "stage02" / "exp2a" / "checkpoints" / "best.pt"
v21_ckpt = ARTIFACTS_DIR / "stage05" / "v21_listwise_mrr" / "checkpoints" / "best.pt"

print(f"Loading SpectrumEncoder from: {spec_ckpt}")
spec_data = torch.load(spec_ckpt, map_location="cpu", weights_only=False)
spec_sd = spec_data.get("model_state_dict", spec_data)

print(f"Loading MoleculeGNN & Reranker from: {v21_ckpt}")
v21_data = torch.load(v21_ckpt, map_location="cpu", weights_only=False)
mol_sd = v21_data["mol_encoder_state_dict"]
rerank_sd = v21_data["reranker_state_dict"]

bundle = {
    "spec_encoder_state_dict": spec_sd,
    "mol_encoder_state_dict": mol_sd,
    "reranker_state_dict": rerank_sd,
    "meta": {
        "embed_dim": 256,
        "evidence_dim": 10,
        "hidden_dim": 256,
        "dropout": 0.10,
        "val_mrr": v21_data.get("val_mrr", 0.3084),
        "epoch": v21_data.get("epoch", 1),
    }
}

out_bundle_path = BUNDLE_DIR / "reranker_v21_bundle.pt"
torch.save(bundle, out_bundle_path)
print(f"Saved consolidated bundle to: {out_bundle_path} ({out_bundle_path.stat().st_size / (1024*1024):.2f} MB)")

# Verify loadability
loaded = torch.load(out_bundle_path, map_location="cpu", weights_only=False)
se = SpectrumEncoder(embed_dim=loaded["meta"]["embed_dim"])
se.load_state_dict(loaded["spec_encoder_state_dict"])
se.eval()

me = MoleculeGNN(embed_dim=loaded["meta"]["embed_dim"])
me.load_state_dict(loaded["mol_encoder_state_dict"])
me.eval()

rk = CrossModalRerankerV2(
    embed_dim=loaded["meta"]["embed_dim"],
    evidence_dim=loaded["meta"]["evidence_dim"],
    hidden_dim=loaded["meta"]["hidden_dim"],
    dropout=loaded["meta"]["dropout"],
)
rk.load_state_dict(loaded["reranker_state_dict"])
rk.eval()

print("Verification passed! All 3 models instantiate and load state_dict cleanly.")

# Create dataset-metadata.json
metadata = {
    "title": "CASMI26 CrossModalReranker V2.1 Weights",
    "id": "abhishek6545/casmi26-reranker-v21",
    "licenses": [{"name": "CC0-1.0"}]
}
with open(BUNDLE_DIR / "dataset-metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Created dataset-metadata.json.")
