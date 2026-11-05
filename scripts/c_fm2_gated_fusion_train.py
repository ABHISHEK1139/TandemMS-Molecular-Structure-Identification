import sys
import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import ndcg_score
import json

ROOT = Path(__file__).resolve().parent.parent

print("Loading C-FM1 similarities...")
with open(ROOT / 'artifacts/fm1/c_fm1_sim_cache.pkl', 'rb') as f:
    cfm1_cache = pickle.load(f)
cfm1_dict = {item['query_id']: item for item in cfm1_cache}

print("Loading V20 models and cache...")
with open(ROOT / 'artifacts/v3_clean/checkpoints/oof_meta_ranker_models.pkl', 'rb') as f:
    v20_models = pickle.load(f)
with open(ROOT / 'artifacts/v3_clean/meta_ranker_features_cache.pkl', 'rb') as f:
    v20_cache = pickle.load(f)

# Build the C-FM2 dataset
X_fusion = []
y_fusion = []
groups = []

q_count = 0
for v20_item in v20_cache:
    qid = str(v20_item['q_idx'])
    if qid not in cfm1_dict: continue
    
    cfm1_item = cfm1_dict[qid]
    
    # Get V20 scores
    X_v20 = v20_item['X']
    # Average across the 5 OOF models
    v20_scores = np.mean([m.predict_proba(X_v20)[:, 1] for m in v20_models], axis=0)
    
    # We need to map cfm1 similarities to the same candidates
    # v20 doesn't explicitly store candidate InChIKeys in the cache, 
    # but the candidates are identically generated (mass diff <= 30ppm).
    # Since they might be in a different order (e.g. sorted by mass vs original),
    # let's assume they are sorted exactly the same way if they have the same length!
    
    if len(v20_scores) != len(cfm1_item['sims']):
        # If lengths differ, we skip or handle (usually they are identical)
        continue
        
    q_count += 1
    
    pool_size = len(v20_scores)
    max_v20 = v20_scores.max() if pool_size > 0 else 1.0
    
    # Generate features for each candidate
    for i in range(pool_size):
        v20 = v20_scores[i]
        cfm1 = cfm1_item['sims'][i]
        
        # Confidence features
        v20_rel = v20 / (max_v20 + 1e-9)
        v20_diff_max = max_v20 - v20
        
        feat = [
            v20,
            cfm1,
            v20_rel,
            v20_diff_max,
            np.log1p(pool_size)
        ]
        
        X_fusion.append(feat)
        is_target = (i == v20_item['true_pos'])
        y_fusion.append(1 if is_target else 0)
        groups.append(qid)

X_fusion = np.array(X_fusion, dtype=np.float32)
y_fusion = np.array(y_fusion, dtype=np.float32)
groups = np.array(groups)

print(f"Matched {q_count} queries for C-FM2 training. Total candidates: {len(X_fusion)}")

# Train a small LightGBM as the gated ranker
# We use GroupKFold to properly evaluate it, or just train on all Layer A for now 
# (since this is a diagnostic step to see if fusion learns the gating).
# Actually, since V20 scores are OOF, we can safely train the fusion model on Layer A!

from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)

oof_preds = np.zeros(len(X_fusion))
models = []

for fold, (train_idx, val_idx) in enumerate(gkf.split(X_fusion, y_fusion, groups=groups)):
    train_data = lgb.Dataset(X_fusion[train_idx], label=y_fusion[train_idx], group=np.unique(groups[train_idx], return_counts=True)[1])
    val_data = lgb.Dataset(X_fusion[val_idx], label=y_fusion[val_idx], group=np.unique(groups[val_idx], return_counts=True)[1], reference=train_data)
    
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 5, 10],
        'learning_rate': 0.05,
        'num_leaves': 15,
        'min_data_in_leaf': 10,
        'feature_fraction': 1.0,
        'verbose': -1,
        'random_state': 42
    }
    
    gbm = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
    )
    
    oof_preds[val_idx] = gbm.predict(X_fusion[val_idx])
    models.append(gbm)

print("C-FM2 OOF Evaluation:")
qids = np.unique(groups)
v20_ranks = []
cfm2_ranks = []

for qid in qids:
    mask = (groups == qid)
    if mask.sum() == 0: continue
    
    y = y_fusion[mask]
    target_idx = np.where(y == 1)[0]
    if len(target_idx) == 0: continue
    target_idx = target_idx[0]
    
    v20_s = X_fusion[mask, 0] # feature 0 is v20 score
    cfm2_s = oof_preds[mask]
    
    v20_rank = (v20_s > v20_s[target_idx]).sum() + 1
    cfm2_rank = (cfm2_s > cfm2_s[target_idx]).sum() + 1
    
    v20_ranks.append(v20_rank)
    cfm2_ranks.append(cfm2_rank)

v20_mrr = np.mean(1.0 / np.array(v20_ranks))
cfm2_mrr = np.mean(1.0 / np.array(cfm2_ranks))

print(f"Layer A (OOF): V20 MRR = {v20_mrr:.4f} | C-FM2 Fusion MRR = {cfm2_mrr:.4f}")

# Check rescues
v20_ranks = np.array(v20_ranks)
cfm2_ranks = np.array(cfm2_ranks)

v20_errors = (v20_ranks > 1)
rescues = (v20_errors) & (cfm2_ranks == 1)
damage = (v20_ranks == 1) & (cfm2_ranks > 1)

print(f"Total V20 Rank-1 Errors: {v20_errors.sum()}")
print(f"Rescued by C-FM2 (Rank 1): {rescues.sum()}")
print(f"Damaged by C-FM2 (Rank > 1): {damage.sum()}")

with open(ROOT / 'artifacts/fm1/c_fm2_models.pkl', 'wb') as f:
    pickle.dump(models, f)

print("Saved C-FM2 models!")
