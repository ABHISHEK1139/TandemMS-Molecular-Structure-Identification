"""Small conditional choice model for a candidate list, shared by validation and Kaggle."""
import numpy as np


def iso_z(values):
    x = np.asarray(values, dtype=np.float64)
    sd = x.std(axis=0, keepdims=True)
    return np.divide(x - x.mean(axis=0, keepdims=True), sd, out=np.zeros_like(x), where=sd > 1e-8)


def iso_features(signal, channels, same, fp, logits):
    """Use only observable within-list contrasts, never identities, source, or reference labels."""
    k = len(signal)
    fp = np.asarray(fp, np.float64)
    z = np.asarray(logits, np.float64)
    same = np.asarray(same, bool)
    if k < 3 or fp.ndim != 2 or len(fp) != k or z.ndim != 2 or not len(z) or z.shape[1] != fp.shape[1]:
        raise ValueError('Inconsistent fingerprint or spectrum shape')
    if not same[0] or same.shape != (k,) or min(fp.sum(1)) <= 0 or not np.isfinite(z).all():
        raise ValueError('Missing candidate features')
    ch = np.asarray(channels, np.float64)
    if ch.ndim != 2 or len(ch) != k or ch.shape[1] < 8 or not np.isfinite(ch).all():
        raise ValueError('Expected complete normalized channel columns')
    # A signal may have several nearly identical supporters. Use both the vote and its size.
    diff = ch - ch[0]
    rank = np.arange(1., k+1)
    freq = fp.sum(1)
    overlap = fp @ fp[0]
    sim = overlap / np.maximum(1., freq + freq[0] - overlap)
    lead = np.zeros(k)
    lead[0] = 1.
    columns = dict(log_prior=-np.log(rank), first=lead, inverse=1./rank,
                   same=same.astype(float), similarity=sim, signal=np.asarray(signal),
                   vote=np.sign(diff).mean(1), median=np.median(ch, axis=1),
                   consensus=np.quantile(ch, .20, axis=1),
                   forward=iso_z(ch[:, 8:].mean(1)) if ch.shape[1] > 8 else np.zeros(k),
                   top_support=(ch >= ch.max(0)-1e-8).mean(1))
    # The common bits of an isomer group carry no information for ordering that group.
    # Compare only features gained or lost relative to the first candidate, accounting
    # for the different numbers of discriminative bits and treating spectra separately.
    mean = z.mean(0)
    shared = fp * fp[0]
    gained, lost = fp - shared, fp[0] - shared
    ng, nl = gained.sum(1), lost.sum(1)
    p = 1./(1.+np.exp(-np.clip(mean, -35., 35.)))
    dot = fp @ p
    signed = fp @ z.T / np.sqrt(freq[:, None])
    unit = iso_z(signed)
    normalized = z / np.maximum(z.std(1, keepdims=True), 1e-8)
    contrast = ((gained @ normalized.T)/np.maximum(1., ng[:, None]) -
                (lost @ normalized.T)/np.maximum(1., nl[:, None]))
    # One-sided set inclusion has no two-sided mean contrast. Its log-odds still apply.
    contrast[(ng == 0) | (nl == 0)] = 0.
    contrast *= np.sqrt((ng * nl / np.maximum(1., ng+nl))[:, None])
    columns.update(fp_cos=iso_z(signed.mean(1)), fp_tan=iso_z(dot/np.maximum(1., freq+p@p-dot)),
                   fp_worst=unit.min(1), fp_best=unit.max(1),
                   fp_contrast=iso_z(contrast.mean(1)), fp_confirm=iso_z(contrast.min(1)),
                   fp_odds=iso_z(((gained-lost) @ mean)/np.sqrt(np.maximum(1., ng+nl))),
                   fp_unique=iso_z((gained @ p-lost @ p)/np.sqrt(np.maximum(1., ng+nl))))
    x = np.column_stack(list(columns.values()))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite isomer features')
    return tuple(columns), x


def iso_order(features, names, weights, same, base_order, margin, locked=False, swap_only=False):
    """Protect the upstream choice on lock and only allow same-formula challenges."""
    base = list(map(int, base_order))
    if locked or len(base) < 3:
        return base
    if sorted(base) != list(range(len(base))) or base[0] != 0 or not same[0]:
        raise ValueError('Candidate map changed')
    if set(weights) - set(names):
        raise ValueError('Unknown feature in weights')
    scores = features @ np.array([weights.get(n, 0.) for n in names])
    if scores.shape != (len(base),) or not np.isfinite(scores).all():
        raise ValueError('Invalid choice scores')
    scores[0] += margin
    first = max((i for i in base if same[i]), key=lambda i: scores[i])
    if swap_only:
        pos = base.index(first)
        base[0], base[pos] = base[pos], base[0]
        return base
    return [first] + sorted((i for i in base if i != first), key=lambda i: -scores[i])
