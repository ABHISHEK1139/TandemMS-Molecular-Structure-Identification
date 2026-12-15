"""Generate per-spectrum DreamsFP predictions from the measured NP queries.

The training split, truth and reference library never enter the predictor. The
sidecar only restores acquisition settings dropped by the original export.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_iter17_np import checked, digest, inputs
from scripts.score_iter17_tail import CODE, FEATURES

DIR = ROOT / 'artifacts/isomer_choice_20261214'
META = ROOT / 'artifacts/scratch/np_gate_per_spec_meta.json'
META_SHA = '3bf5dc6c9d341e89c0e968e7b5d48c9354eb16270582d01b9a2be4a3d3626edd'
DREAMS = ROOT / 'artifacts/ref_datasets/dreamsfp_d2'
WEIGHTS_SHA = '262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6'
MODULE_SHA = '5c09c3d22e8d2c09678b796cb1d57a449442437847e094f49f6ed2619a73a83c'


def spectrum_meta(specs):
    info = checked(META, META_SHA)
    assert info['stats']['unmatched'] == info['stats']['matched_tie'] == 0
    out = {}
    for key, query in specs.items():
        meta = info['by_raw_key14'][key]
        assert meta['included_in_primary_metrics']
        for i, (s, m) in enumerate(zip(query, meta['spectra'], strict=True)):
            assert m['spec_ordinal'] == i and s['adduct'] == m['adduct']
            assert abs(m['precursor_mz'] - s['precursor_mz']) < 1e-4
            assert (m['ionization_mode'] == 'positive') == s['adduct'].endswith('+')
        out[key] = meta['spectra']
    return out


def single_logits(items, module_path, checkpoint, collate, device):
    # DreaMS by Bushuiev et al. (2025), Zenodo 10997887, CC BY 4.0.
    # DreamsFP D2 fine-tuning and port by ahmedberatozer, MIT.
    import hashlib
    import importlib.util
    import torch

    for path, expected in [(module_path, MODULE_SHA), (checkpoint, WEIGHTS_SHA)]:
        with open(path, 'rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError('Unexpected DreamsFP dependency ' + str(path))
    spec = importlib.util.spec_from_file_location('_isomer_dreams', module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net = module.dreams_fp_from_ckpt(ck, device=device)
    del ck
    if str(device).startswith('cuda'):
        net.backbone.cfg.fourier_fp32 = True
        net.backbone.cfg.attn_fp32 = torch.cuda.get_device_capability()[0] < 8
        for attention in net.backbone.transformer_encoder.atts:
            attention.fp32 = net.backbone.cfg.attn_fp32
    with torch.inference_mode():
        pieces = [net(*collate(items[i:i+24], device))[0].float().cpu().numpy()
                  for i in range(0, len(items), 24)]
    output = np.concatenate(pieces, axis=0)
    if output.shape != (len(items), 10226) or not np.isfinite(output).all():
        raise ValueError('Incomplete DreamsFP output')
    return output


def generate(path):
    import torch
    if path.exists():
        raise FileExistsError(path)
    if not torch.cuda.is_available():
        raise RuntimeError('Use the project CUDA environment')
    for p, sha in FEATURES.items():
        if digest(p.read_bytes()) != sha:
            raise ValueError(p)
    sys.path.insert(0, str(CODE))
    from casmi import chem, fpnet6
    _, specs = inputs()
    meta = spectrum_meta(specs)
    keys, ordinals, items = [], [], []
    for key in sorted(specs):
        for i, s in enumerate(specs[key][:16]):
            m = meta[key][i]
            pm, pi = fpnet6.prep_peaks(s['mz'], s['intensity'], s['precursor_mz'])
            if not len(pm):
                continue
            ce = np.asarray(m['collision_energy_ev'], dtype=float)
            ce = ce[np.isfinite(ce)]
            keys.append(key)
            ordinals.append(i)
            items.append(dict(mz=pm, it=pi, prec=s['precursor_mz'], adduct_ix=chem.adduct_index(s['adduct']),
                              ce=float(np.clip(ce.mean(), 0., 500.)) if len(ce) else 0.,
                              ce_known=float(len(ce) > 0), n_merged=1.,
                              mode=1. if m['ionization_mode'] == 'positive' else -1.))
    print('Spectra', len(items), 'CE available', int(sum(it['ce_known'] for it in items)), flush=True)
    logits = single_logits(items, DREAMS/'dreams_model.py', DREAMS/'dreamsfp_d2.pt', fpnet6.collate, 'cuda')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez(f, qks=np.array(keys), sis=np.array(ordinals), logits=logits, meta=META_SHA,
                 checkpoint=WEIGHTS_SHA, code=digest(Path(__file__).read_bytes()))
    print('SHA256', digest(path.read_bytes()), 'peak MiB', torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIR/'energy.npz')
    generate(parser.parse_args().output)
