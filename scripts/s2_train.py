"""Train the S2 spectrum-candidate scorer with same-mass hard negatives.

Validation is identity-disjoint: every enveda-np-examples molecule (timsTOF natural products, the closest
library to the hidden test) plus a hash-stable 2% of other identities are removed from training, from
negative sampling, and evaluated against ALL unified-table structures within +-10 ppm of the truth mass.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_model import FP_DIM, S2Model, default_cfg  # noqa: E402

S2 = Path(os.environ.get('S2_DIR', 'C:/Users/ak612/casmi_work/s2'))
PPM_WIN = 10.0


def h01(key):
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class Data:
    def __init__(self, holdout_frac=0.02, max_ppm_err=30.0, n_neg_store=48):
        t0 = time.time()
        self.meta = pd.read_parquet(S2 / 'meta.parquet')
        mols = pd.read_parquet(S2 / 'mols.parquet')
        self.um = pd.read_parquet(S2 / 'umols.parquet')
        self.libs = json.loads((S2 / 'libs.json').read_text())
        self.off = np.load(S2 / 'ufp_off.npy')
        self.fidx = np.load(S2 / 'ufp_idx.npy')
        self.fcnt = np.load(S2 / 'ufp_cnt.npy')
        key2u = dict(zip(self.um.key14, self.um.uidx))
        mol2u = np.array([key2u.get(k, -1) for k in mols.inchikey14], dtype=np.int64)
        self.meta['uidx'] = mol2u[self.meta.mol_idx.values]
        self.meta = self.meta[self.meta.uidx >= 0].reset_index(drop=True)
        panel_lib = self.libs['enveda-np-examples']
        panel_u = set(self.meta.uidx[self.meta.lib_id == panel_lib])
        rand_u = {u for u, k in zip(self.um.uidx, self.um.key14) if h01(k) < holdout_frac}
        self.panel_u = panel_u
        self.hold_u = panel_u | (rand_u & set(self.meta.uidx))
        is_hold = self.meta.uidx.isin(self.hold_u).values
        ok_err = ~(self.meta.ppm_err.abs() > max_ppm_err).values
        self.train_rows = np.flatnonzero(~is_hold & ok_err)
        n_spec = self.meta.uidx.value_counts()
        w = 1.0 / np.sqrt(n_spec.reindex(self.meta.uidx.values[self.train_rows]).values)
        self.train_p = w / w.sum()
        mass = self.um.mass.values
        allowed = ~self.um.uidx.isin(self.hold_u).values
        self.neg_pool = np.flatnonzero(allowed)
        order = self.neg_pool[np.argsort(mass[self.neg_pool], kind='stable')]
        sm = mass[order]
        train_u = np.unique(self.meta.uidx.values[self.train_rows])
        pos = np.searchsorted(sm, mass[train_u])
        span = np.arange(-n_neg_store - 2, n_neg_store + 3)
        cand = np.clip(pos[:, None] + span[None], 0, len(sm) - 1)
        cu = order[cand]
        dm = np.abs(sm[cand] - mass[train_u][:, None])
        dm[cu == train_u[:, None]] = np.inf
        pick = np.argsort(dm, axis=1, kind='stable')[:, :n_neg_store]
        self.neg = np.full((len(self.um),), -1, dtype=np.int64)
        self.neg_tab = np.take_along_axis(cu, pick, 1).astype(np.int64)
        self.neg_row = {int(u): i for i, u in enumerate(train_u)}
        self.neg_row_arr = np.full(len(self.um), -1, dtype=np.int64)
        self.neg_row_arr[train_u] = np.arange(len(train_u))
        print(f'data: spectra {len(self.meta)} train {len(self.train_rows)} train mols {len(train_u)} '
              f'holdout mols {len(self.hold_u)} (panel {len(panel_u)}) neg pool {len(self.neg_pool)} '
              f'{time.time() - t0:.0f}s', flush=True)

    def fp_sparse(self, u):
        u = np.asarray(u, dtype=np.int64)
        st, en = self.off[u], self.off[u + 1]
        ln = en - st
        rows = np.repeat(np.arange(len(u)), ln)
        base = np.repeat(st - (np.cumsum(ln) - ln), ln)
        flat = base + np.arange(ln.sum())
        return rows, self.fidx[flat].astype(np.int64), np.log1p(self.fcnt[flat].astype(np.float32))

    def eval_sets(self, n_random=1500, seed=0):
        mass = self.um.mass.values
        order = np.argsort(mass, kind='stable')
        sm = mass[order]
        rng = np.random.default_rng(seed)
        panel_lib = self.libs['enveda-np-examples']
        hm = self.meta[self.meta.uidx.isin(self.hold_u)]
        sets = []
        rand_u = sorted(self.hold_u - self.panel_u)
        rand_u = list(rng.choice(rand_u, size=min(n_random, len(rand_u)), replace=False))
        for group, us in (('panel', sorted(self.panel_u)), ('random', rand_u)):
            for u in us:
                if group == 'panel':
                    rows = hm.index[(hm.uidx == u) & (hm.lib_id == panel_lib)].values
                else:
                    rows = hm.index[hm.uidx == u].values
                    if len(rows) > 4:
                        rows = rng.choice(rows, 4, replace=False)
                if not len(rows):
                    continue
                m = mass[u]
                tol = m * PPM_WIN * 1e-6
                a, b = np.searchsorted(sm, m - tol), np.searchsorted(sm, m + tol, side='right')
                cands = order[a:b]
                sets.append(dict(group=group, uidx=int(u), rows=np.asarray(rows), cands=cands))
        return sets


class BatchStream(torch.utils.data.IterableDataset):
    def __init__(self, data, batch, n_hard, seed):
        self.d, self.batch, self.n_hard, self.seed = data, batch, n_hard, seed
        self.peaks = None

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 1000)
        if self.peaks is None:
            self.peaks = np.load(S2 / 'peaks.npy', mmap_mode='r')
        d, meta = self.d, self.d.meta
        while True:
            stream = rng.choice(d.train_rows, size=self.batch * 200, p=d.train_p)
            for s in range(0, len(stream), self.batch):
                rows = np.sort(stream[s:s + self.batch])
                yield self.make(rows, rng)

    def make(self, rows, rng):
        d, meta = self.d, self.d.meta
        pk = np.asarray(self.peaks[rows])
        m = meta.iloc[rows]
        u = m.uidx.values.astype(np.int64)
        ce = m.ce_ev.values
        known = np.isfinite(ce)
        metav = np.stack([m.precursor_mz.values / 1000, np.where(known, np.clip(ce, 0, 300), 0) / 100,
                          known.astype(np.float64), np.minimum(m.n_ce.values, 8) / 4,
                          m.polarity.values.astype(np.float64)], 1).astype(np.float32)
        nr = d.neg_row_arr[u]
        cols = rng.integers(0, d.neg_tab.shape[1], size=(len(u), self.n_hard))
        neg = d.neg_tab[nr[:, None], cols]
        allu = np.concatenate([u, neg.reshape(-1)])
        r, c, v = d.fp_sparse(allu)
        return dict(mz=torch.from_numpy(pk[:, :, 0].copy()), it=torch.from_numpy(pk[:, :, 1].copy()),
                    n=torch.from_numpy(m.n_peaks.values.astype(np.int64)),
                    prec=torch.from_numpy(m.precursor_mz.values.astype(np.float32)),
                    meta=torch.from_numpy(metav), adduct=torch.from_numpy(m.adduct_id.values.astype(np.int64)),
                    inst=torch.from_numpy(m.inst_class.values.astype(np.int64)),
                    u=torch.from_numpy(u), n_mol=len(allu), fr=torch.from_numpy(r), fc=torch.from_numpy(c),
                    fv=torch.from_numpy(v))


def dense_fp(b, dev):
    x = torch.zeros(b['n_mol'], FP_DIM, device=dev)
    x[b['fr'].to(dev), b['fc'].to(dev)] = b['fv'].to(dev)
    return x


def spec_batch_to(b, dev):
    return (b['mz'].to(dev), b['it'].to(dev), b['n'].to(dev), b['prec'].to(dev), b['meta'].to(dev),
            b['adduct'].to(dev), b['inst'].to(dev))


@torch.no_grad()
def evaluate(model, data, sets, peaks, dev, max_cands=3000):
    model.eval()
    allc = np.unique(np.concatenate([s['cands'] for s in sets]))
    emb = {}
    fpb = {}
    for st in range(0, len(allc), 4096):
        u = allc[st:st + 4096]
        r, c, v = data.fp_sparse(u)
        x = torch.zeros(len(u), FP_DIM, device=dev)
        x[torch.from_numpy(r).to(dev), torch.from_numpy(c).to(dev)] = torch.from_numpy(v).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e = model.encode_molecules(x).float()
        for i, uu in enumerate(u):
            emb[int(uu)] = e[i]
            fpb[int(uu)] = (x[i] > 0)
    meta = data.meta
    out = []
    for s in sets:
        rows = s['rows']
        pk = torch.from_numpy(np.asarray(peaks[np.sort(rows)])).to(dev)
        m = meta.iloc[np.sort(rows)]
        ce = m.ce_ev.values
        known = np.isfinite(ce)
        metav = torch.tensor(np.stack([m.precursor_mz.values / 1000, np.where(known, np.clip(ce, 0, 300), 0) / 100,
                                       known.astype(np.float64), np.minimum(m.n_ce.values, 8) / 4,
                                       m.polarity.values.astype(np.float64)], 1), dtype=torch.float32, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, p = model.encode_spectra(pk[:, :, 0], pk[:, :, 1], torch.tensor(m.n_peaks.values, device=dev),
                                        torch.tensor(m.precursor_mz.values, dtype=torch.float32, device=dev), metav,
                                        torch.tensor(m.adduct_id.values, device=dev),
                                        torch.tensor(m.inst_class.values, device=dev))
        z, p = z.float(), p.float()
        cands = s['cands'][:max_cands]
        if s['uidx'] not in set(cands.tolist()):
            continue
        E = torch.stack([emb[int(c)] for c in cands])
        B = torch.stack([fpb[int(c)] for c in cands]).float()
        cos = z @ E.T
        lsp, lsn = F.logsigmoid(p), F.logsigmoid(-p)
        fpll = lsp @ B.T + lsn @ (1 - B).T
        scale = model.logit_scale.exp().clamp(max=100)
        scores = dict(cos=cos.mean(0), lsm=F.log_softmax(scale * cos, -1).sum(0),
                      fp=fpll.mean(0), mix=F.log_softmax(scale * cos, -1).sum(0) + 0.02 * fpll.sum(0))
        ti = int(np.flatnonzero(cands == s['uidx'])[0])
        rec = dict(group=s['group'], n_cands=len(cands))
        for k, v in scores.items():
            rank = int((v > v[ti]).sum().item()) + 1
            rec[k] = rank
        out.append(rec)
    model.train()
    df = pd.DataFrame(out)
    res = {}
    for g, gd in df.groupby('group'):
        r = {'n': len(gd), 'median_cands': float(gd.n_cands.median())}
        for k in ('cos', 'lsm', 'fp', 'mix'):
            rk = gd[k].values
            r[k] = dict(mrr25=float(np.where(rk <= 25, 1 / rk, 0).mean()), top1=float((rk == 1).mean()),
                        top5=float((rk <= 5).mean()))
        res[g] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=60000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--hard', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--aux', type=float, default=0.5)
    ap.add_argument('--eval_every', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--out', default=str(S2 / 'run1'))
    ap.add_argument('--cfg', default='{}')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--n_eval_random', type=int, default=1500)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = 'cuda'
    data = Data()
    cfg = default_cfg(**json.loads(args.cfg))
    model = S2Model(cfg).to(dev)
    print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', cfg, flush=True)
    sets = data.eval_sets(n_random=args.n_eval_random)
    print('eval sets', len(sets), 'median cands', float(np.median([len(s['cands']) for s in sets])), flush=True)
    peaks = np.load(S2 / 'peaks.npy', mmap_mode='r')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    ds = BatchStream(data, args.batch, args.hard, seed=1)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.workers,
                                     persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    it = iter(dl)
    hist = []
    t0 = time.time()
    tl = 0.0
    ta = 0.0
    best = -1
    for step in range(1, args.steps + 1):
        b = next(it)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, p = model.encode_spectra(*spec_batch_to(b, dev))
            x = dense_fp(b, dev)
            m = model.encode_molecules(x)
        z, p, m = z.float(), p.float(), m.float()
        bs = z.shape[0]
        pos, neg = m[:bs], m[bs:].view(bs, args.hard, -1)
        scale = model.logit_scale.exp().clamp(max=100)
        u = b['u'].to(dev)
        inb = scale * z @ pos.T
        dup = (u[:, None] == u[None, :]) & ~torch.eye(bs, dtype=torch.bool, device=dev)
        inb = inb.masked_fill(dup, -1e4)
        hard = scale * torch.einsum('bd,bhd->bh', z, neg)
        logits = torch.cat([inb, hard], 1)
        tgt = torch.arange(bs, device=dev)
        l_nce = F.cross_entropy(logits, tgt)
        l_fp = F.binary_cross_entropy_with_logits(p, (x[:bs] > 0).float())
        loss = l_nce + args.aux * l_fp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tl += l_nce.item()
        ta += (logits.argmax(1) == tgt).float().mean().item()
        if step % 200 == 0:
            el = time.time() - t0
            print(f'step {step} nce {tl / 200:.4f} acc {ta / 200:.3f} fp {l_fp.item():.4f} '
                  f'scale {scale.item():.1f} lr {sched.get_last_lr()[0]:.2e} {el / step:.3f}s/step', flush=True)
            hist.append(dict(step=step, nce=tl / 200, acc=ta / 200))
            tl = ta = 0.0
            if args.bench and step >= 400:
                return
        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(model, data, sets, peaks, dev)
            print('EVAL', step, json.dumps(res), flush=True)
            hist.append(dict(step=step, eval=res))
            score = res['random']['lsm']['mrr25']
            ck = dict(cfg=cfg, state_dict=model.state_dict(), step=step, eval=res)
            torch.save(ck, out / 'last.pt')
            if score > best:
                best = score
                torch.save(ck, out / 'best.pt')
            (out / 'history.json').write_text(json.dumps(hist, indent=1))


if __name__ == '__main__':
    main()
