"""Frozen D2-only ranker. Appended to the pinned feature and network definitions at export."""


class Choice79:
    def __init__(self, path):
        import lightgbm as lgb
        import numpy as np
        import torch
        with np.load(path, allow_pickle=False) as saved:
            self.a = {k:saved[k] for k in saved.files}
        self.boost = [lgb.Booster(model_str=self.a[name].tobytes().decode()) for name in ('rk', 'cl')]
        self.models = []
        for seed in range(5):
            prefix = f'net{seed}_'
            net = SetRankerNet().eval()
            net.load_state_dict({k[len(prefix):]:torch.from_numpy(v) for k,v in self.a.items() if k.startswith(prefix)})
            self.models.append(net)

    def scale(self, x, name):
        import numpy as np
        a = self.a
        return (np.where(np.isnan(x), a[name+'med'], x)-a[name+'mu'])/a[name+'sd']

    def score(self, x, edges):
        import numpy as np
        import torch
        a = self.a
        if x.shape[1] != 79 or edges.shape != (len(x),len(x),3) or len(x) < 3:
            raise ValueError('Misaligned candidate list')
        trees = [b.predict(x, num_threads=1) for b in self.boost]
        sigmoid = lambda v: 1./(1.+np.exp(-np.clip(v,-60.,60.)))
        lr = sigmoid(self.scale(x,'lr') @ a['lr_w'] + a['lr_b'])
        h = self.scale(x,'mp')
        for j in range(3):
            h = h @ a[f'mp_w{j}'] + a[f'mp_b{j}']
            if j < 2:
                h = np.maximum(0., h)
        tab = .35*_z(trees[0]) + .35*_z(trees[1]) + .15*_z(lr) + .15*_z(sigmoid(h[:,0]))
        with torch.inference_mode():
            xx = torch.from_numpy(self.scale(x, 'net').astype(np.float32))[None]
            ee = torch.from_numpy(edges.astype(np.float32))[None]
            st = np.mean([m(xx,ee).numpy() for m in self.models], axis=0, dtype=np.float64)
        score = .75*tab + .25*_z(st)
        if score.shape != (len(x),) or not np.isfinite(score).all():
            raise ValueError('Invalid model scores')
        return score


def choice79_list(model, top, scores8, scores4, fps, raw, merged, tags):
    """Mirror the cached D2 aggregate and retain separate adduct and energy groups."""
    import numpy as np
    if len(raw) != len(tags) or not len(raw) or not len(merged):
        raise ValueError('Unmatched spectra or missing polarity merge')
    v = (.5*(raw.mean(0) + merged.mean(0))).astype(np.float64)
    f = np.asarray(fps, np.float64)
    p = 1./(1.+np.exp(-np.clip(v, -20.,20.)))
    dot = f @ p
    tan = dot/np.maximum(1e-9, f.sum(1) + p@p - dot)
    cos = (f @ v)/np.sqrt(np.maximum(1., f.sum(1)))
    e1 = compute_d2_e1_from_logits(tags, raw, f, np.ones(len(top),bool))
    x, _, edges = build_features_v2(top, np.asarray(scores8,np.float32), np.asarray(scores4,np.float32),
                                   tan.astype(np.float32), cos.astype(np.float32), d2_e1=e1)
    pred = model.score(x, edges)
    pred[0] += .35
    return np.argsort(-pred,kind='stable').tolist()
