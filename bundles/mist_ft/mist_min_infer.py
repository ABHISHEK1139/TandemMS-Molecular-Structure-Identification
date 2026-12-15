"""Standalone MIST fingerprint inference with no pytorch_lightning dependency.

The Kaggle image ships torch but not pytorch_lightning, and code competitions have
no internet, so `mist.models.base` (which imports pl) cannot be imported as-is.
MistNet only needs pl.LightningModule as a base class at inference time; the
loggers/callbacks are used exclusively by train(). This module installs minimal
stubs into sys.modules before importing mist, which removes the dependency without
touching MIST's numerical code.

Verified by reproducing the existing prediction file exactly (see __main__).

Usage:
    from mist_min_infer import load_model, predict_folder
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch


def _install_pl_stubs() -> None:
    """Minimal pytorch_lightning surface used at import/definition time."""
    if "pytorch_lightning" in sys.modules:
        return

    pl = types.ModuleType("pytorch_lightning")

    class LightningModule(torch.nn.Module):
        @property
        def device(self):
            try:
                return next(self.parameters()).device
            except StopIteration:
                return torch.device("cpu")

        def log(self, *a, **k):
            pass

        def log_dict(self, *a, **k):
            pass

        def save_hyperparameters(self, *a, **k):
            pass

        def print(self, *a, **k):
            pass

    pl.LightningModule = LightningModule
    pl.LightningDataModule = LightningModule
    pl.Trainer = type("Trainer", (), {"__init__": lambda self, *a, **k: None})
    pl.seed_everything = lambda *a, **k: None

    loggers = types.ModuleType("pytorch_lightning.loggers")
    for n in ("WandbLogger", "TensorBoardLogger", "CSVLogger", "MLFlowLogger"):
        setattr(loggers, n, type(n, (), {}))
    pl.loggers = loggers

    callbacks = types.ModuleType("pytorch_lightning.callbacks")
    pl.callbacks = callbacks

    es = types.ModuleType("pytorch_lightning.callbacks.early_stopping")
    es.EarlyStopping = type("EarlyStopping", (), {"__init__": lambda self, *a, **k: None})
    lm = types.ModuleType("pytorch_lightning.callbacks.lr_monitor")
    lm.LearningRateMonitor = type("LearningRateMonitor", (), {"__init__": lambda self, *a, **k: None})
    mc = types.ModuleType("pytorch_lightning.callbacks.model_checkpoint")
    mc.ModelCheckpoint = type("ModelCheckpoint", (), {"__init__": lambda self, *a, **k: None})

    utilities = types.ModuleType("pytorch_lightning.utilities")
    utilities.__path__ = []
    seed = types.ModuleType("pytorch_lightning.utilities.seed")
    seed.seed_everything = lambda *a, **k: None
    rank_zero = types.ModuleType("pytorch_lightning.utilities.rank_zero")

    def rank_zero_only(fn):
        return fn

    rank_zero.rank_zero_only = rank_zero_only
    rank_zero.rank_zero_warn = lambda *a, **k: None
    pl.utilities = utilities
    utilities.seed = seed
    utilities.rank_zero = rank_zero

    sys.modules.update({
        "pytorch_lightning": pl,
        "pytorch_lightning.loggers": loggers,
        "pytorch_lightning.callbacks": callbacks,
        "pytorch_lightning.callbacks.early_stopping": es,
        "pytorch_lightning.callbacks.lr_monitor": lm,
        "pytorch_lightning.callbacks.model_checkpoint": mc,
        "pytorch_lightning.utilities": utilities,
        "pytorch_lightning.utilities.seed": seed,
        "pytorch_lightning.utilities.rank_zero": rank_zero,
    })


def load_model(ckpt_path: str, repo_src: str, device: str = "cpu"):
    """Build MistNet from a checkpoint's own hyperparameters."""
    _install_pl_stubs()
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)

    from mist.models import base  # noqa: E402

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kwargs = dict(ck["hyper_parameters"])
    kwargs.pop("save_dir", None)
    model = base.build_model(**kwargs)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    return model, kwargs


def predict_folder(model, kwargs, labels_file: str, spec_folder: str,
                   subform_folder: str, device: str = "cpu"):
    """Return (names, probs) for every spectrum in spec_folder."""
    from mist.data import datasets, featurizers  # noqa: E402

    kwargs = dict(kwargs)
    kwargs.update({
        "labels_file": labels_file,
        "spec_folder": spec_folder,
        "subform_folder": subform_folder,
        "max_count": None,
        "allow_none_smiles": True,
        "mol_features": "none",
        "spec_features": model.spec_features(mode="test"),
        "num_workers": 0,
        "prog_bars": False,
    })

    paired = featurizers.get_paired_featurizer(**kwargs)
    pairs = datasets.get_paired_spectra(**kwargs)
    pairs = list(zip(*pairs))
    ds = datasets.SpectraMolDataset(spectra_mol_list=pairs, featurizer=paired, **kwargs)
    with torch.no_grad():
        preds = model.encode_all_spectras(ds, no_grad=True, **kwargs).cpu().numpy()
    names = [s.get_spec_name() for s, _ in pairs]
    return names, preds


if __name__ == "__main__":
    import pickle

    root = Path(__file__).resolve().parents[1]
    mist_dir = root / "temp_probe" / "mist"
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(
        mist_dir / "train_set/ft_run/split_pos/best.ckpt"
    )
    cohort = sys.argv[2] if len(sys.argv) > 2 else "weak"

    model, kw = load_model(ckpt, str(mist_dir / "repo" / "src"))
    names, preds = predict_folder(
        model, kw,
        labels_file=str(mist_dir / cohort / f"{cohort}_labels.tsv"),
        spec_folder=str(mist_dir / cohort / "ms"),
        subform_folder=str(mist_dir / cohort / "subforms"),
    )
    print(f"predicted {len(names)} spectra, shape {preds.shape}")

    # compare against the reference file produced through the full MIST path
    ref = mist_dir / cohort / f"fp_preds_ft" / f"fp_preds_casmi_{cohort}_ft.p"
    if ref.exists():
        d = pickle.load(open(ref, "rb"))
        ref_map = dict(zip(d["names"], np.asarray(d["preds"])))
        common = [n for n in names if n in ref_map]
        if common:
            a = np.stack([preds[names.index(n)] for n in common])
            b = np.stack([ref_map[n] for n in common])
            print(f"compared {len(common)} spectra, max abs diff = {np.abs(a-b).max():.3e}")
