import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset
from lightning.pytorch import Trainer, LightningModule, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.fabric.utilities.seed import pl_worker_init_function

from methylseqnet.datamodule import MethylSeqDataModule
from methylseqnet.reproducibility import EpochReseed, EpochSeededDataLoader, derive_epoch_seed
from methylseqnet.train import DETERMINISTIC_MODES


class RandomDraws(Dataset):
    """Each sample is made of draws from python's and torch's random generators, as the augmentations do inside the workers."""
    def __len__(self):
        return 8
    def __getitem__(self, idx):
        return torch.tensor([random.random(), torch.rand(1).item(), idx / 8])


def epoch_draws(loader):
    return torch.cat([batch for batch in loader])


def make_loader(epoch, seed=7, num_workers=2):
    return EpochSeededDataLoader(RandomDraws(), batch_size=2, num_workers=num_workers, worker_init_fn=pl_worker_init_function,
                                 seed=seed, epoch_fn=lambda: epoch[0])


def test_derive_epoch_seed_depends_on_seed_and_epoch_only():
    assert derive_epoch_seed(1, 2) == derive_epoch_seed(1, 2)
    assert len({derive_epoch_seed(1, 2), derive_epoch_seed(1, 3), derive_epoch_seed(2, 2)}) == 3
    assert 0 <= derive_epoch_seed(2**32 - 1, 10**6) < 2**32


def test_worker_draws_depend_only_on_seed_and_epoch():
    epoch = [0]
    straight = make_loader(epoch)
    drawn = {}
    for epoch[0] in range(4):
        drawn[epoch[0]] = epoch_draws(straight)
    # a fresh loader that starts at epoch 2, as a run resumed after epoch 1 does, draws the same as the uninterrupted one
    resumed_epoch = [2]
    resumed = make_loader(resumed_epoch)
    assert torch.equal(epoch_draws(resumed), drawn[2])
    resumed_epoch[0] = 3
    assert torch.equal(epoch_draws(resumed), drawn[3])
    assert not torch.equal(drawn[0], drawn[1])
    assert not torch.equal(epoch_draws(make_loader([0], seed=8)), drawn[0])


def test_creating_an_iterator_leaves_the_global_generators_alone():
    loader = make_loader([0])
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    expected = (torch.rand(1), random.random(), np.random.rand())
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    iter(loader)
    assert (torch.rand(1), random.random(), np.random.rand()) == pytest.approx(expected)


class ToyModule(LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 8), nn.Dropout(0.5), nn.Linear(8, 1))
        self.seen = []
    def training_step(self, batch, batch_idx):
        self.seen.append(batch.clone())
        return self.net(batch).pow(2).mean()
    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def toy_datamodule(seed):
    data_module = MethylSeqDataModule(num_workers=2, random_seed=seed)
    data_module.train_dataset_dict = {'toy': None}
    data_module.train_dataset = RandomDraws()
    data_module.setup = lambda stage=None: None  # the toy dataset is set directly; no HDF5 files to open
    return data_module


def fit(max_epochs, seed, root, ckpt_path=None):
    seed_everything(seed, workers=True)
    model = ToyModule()
    trainer = Trainer(
        max_epochs=max_epochs, accelerator='cpu', devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False,
        callbacks=[EpochReseed(seed), ModelCheckpoint(dirpath=root, filename='temp', save_top_k=1, save_on_train_epoch_end=True)],
        default_root_dir=root,
    )
    trainer.fit(model, datamodule=toy_datamodule(seed), ckpt_path=ckpt_path)
    return model


def test_resumed_run_matches_uninterrupted_run():
    root = Path(tempfile.mkdtemp())
    try:
        straight = fit(4, seed=5, root=root / 'straight')
        fit(2, seed=5, root=root / 'interrupted')
        resumed = fit(4, seed=5, root=root / 'interrupted', ckpt_path=root / 'interrupted' / 'temp.ckpt')
        per_epoch = len(straight.seen) // 4
        # the resumed run only saw epochs 2 and 3; those batches, and the dropout masks that shaped the weights, are the uninterrupted run's
        assert len(resumed.seen) == 2 * per_epoch
        assert all(torch.equal(a, b) for a, b in zip(resumed.seen, straight.seen[2 * per_epoch:]))
        for name, value in straight.state_dict().items():
            assert torch.equal(value, resumed.state_dict()[name]), name
        # the seed matters
        other = fit(4, seed=6, root=root / 'other')
        assert not all(torch.equal(a, b) for a, b in zip(other.seen, straight.seen))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_deterministic_modes_map_to_trainer_values():
    assert DETERMINISTIC_MODES == {'off': None, 'warn': 'warn', 'strict': True}
