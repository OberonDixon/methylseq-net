"""
Per-epoch random state, so that the random draws of an epoch depend only on (seed, epoch) and not on how the run got there.

Lightning does not save random number generator state in checkpoints, and after a restart seed_everything puts every generator back at the
start of its stream. A run resumed at epoch N would then repeat the augmentation and sampling draws of epoch 0. Instead, the random state is
derived from (seed, epoch) at the start of every epoch, so an interrupted and resumed run draws exactly what an uninterrupted one would.

Two parts are needed, because Lightning builds the dataloader iterator of the first epoch of a fit (the one resumed from a checkpoint, too)
BEFORE the on_train_epoch_start hook runs:
- EpochSeededDataLoader seeds its own generator, from which the dataloader workers get their seeds, whenever an iterator is created;
- EpochReseed seeds the random state of the main process (python, numpy, torch on CPU and GPU) at the start of every training epoch.

Known limit: with num_workers=0 the first batch of a fit is fetched before on_train_epoch_start, so on the first epoch after a resume it is drawn
from the state set by seed_everything instead.
"""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import Callback


def training_epoch(trainer):
    """The index of the training epoch that is running or about to run (the number of epochs processed so far)."""
    return trainer.fit_loop.epoch_progress.current.processed


def derive_epoch_seed(seed, epoch):
    """A 32-bit seed that is a well-mixed function of (seed, epoch)."""
    return int(np.random.SeedSequence([int(seed), int(epoch)]).generate_state(1)[0])


def seed_main_process(seed, epoch):
    """Seed python, numpy and torch (all devices) with the seed of the given epoch."""
    epoch_seed = derive_epoch_seed(seed, epoch)
    random.seed(epoch_seed)
    np.random.seed(epoch_seed)
    torch.manual_seed(epoch_seed)  # also seeds all CUDA devices
    return epoch_seed


class EpochReseed(Callback):
    """Reseed the random state of the main process at the start of every training epoch from (seed, epoch)."""

    def __init__(self, seed):
        self.seed = seed

    def on_train_epoch_start(self, trainer, pl_module):
        seed_main_process(self.seed, training_epoch(trainer))


class EpochSeededDataLoader(DataLoader):
    """
    A DataLoader whose workers are seeded from (seed, epoch): every time an iterator is created, its generator is reseeded for the epoch
    given by epoch_fn(). The worker seeds are drawn from this generator, not from the global torch generator, so creating an iterator does not
    disturb the random state of the main process.

    Args:
        seed: base seed of the run
        epoch_fn: callable returning the index of the epoch whose iterator is being created
    """

    def __init__(self, *args, seed, epoch_fn, **kwargs):
        kwargs.setdefault('generator', torch.Generator())
        super().__init__(*args, **kwargs)
        self.seed = seed
        self.epoch_fn = epoch_fn

    def __iter__(self):
        self.generator.manual_seed(derive_epoch_seed(self.seed, self.epoch_fn()))
        return super().__iter__()
