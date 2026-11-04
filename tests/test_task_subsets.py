"""
data_types_subset and the subsets of PoissonMultinomialLoss refer to the channels of the dataset a batch comes from,
which are positions in that dataset's tensors, so datasets with different layouts each get their own channels.
"""
import pandas as pd
import pytest
import torch
import torch.nn as nn

from methylseqnet.dataset import CompositeDataset
from methylseqnet.losses import PoissonMultinomialLoss
from methylseqnet.model import ConditionedSeqNN


class StubDataset:
    def __init__(self, rows):
        self.df = pd.DataFrame(rows, columns=['channel', 'cell_type', 'data_type'])

    def __len__(self):
        return 1

    def get_io_mappings_df(self):
        return self.df.copy()


# 'Y' is channels 1 and 2 of dataset a, and channels 0 and 1 of dataset b
A = [(0, 0, 'X'), (1, 0, 'Y'), (2, 0, 'Y')]
B = [(0, 0, 'Y'), (1, 0, 'Y')]
NUM_CHANNELS = {'a': 3, 'b': 2}


def make_model(data_types_subset=None, subsetted=True):
    """A model with the io_mappings bookkeeping and loss only; forward returns the predictions given in the batch."""
    model = ConditionedSeqNN.__new__(ConditionedSeqNN)
    nn.Module.__init__(model)
    model.out_tracks = 5
    model.prediction_criterion = PoissonMultinomialLoss(subsetted=subsetted, subsets=None)
    model.data_types_subset = data_types_subset
    model.regression = True
    model.conditioning_state_rep_loss_weight = 0
    model.seq_reps_orthogonality_loss_weight = 0
    model.crop_off_output = 0
    model.crop_off_conditioning_input = 0
    model.total_stride = 1
    model.hooked_activations = {}
    model.set_io_mappings(CompositeDataset({'a': StubDataset(A), 'b': StubDataset(B)}).get_io_mappings_str())
    model.forward = lambda sequence, conditioning_state, dataset_key: model.predictions[dataset_key]
    return model


def make_batch(model, dataset_key, seed):
    torch.manual_seed(seed)
    channels = NUM_CHANNELS[dataset_key]
    target = torch.rand(2, 1, channels, 30) * 20 + 1
    mask = torch.rand_like(target) > 0.3
    model.predictions = {dataset_key: torch.rand(2, channels, 30) * 20 + 1}
    return {
        'sequence': torch.zeros(2, 1, 4, 30), 'conditioning_state': torch.zeros(2, 1, 1, 3, 30),
        'target': target, 'mask': mask, 'dataset_key': [dataset_key] * 2,
    }, target[:, 0], mask[:, 0]


def test_loss_subsets_are_those_of_each_dataset():
    model = make_model()
    assert model.loss_subsets_per_dataset == {'a': [[0], [1, 2]], 'b': [[0, 1]]}


def test_data_types_subset_mask_selects_the_channels_of_the_dataset():
    model = make_model(data_types_subset={'Y'})
    targets_a, targets_b = torch.zeros(2, 3, 5), torch.zeros(2, 2, 5)
    assert model._data_types_subset_mask(targets_a, 'a')[0, :, 0].tolist() == [False, True, True]
    assert model._data_types_subset_mask(targets_b, 'b')[0, :, 0].tolist() == [True, True]
    assert not make_model(data_types_subset={'X'})._data_types_subset_mask(targets_b, 'b').any()


@pytest.mark.parametrize('dataset_key', ['a', 'b'])
def test_subsetted_loss_in_a_step_uses_the_batch_datasets_channels(dataset_key):
    model = make_model()
    batch, target, mask = make_batch(model, dataset_key, seed=3)
    loss = model._shared_step(batch, 0, None)['loss']             # an IndexError if another dataset's channels were used
    expected = PoissonMultinomialLoss(subsetted=True, subsets=model.loss_subsets_per_dataset[dataset_key])(
        model.predictions[dataset_key], target, mask=mask)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(expected.item(), abs=1e-5)


def test_step_after_a_step_of_the_other_dataset():
    model = make_model()
    for dataset_key, seed in [('a', 1), ('b', 2), ('a', 3), ('b', 4)]:
        batch, target, mask = make_batch(model, dataset_key, seed)
        loss = model._shared_step(batch, 0, None)['loss']
        expected = PoissonMultinomialLoss(subsetted=True, subsets=model.loss_subsets_per_dataset[dataset_key])(
            model.predictions[dataset_key], target, mask=mask)
        assert loss.item() == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize('dataset_key', ['a', 'b'])
def test_data_types_subset_in_a_step_masks_the_other_data_types(dataset_key):
    model = make_model(data_types_subset={'Y'})
    batch, target, mask = make_batch(model, dataset_key, seed=5)
    loss = model._shared_step(batch, 0, None)['loss']
    y_channels = {'a': [1, 2], 'b': [0, 1]}[dataset_key]
    keep = torch.zeros_like(mask)
    keep[:, y_channels] = True
    expected = PoissonMultinomialLoss(subsetted=True, subsets=model.loss_subsets_per_dataset[dataset_key])(
        model.predictions[dataset_key], target, mask=mask & keep)
    assert loss.item() == pytest.approx(expected.item(), abs=1e-5)
