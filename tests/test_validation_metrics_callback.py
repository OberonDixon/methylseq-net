"""ValidationMetricsLogger: each dataset's metrics use that dataset's own channels, and the mask of the batch."""
import pandas as pd
import pytest
import torch

from methylseqnet.callbacks import ValidationMetricsLogger
from methylseqnet.metrics import PearsonAcrossPositions, PearsonAcrossTasks

# Two datasets that share the data type 'Y' but lay it out differently: Y is channels 1,2 of 'a' and channels 0,1 of 'b'.
IO_MAPPINGS = pd.DataFrame({
    'dataset_key': ['a', 'a', 'a', 'b', 'b'],
    'channel':     [0, 1, 2, 0, 1],
    'data_type':   ['X', 'Y', 'Y', 'Y', 'Y'],
})


class StubModule:
    data_types_subset = None

    def __init__(self):
        self.logged = {}

    def get_io_mappings_df(self):
        return IO_MAPPINGS

    def targets_from_batch(self, batch):
        return batch['target']

    def mask_from_batch(self, batch):
        return batch['mask']

    def log(self, name, value, **kwargs):
        self.logged[name] = value


def make_batch(dataset_key, num_channels, seed):
    torch.manual_seed(seed)
    target = torch.rand(3, 2, num_channels, 50) * 40 + 6      # (batch, variants, channels, positions)
    prediction = target * 0.8 + torch.randn_like(target) * 3
    mask = torch.rand_like(target) > 0.4
    return {'dataset_key': [dataset_key] * 3, 'target': target, 'mask': mask}, {'predictions': prediction}


def run(callback, module, batches):
    callback.on_validation_epoch_start(None, module)
    for batch, outputs in batches:
        callback.on_validation_batch_end(None, module, outputs, batch, 0)
    callback.on_validation_epoch_end(None, module)


@pytest.mark.parametrize('per_sample', [False, True])
def test_metrics_use_the_channels_and_mask_of_each_dataset(per_sample):
    module = StubModule()
    batch_a, out_a = make_batch('a', 3, seed=1)
    batch_b, out_b = make_batch('b', 2, seed=2)
    callback = ValidationMetricsLogger(metrics_per_sample=per_sample)
    run(callback, module, [(batch_a, out_a), (batch_b, out_b)])      # would raise an IndexError if b used a's channels

    for key, batch, outputs, channels in [('a_X', batch_a, out_a, [0]), ('a_Y', batch_a, out_a, [1, 2]), ('b_Y', batch_b, out_b, [0, 1])]:
        dataset_key, data_type = key.split('_')
        t = batch['target'][..., channels, :]
        p = outputs['predictions'][..., channels, :]
        m = batch['mask'][..., channels, :]
        for cls in (PearsonAcrossPositions, PearsonAcrossTasks):
            logged = module.logged[f"val/{cls.__name__}_across_dataset_{dataset_key}_{data_type}"]
            expected = cls()(t, p, m)
            if torch.isnan(expected):
                assert logged != logged
            else:
                assert logged == pytest.approx(expected.item(), abs=1e-5)
            # and the mask matters
            if data_type == 'Y' and cls is PearsonAcrossPositions:
                assert abs(cls()(t, p).item() - expected.item()) > 1e-6
    if per_sample:
        assert 'val/PearsonAcrossPositions_mean_per_sample_b_Y' in module.logged


# ---- val/mean_pearson, the monitor of the best checkpoint, and which metrics it averages

import warnings

from lightning.pytorch.callbacks import ModelCheckpoint

from methylseqnet.callbacks import MEAN_PEARSON_KEY, expected_pearson_log_keys
from methylseqnet.train import create_callbacks, resolve_checkpoint_monitor


def run_both_datasets(callback, module):
    batch_a, out_a = make_batch('a', 3, seed=1)
    batch_b, out_b = make_batch('b', 2, seed=2)
    run(callback, module, [(batch_a, out_a), (batch_b, out_b)])


def pearson_logged(module):
    return {k: v for k, v in module.logged.items() if k.startswith('val/Pearson') and '_across_dataset_' in k}


def test_mean_pearson_is_the_mean_of_the_logged_across_dataset_pearsons():
    module = StubModule()
    run_both_datasets(ValidationMetricsLogger(), module)
    values = pearson_logged(module)
    assert len(values) == 6                                   # (a_X, a_Y, b_Y) x (positions, tasks)
    finite = [v for v in values.values() if v == v]
    assert module.logged[MEAN_PEARSON_KEY] == pytest.approx(sum(finite) / len(finite), abs=1e-6)
    assert module.logged[MEAN_PEARSON_KEY + '_n'] == len(finite)


def test_mean_pearson_leaves_out_nan_and_counts_what_it_averages():
    module = StubModule()
    batch_a, out_a = make_batch('a', 3, seed=1)
    batch_a['mask'][..., [0], :] = False                      # the X task of 'a' is fully masked, so its metrics are NaN
    callback = ValidationMetricsLogger()
    run(callback, module, [(batch_a, out_a)])
    values = pearson_logged(module)
    assert any(v != v for k, v in values.items() if k.endswith('a_X'))
    finite = [v for v in values.values() if v == v]
    assert module.logged[MEAN_PEARSON_KEY] == pytest.approx(sum(finite) / len(finite), abs=1e-6)
    assert module.logged[MEAN_PEARSON_KEY + '_n'] == len(finite) < len(values)


def test_mean_pearson_warns_when_the_set_it_averages_changes_or_is_empty():
    module = StubModule()
    callback = ValidationMetricsLogger()
    run_both_datasets(callback, module)
    batch_a, out_a = make_batch('a', 3, seed=3)
    batch_a['mask'][..., [0], :] = False
    with pytest.warns(UserWarning, match='not comparable'):
        run(callback, module, [(batch_a, out_a)])
    empty = StubModule()
    batch_a['mask'][...] = False
    with pytest.warns(UserWarning, match='no finite Pearson'):
        run(ValidationMetricsLogger(), empty, [(batch_a, out_a)])
    assert empty.logged[MEAN_PEARSON_KEY] != empty.logged[MEAN_PEARSON_KEY]          # NaN
    assert empty.logged[MEAN_PEARSON_KEY + '_n'] == 0


@pytest.mark.parametrize('kwargs', [
    {},
    {'split_by_target_type': False},
    {'metric_classes': [PearsonAcrossTasks]},
])
def test_expected_keys_are_the_logged_keys(kwargs):
    module = StubModule()
    run_both_datasets(ValidationMetricsLogger(**kwargs), module)
    expected = expected_pearson_log_keys(IO_MAPPINGS, **kwargs)
    assert sorted(expected) == sorted(pearson_logged(module))


def test_expected_keys_follow_the_data_types_subset_and_the_switches():
    assert len(expected_pearson_log_keys(IO_MAPPINGS)) == 6
    assert sorted(expected_pearson_log_keys(IO_MAPPINGS, data_types_subset={'Y'})) == sorted(
        f"val/{c}_across_dataset_{d}_Y" for c in ('PearsonAcrossPositions', 'PearsonAcrossTasks') for d in ('a', 'b'))
    assert expected_pearson_log_keys(IO_MAPPINGS, data_types_subset={'Z'}) == []
    assert expected_pearson_log_keys(IO_MAPPINGS, metrics_across_dataset=False) == []
    assert expected_pearson_log_keys(IO_MAPPINGS, metric_classes=[]) == []
    module = StubModule()
    module.data_types_subset = {'Y'}
    run_both_datasets(ValidationMetricsLogger(), module)
    assert sorted(expected_pearson_log_keys(IO_MAPPINGS, data_types_subset={'Y'})) == sorted(pearson_logged(module))


def test_resolve_checkpoint_monitor():
    keys = ['val/PearsonAcrossTasks_across_dataset_a_X']
    assert resolve_checkpoint_monitor('val/mean_pearson', keys) == 'val/mean_pearson'
    assert resolve_checkpoint_monitor('val/loss', keys) == 'val/loss'
    assert resolve_checkpoint_monitor('val/loss', []) == 'val/loss'
    with pytest.warns(UserWarning, match='monitoring val/loss'):
        assert resolve_checkpoint_monitor('val/mean_pearson', []) == 'val/loss'
    with pytest.raises(ValueError):
        resolve_checkpoint_monitor('val/other', keys)


def test_best_checkpoint_callback_monitors_the_chosen_metric(tmp_path):
    def best(**kwargs):
        callbacks = create_callbacks(model_dir=tmp_path, **kwargs)
        return [c for c in callbacks if isinstance(c, ModelCheckpoint) and c.monitor is not None]
    (default,) = best()
    assert (default.monitor, default.mode) == ('val/mean_pearson', 'max')
    (loss,) = best(checkpoint_monitor='val/loss')
    assert (loss.monitor, loss.mode) == ('val/loss', 'min')
    assert best(no_checkpoints=True) == []
