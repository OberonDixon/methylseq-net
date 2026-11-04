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
