"""
HaplotypeDifferential (the metric) and HaplotypeDifferentialMetricsLogger (the validation callback): how well the
difference between the two haplotypes is predicted.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from methylseqnet.callbacks import HaplotypeDifferentialMetricsLogger
from methylseqnet.metrics import HaplotypeDifferential


def make_data(seed=0, channels=3, positions=400, batch=None):
    """Non-negative targets (2 haplotypes), predictions that follow the true differential with noise, and a mask."""
    g = torch.Generator().manual_seed(seed)
    shape = (2, channels, positions) if batch is None else (batch, 2, channels, positions)
    targets = torch.rand(shape, generator=g) * 12
    targets[torch.rand(shape, generator=g) < 0.3] = 0          # silent positions, so some haplotypes are one-sided
    predictions = targets * 0.7 + torch.randn(shape, generator=g) * 2
    mask = torch.rand(shape, generator=g) > 0.2
    return targets, predictions, mask


def dense_reference(targets, predictions, mask, min_counts=5, imbalance_threshold=0.5):
    """The definitions applied to whole (2, channels, positions) arrays."""
    t, p, m = targets.double().numpy(), predictions.double().numpy(), mask.numpy()
    rs, strong_n, strong_correct = [], 0, 0
    for c in range(t.shape[1]):
        keep = m[0, c] & m[1, c] & (np.maximum(t[0, c], t[1, c]) > min_counts)
        x, y = (t[0, c] - t[1, c])[keep], (p[0, c] - p[1, c])[keep]
        if keep.sum() > 1 and x.std() > 0 and y.std() > 0:
            rs.append(np.corrcoef(x, y)[0, 1])
        strong = np.abs(x) / (t[0, c][keep] + t[1, c][keep]) >= imbalance_threshold
        strong_n += strong.sum()
        strong_correct += (np.sign(y[strong]) == np.sign(x[strong])).sum()
    return (np.mean(rs) if rs else float('nan')), (strong_correct / strong_n if strong_n else float('nan')), int(strong_n)


@pytest.mark.parametrize('imbalance_threshold', [0.5, 0.9])
def test_metric_matches_the_dense_definitions_across_batches(imbalance_threshold):
    targets, predictions, mask = make_data(1, batch=6)                    # (batch, 2, channels, positions)
    metric = HaplotypeDifferential(min_counts=5, imbalance_threshold=imbalance_threshold)
    for start in range(0, 6, 2):
        metric.update(targets[start:start + 2], predictions[start:start + 2], mask[start:start + 2])
    # all batches' positions of a channel together
    flat = lambda x: x.permute(1, 2, 0, 3).reshape(2, x.shape[2], -1)
    r, accuracy, n = dense_reference(flat(targets), flat(predictions), flat(mask), imbalance_threshold=imbalance_threshold)
    assert metric.compute().item() == pytest.approx(r, abs=1e-6)
    assert metric.strong_sign_accuracy == pytest.approx(accuracy, abs=1e-9)
    assert metric.num_strong_bins == n and n > 20


def metric_matches_dense_with_independent_masks(targets, predictions, mask):
    assert not torch.equal(mask[0], mask[1])
    metric = HaplotypeDifferential()
    metric.update(targets, predictions, mask)
    r, accuracy, n = dense_reference(targets, predictions, mask)
    return metric.num_strong_bins == n and metric.compute().item() == pytest.approx(r, abs=1e-6)


def test_masked_positions_take_no_part():
    targets, predictions, mask = make_data(2)
    masked = HaplotypeDifferential()
    masked.update(targets, predictions, mask)
    unmasked = HaplotypeDifferential()
    unmasked.update(targets, predictions)
    assert masked.num_strong_bins < unmasked.num_strong_bins
    assert abs(masked.compute().item() - unmasked.compute().item()) > 1e-6
    # the mask differs between the haplotypes here, and a position counts only if it is unmasked in both
    assert metric_matches_dense_with_independent_masks(targets, predictions, mask)


def test_a_perfect_prediction_and_an_inverted_one():
    targets, _, _ = make_data(3)
    perfect = HaplotypeDifferential()
    perfect.update(targets, targets)
    assert perfect.compute().item() == pytest.approx(1.0, abs=1e-6) and perfect.strong_sign_accuracy == 1.0
    inverted = HaplotypeDifferential()
    inverted.update(targets, targets.flip(0))                              # haplotypes swapped: differential negated
    assert inverted.compute().item() == pytest.approx(-1.0, abs=1e-6) and inverted.strong_sign_accuracy == 0.0


def test_a_zero_predicted_differential_has_the_wrong_sign():
    targets, _, _ = make_data(4)
    flat_prediction = HaplotypeDifferential()
    flat_prediction.update(targets, torch.ones_like(targets))              # the same on both haplotypes
    assert flat_prediction.strong_sign_accuracy == 0.0
    assert np.isnan(flat_prediction.compute().item())                      # no variance in the predicted differential


def test_merge_equals_one_metric_and_leaves_the_other_unchanged():
    targets, predictions, mask = make_data(5, batch=4)
    whole, first, second, merged = (HaplotypeDifferential() for _ in range(4))
    whole.update(targets, predictions, mask)
    first.update(targets[:2], predictions[:2], mask[:2])
    second.update(targets[2:], predictions[2:], mask[2:])
    merged.merge(first)
    merged.merge(second)
    merged.merge(HaplotypeDifferential())                                  # merging nothing changes nothing
    assert merged.compute().item() == pytest.approx(whole.compute().item(), abs=1e-9)
    assert merged.num_strong_bins == whole.num_strong_bins
    assert first.num_strong_bins < whole.num_strong_bins


def test_undefined_cases_and_bad_inputs():
    metric = HaplotypeDifferential()
    assert np.isnan(metric.compute().item()) and np.isnan(metric.strong_sign_accuracy) and metric.num_strong_bins == 0
    silent = torch.zeros(2, 2, 30)                                         # nothing active
    metric.update(silent, silent)
    assert np.isnan(metric.compute().item()) and metric.num_strong_bins == 0
    with pytest.raises(ValueError, match='two variants'):
        HaplotypeDifferential().update(torch.zeros(1, 2, 30), torch.zeros(1, 2, 30))
    with pytest.raises(ValueError, match='two variants'):
        HaplotypeDifferential().update(torch.zeros(3, 2, 30), torch.zeros(3, 2, 30))


# ---------------------------------------------------------------------------------------------- callback

IO_MAPPINGS = pd.DataFrame({
    'dataset_key': ['atlas', 'atlas', 'phased', 'phased', 'phased', 'phased'],
    'channel':     [0, 1, 0, 1, 2, 3],
    'data_type':   ['ATAC-seq', 'CAGE-seq', 'Fiber-seq', 'Fiber-seq', 'RNA-seq', 'RNA-seq'],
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


def phased_batch(seed, dataset_key='phased', channels=4):
    targets, predictions, mask = make_data(seed, channels=channels, positions=120, batch=2)
    return {'dataset_key': [dataset_key] * 2, 'target': targets, 'mask': mask}, {'predictions': predictions}


def run_epoch(callback, module, batches):
    callback.on_validation_epoch_start(None, module)
    for batch, outputs in batches:
        callback.on_validation_batch_end(None, module, outputs, batch, 0)
    callback.on_validation_epoch_end(None, module)


def test_callback_logs_each_data_type_of_phased_datasets_only():
    module = StubModule()
    batches = [phased_batch(seed) for seed in range(3)]
    unphased = (
        {'dataset_key': ['atlas'] * 2, 'target': torch.rand(2, 1, 2, 120) * 10, 'mask': torch.ones(2, 1, 2, 120, dtype=torch.bool)},
        {'predictions': torch.rand(2, 1, 2, 120) * 10},
    )
    run_epoch(HaplotypeDifferentialMetricsLogger(min_counts_by_data_type={}), module, batches[:1] + [unphased] + batches[1:])
    expected_keys = {f'haplo/{metric}_across_dataset_phased_{data_type}'
                     for metric in ('DifferentialPearson', 'StrongDifferentialSignAccuracy', 'StrongDifferentialBins')
                     for data_type in ('Fiber-seq', 'RNA-seq')}
    assert set(module.logged) == expected_keys                             # nothing for the unphased dataset
    for data_type, channels in (('Fiber-seq', [0, 1]), ('RNA-seq', [2, 3])):
        t = torch.cat([b['target'][:, :, channels] for b, _ in batches])   # (batches, 2, channels, positions)
        p = torch.cat([o['predictions'][:, :, channels] for _, o in batches])
        m = torch.cat([b['mask'][:, :, channels] for b, _ in batches])
        flat = lambda x: x.permute(1, 2, 0, 3).reshape(2, len(channels), -1)
        r, accuracy, n = dense_reference(flat(t), flat(p), flat(m))
        assert module.logged[f'haplo/DifferentialPearson_across_dataset_phased_{data_type}'] == pytest.approx(r, abs=1e-5)
        assert module.logged[f'haplo/StrongDifferentialSignAccuracy_across_dataset_phased_{data_type}'] == pytest.approx(accuracy, abs=1e-6)
        assert module.logged[f'haplo/StrongDifferentialBins_across_dataset_phased_{data_type}'] == n


def test_callback_respects_data_types_subset_and_epochs_are_independent():
    module = StubModule()
    module.data_types_subset = {'RNA-seq'}
    callback = HaplotypeDifferentialMetricsLogger(min_counts_by_data_type={})
    run_epoch(callback, module, [phased_batch(0)])
    assert all('RNA-seq' in key for key in module.logged) and len(module.logged) == 3
    first = module.logged['haplo/StrongDifferentialBins_across_dataset_phased_RNA-seq']
    run_epoch(callback, module, [phased_batch(1)])
    expected = HaplotypeDifferential()
    batch, outputs = phased_batch(1)
    expected.update(batch['target'][:, :, [2, 3]], outputs['predictions'][:, :, [2, 3]], batch['mask'][:, :, [2, 3]])
    assert module.logged['haplo/StrongDifferentialBins_across_dataset_phased_RNA-seq'] == expected.num_strong_bins != first


def test_callback_parameters_are_passed_to_the_metric():
    strict, loose = StubModule(), StubModule()
    run_epoch(HaplotypeDifferentialMetricsLogger(imbalance_threshold=0.95, min_counts_by_data_type={}), strict, [phased_batch(2)])
    run_epoch(HaplotypeDifferentialMetricsLogger(imbalance_threshold=0.2, min_counts_by_data_type={}), loose, [phased_batch(2)])
    key = 'haplo/StrongDifferentialBins_across_dataset_phased_Fiber-seq'
    assert strict.logged[key] < loose.logged[key]


def test_callback_with_no_phased_batches_logs_nothing():
    module = StubModule()
    run_epoch(HaplotypeDifferentialMetricsLogger(), module, [])
    assert module.logged == {}


def test_min_counts_can_differ_by_data_type_and_rna_defaults_to_a_higher_threshold():
    batches = [phased_batch(seed) for seed in range(3)]
    same, per_type, default = StubModule(), StubModule(), StubModule()
    run_epoch(HaplotypeDifferentialMetricsLogger(min_counts=5, min_counts_by_data_type={}), same, batches)
    run_epoch(HaplotypeDifferentialMetricsLogger(min_counts=5, min_counts_by_data_type={'RNA-seq': 9}), per_type, batches)
    run_epoch(HaplotypeDifferentialMetricsLogger(), default, batches)       # the default: 5, but 32 for RNA-seq
    bins = lambda module, data_type: module.logged[f'haplo/StrongDifferentialBins_across_dataset_phased_{data_type}']
    assert bins(per_type, 'Fiber-seq') == bins(same, 'Fiber-seq') == bins(default, 'Fiber-seq')   # Fiber-seq keeps min_counts
    assert bins(per_type, 'RNA-seq') < bins(same, 'RNA-seq')                                      # RNA-seq has its own threshold
    expected = HaplotypeDifferential(min_counts=9)
    for batch, outputs in batches:
        expected.update(batch['target'][:, :, [2, 3]], outputs['predictions'][:, :, [2, 3]], batch['mask'][:, :, [2, 3]])
    assert bins(per_type, 'RNA-seq') == expected.num_strong_bins
    assert bins(default, 'RNA-seq') <= bins(per_type, 'RNA-seq')                                  # 32 is stricter than 9
