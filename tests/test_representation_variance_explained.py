"""
Variance of the sequence representations explained by CpG density: the CpG density function,
FeatureVarianceExplained, and the RepresentationVarianceExplainedByCpGLogger validation callback.
"""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from methylseqnet.callbacks import RepresentationVarianceExplainedByCpGLogger
from methylseqnet.layers import ActivationCapture
from methylseqnet.metrics import FeatureVarianceExplained
from methylseqnet.tensor_ops import cpg_density


def one_hot(sequence):
    out = torch.zeros(1, 4, len(sequence))
    for i, base in enumerate(sequence):
        out[0, 'ACGT'.index(base), i] = 1
    return out


def dense_variance_explained(features, values):
    """The formulas of the analysis done on whole arrays: features (F, positions), values (positions,)."""
    r = np.array([np.corrcoef(f, values)[0, 1] if f.std() > 0 else 0.0 for f in features])
    v = features.var(axis=1)
    return (r ** 2 * v).sum() / v.sum(), r, v


# ---------------------------------------------------------------------------------------------- cpg_density

def test_cpg_density_counts_cg_dinucleotides_per_bin():
    density = cpg_density(one_hot('CGAACGTTCG'), bin_size=4)  # CpGs start at positions 0, 4 and 8; the last 2 positions are dropped
    assert density.shape == (1, 2)
    assert density.tolist() == [[0.25, 0.25]]


def test_cpg_density_ignores_gc_and_a_cg_across_nothing():
    assert cpg_density(one_hot('GCGCAAAA'), bin_size=4).tolist() == [[0.25, 0.0]]  # GC GC: only the C at 1 is followed by a G (position 2)
    assert cpg_density(one_hot('ACGTACGT'), bin_size=8).tolist() == [[0.25]]


def test_cpg_density_cg_spanning_a_bin_edge_counts_in_the_bin_of_its_c():
    assert cpg_density(one_hot('AAACGAAA'), bin_size=4).tolist() == [[0.25, 0.0]]  # C at 3, G at 4


# ---------------------------------------------------------------------------------------------- FeatureVarianceExplained

def make_data(seed=0, features=7, positions=600):
    rng = np.random.default_rng(seed)
    y = rng.random(positions)
    x = rng.normal(size=(features, positions)) * rng.uniform(0.5, 5, size=(features, 1)) + rng.normal(size=(features, 1)) * 100
    x[:3] += np.outer(rng.normal(size=3), y) * 4          # three features related to y
    x[3] = 7.0                                            # a feature without variance
    return x, y


def test_feature_variance_explained_matches_the_dense_formulas_across_batches():
    x, y = make_data()
    acc = FeatureVarianceExplained()
    for start in range(0, 600, 130):
        acc.update(x[:, start:start + 130], y[start:start + 130])
    expected, r, v = dense_variance_explained(x, y)
    assert acc.n == 600
    assert acc.variance_explained_by_variable == pytest.approx(expected, rel=1e-9)
    assert acc.variance.numpy() == pytest.approx(v, rel=1e-9)
    live = np.arange(7) != 3
    assert acc.correlation.numpy()[live] == pytest.approx(r[live], rel=1e-9)
    assert np.isnan(acc.correlation.numpy()[3])           # no variance: no correlation, and it adds nothing to the total


def test_feature_variance_explained_merge_equals_one_accumulator():
    x, y = make_data(1)
    whole, first, second = FeatureVarianceExplained(), FeatureVarianceExplained(), FeatureVarianceExplained()
    whole.update(x, y)
    first.update(x[:, :250], y[:250])
    second.update(x[:, 250:], y[250:])
    merged = FeatureVarianceExplained()
    merged.merge(first)
    merged.merge(second)
    merged.merge(FeatureVarianceExplained())          # merging nothing changes nothing
    assert merged.n == 600
    assert merged.variance_explained_by_variable == pytest.approx(whole.variance_explained_by_variable, rel=1e-12)
    assert first.n == 250                                 # the merged instances are unchanged


def test_feature_variance_explained_is_exact_for_a_variable_that_is_a_scaled_feature():
    rng = np.random.default_rng(2)
    y = rng.random(300)
    x = np.stack([3 * y + 1000, rng.normal(size=300)])
    acc = FeatureVarianceExplained()
    acc.update(x, y)
    r = acc.correlation.numpy()
    assert r[0] == pytest.approx(1.0, abs=1e-9)
    v = acc.variance.numpy()
    assert acc.variance_explained_by_variable == pytest.approx((r ** 2 * v).sum() / v.sum(), rel=1e-9)


def test_feature_variance_explained_undefined_cases_are_nan():
    acc = FeatureVarianceExplained()
    assert np.isnan(acc.variance_explained_by_variable) and acc.n == 0
    acc.update(np.ones((3, 1)), np.ones(1))
    assert np.isnan(acc.variance_explained_by_variable)   # one position
    constant_variable = FeatureVarianceExplained()
    constant_variable.update(np.random.default_rng(0).normal(size=(3, 50)), np.ones(50))
    assert np.isnan(constant_variable.variance_explained_by_variable)
    assert torch.isnan(constant_variable.correlation).all()
    constant_features = FeatureVarianceExplained()
    constant_features.update(np.ones((3, 50)), np.arange(50.0))
    assert np.isnan(constant_features.variance_explained_by_variable)
    with pytest.raises(ValueError):
        FeatureVarianceExplained().variance


def test_feature_variance_explained_rejects_bad_shapes_and_reset_clears():
    acc = FeatureVarianceExplained()
    with pytest.raises(ValueError):
        acc.update(np.ones((3, 5)), np.ones(4))
    acc.update(np.random.default_rng(0).normal(size=(3, 5)), np.arange(5.0))
    with pytest.raises(ValueError):
        acc.update(np.ones((4, 5)), np.ones(5))           # a different number of features
    acc.reset()
    assert acc.n == 0 and acc.num_features is None


# ---------------------------------------------------------------------------------------------- callback

BIN = 8
FEATURES = 5
CHANNELS = 3
IO_MAPPINGS = pd.DataFrame({
    'dataset_key': ['atlas', 'atlas', 'atlas', 'cells', 'cells'],
    'channel':     [0, 1, 2, 0, 1],
    'data_type':   ['CAGE-seq', 'ATAC-seq', 'ATAC-seq', 'Fiber-seq', 'RNA-seq'],
})


class StubModule:
    """The parts of the model that the callback reads."""
    total_stride = BIN

    def __init__(self, conditional=True, unconditional=True, crop_bins=0):
        self.logged = {}
        self.capture_conditional_seq_rep = ActivationCapture()
        self.capture_unconditional_seq_rep = ActivationCapture()
        self.embeddings_to_conditional_seq_rep = nn.Sequential(nn.Identity()) if conditional else nn.Sequential()
        self.embeddings_to_unconditional_seq_rep = nn.Sequential(nn.Identity()) if unconditional else nn.Sequential()
        self.crop_bins = crop_bins

    def get_io_mappings_df(self):
        return IO_MAPPINGS

    def crop_targets(self, x):
        return x[..., self.crop_bins:-self.crop_bins] if self.crop_bins else x

    crop_outputs = lambda self, x: x   # no output cropping

    def targets_from_batch(self, batch):
        return self.crop_targets(batch['target'])

    def mask_from_batch(self, batch):
        return self.crop_targets(batch['mask'])

    def log(self, name, value, **kwargs):
        self.logged[name] = value

    def forward_reps(self, cond, uncond):
        """What the model does in the forward pass of a batch (one call per variant)."""
        self.capture_conditional_seq_rep(cond)
        self.capture_unconditional_seq_rep(uncond)


def make_batch(dataset_key, num_channels, bins, seed, crop_bins=0, active_probability=0.3, masked_probability=0.0):
    """A batch of 2 samples with 1 variant; the labels are above the active threshold at about active_probability of the bins."""
    g = torch.Generator().manual_seed(seed)
    total_bins = bins + 2 * crop_bins
    sequence = torch.zeros(2, 1, 4, total_bins * BIN)
    bases = torch.randint(0, 4, (2, total_bins * BIN), generator=g)
    sequence[:, 0].scatter_(1, bases.unsqueeze(1), 1.0)
    target = torch.rand(2, 1, num_channels, total_bins, generator=g) * 10
    target = torch.where(torch.rand(2, 1, num_channels, total_bins, generator=g) < active_probability, target + 20, target)
    mask = torch.rand(2, 1, num_channels, total_bins, generator=g) >= masked_probability
    cond = torch.randn(2, FEATURES, bins, generator=g) + 3
    uncond = torch.randn(2, FEATURES, bins, generator=g)
    # make the representations depend on CpG density a little, so there is something to explain
    density = cpg_density(sequence[:, 0], BIN)[..., crop_bins:total_bins - crop_bins]
    cond[:, :2] += density.unsqueeze(1) * 20
    uncond[:, 0] += density * 8
    return {'dataset_key': [dataset_key] * 2, 'sequence': sequence, 'target': target, 'mask': mask}, cond, uncond


def run_epoch(callback, module, batches):
    callback.on_validation_epoch_start(None, module)
    for batch, cond, uncond in batches:
        callback.on_validation_batch_start(None, module, batch, 0)
        module.forward_reps(cond, uncond)
        callback.on_validation_batch_end(None, module, {}, batch, 0)
    callback.on_validation_epoch_end(None, module)


def expected_values(module, batches, threshold=15):
    """Dense computation: the active bins of the ATAC channels, concatenated over all batches."""
    cond_cols, uncond_cols, y = [], [], []
    for batch, cond, uncond in batches:
        channels = IO_MAPPINGS[(IO_MAPPINGS.dataset_key == batch['dataset_key'][0]) & (IO_MAPPINGS.data_type == 'ATAC-seq')]['channel'].tolist()
        if not channels:
            continue
        target = module.targets_from_batch(batch)[:, 0][:, channels]
        mask = module.mask_from_batch(batch)[:, 0][:, channels]
        active = torch.where(mask, target, torch.tensor(-float('inf'))).amax(dim=1) > threshold
        density = module.crop_targets(cpg_density(batch['sequence'][:, 0], BIN))
        cond_cols.append(cond.permute(1, 0, 2)[:, active].numpy())
        uncond_cols.append(uncond.permute(1, 0, 2)[:, active].numpy())
        y.append(density[active].numpy())
    y = np.concatenate(y)
    return dense_variance_explained(np.concatenate(cond_cols, axis=1).astype(np.float64), y)[0], \
        dense_variance_explained(np.concatenate(uncond_cols, axis=1).astype(np.float64), y)[0], len(y)


@pytest.mark.parametrize('crop_bins', [0, 3])
def test_callback_logs_variance_explained_at_the_active_sites_of_all_atlas_batches(crop_bins):
    module = StubModule(crop_bins=crop_bins)
    batches = [make_batch('atlas', CHANNELS, 40, seed, crop_bins=crop_bins, masked_probability=0.3) for seed in range(4)]
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, batches)
    cond, uncond, n = expected_values(module, batches)
    assert module.logged['val/cond_rep_variance_explained_by_cpg'] == pytest.approx(cond, rel=1e-5)
    assert module.logged['val/uncond_rep_variance_explained_by_cpg'] == pytest.approx(uncond, rel=1e-5)
    assert module.logged['val/rep_variance_explained_by_cpg_ratio'] == pytest.approx(cond / uncond, rel=1e-5)
    assert module.logged['val/cpg_active_bins'] == n
    assert 0 < cond < 1 and 0 < uncond < 1 and n > 50


def test_masked_bins_are_not_active_sites():
    module = StubModule()
    batches = [make_batch('atlas', CHANNELS, 40, seed, masked_probability=0.5) for seed in range(3)]
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, batches)
    unmasked_n = sum(int((batch['target'][:, 0, 1:].amax(dim=1) > 15).sum()) for batch, _, _ in batches)
    assert module.logged['val/cpg_active_bins'] < unmasked_n


def test_batches_of_datasets_without_the_active_data_type_take_no_part():
    module = StubModule()
    atlas = [make_batch('atlas', CHANNELS, 40, seed) for seed in range(2)]
    cells = [make_batch('cells', 2, 40, seed + 10) for seed in range(3)]
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, atlas[:1] + cells + atlas[1:])
    cond, uncond, n = expected_values(module, atlas)
    assert module.logged['val/cond_rep_variance_explained_by_cpg'] == pytest.approx(cond, rel=1e-5)
    assert module.logged['val/cpg_active_bins'] == n


@pytest.mark.parametrize('missing', ['conditional', 'unconditional'])
def test_a_representation_the_model_does_not_have_is_nan(missing):
    module = StubModule(conditional=missing != 'conditional', unconditional=missing != 'unconditional')
    batches = [make_batch('atlas', CHANNELS, 40, seed) for seed in range(3)]
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, batches)
    cond, uncond, n = expected_values(module, batches)
    present, absent = ('uncond', 'cond') if missing == 'conditional' else ('cond', 'uncond')
    assert np.isnan(module.logged[f'val/{absent}_rep_variance_explained_by_cpg'])
    assert module.logged[f'val/{present}_rep_variance_explained_by_cpg'] == pytest.approx(uncond if present == 'uncond' else cond, rel=1e-5)
    assert np.isnan(module.logged['val/rep_variance_explained_by_cpg_ratio'])
    assert module.logged['val/cpg_active_bins'] == n


def test_a_model_without_either_representation_logs_nan_and_no_bins():
    module = StubModule(conditional=False, unconditional=False)
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, [make_batch('atlas', CHANNELS, 40, 0)])
    assert all(np.isnan(module.logged[k]) for k in ('val/cond_rep_variance_explained_by_cpg', 'val/uncond_rep_variance_explained_by_cpg', 'val/rep_variance_explained_by_cpg_ratio'))
    assert module.logged['val/cpg_active_bins'] == 0


def test_no_active_sites_logs_nan():
    module = StubModule()
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), module, [make_batch('atlas', CHANNELS, 40, 0, active_probability=0.0)])
    assert np.isnan(module.logged['val/cond_rep_variance_explained_by_cpg'])
    assert module.logged['val/cpg_active_bins'] == 0
    run_epoch(RepresentationVarianceExplainedByCpGLogger(), StubModule(), [make_batch('cells', 2, 40, 0)])   # no dataset with ATAC at all


def test_a_representation_with_the_wrong_number_of_bins_is_nan_with_one_warning():
    module = StubModule()
    batches = [make_batch('atlas', CHANNELS, 40, seed) for seed in range(3)]
    batches = [(b, cond[..., :-4], uncond) for b, cond, uncond in batches]   # the conditional representation is 4 bins short
    callback = RepresentationVarianceExplainedByCpGLogger()
    with pytest.warns(UserWarning, match='conditional representation has 36 bins') as record:
        run_epoch(callback, module, batches)
    assert len([w for w in record if 'conditional representation' in str(w.message)]) == 1
    assert np.isnan(module.logged['val/cond_rep_variance_explained_by_cpg'])
    assert not np.isnan(module.logged['val/uncond_rep_variance_explained_by_cpg'])


def test_epochs_are_independent_and_hooks_are_removed():
    module = StubModule()
    callback = RepresentationVarianceExplainedByCpGLogger()
    first = [make_batch('atlas', CHANNELS, 40, seed) for seed in range(2)]
    second = [make_batch('atlas', CHANNELS, 40, seed + 5) for seed in range(2)]
    run_epoch(callback, module, first)
    assert len(module.capture_conditional_seq_rep._forward_hooks) == 0
    run_epoch(callback, module, second)
    cond, _, n = expected_values(module, second)
    assert module.logged['val/cond_rep_variance_explained_by_cpg'] == pytest.approx(cond, rel=1e-5)
    assert module.logged['val/cpg_active_bins'] == n
    # forward passes outside of validation add nothing
    module.forward_reps(torch.zeros(2, FEATURES, 40), torch.zeros(2, FEATURES, 40))
    assert len(callback._captured['cond']) == 0
