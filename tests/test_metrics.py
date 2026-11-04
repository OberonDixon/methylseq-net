import pytest
import numpy as np
import torch

from methylseqnet.metrics import (
    PearsonAcrossPositions,
    PearsonAcrossTasks,
)


def hand_pearson(x, y):
    """Pearson r between two 1D arrays."""
    xc = x - x.mean()
    yc = y - y.mean()
    return (xc * yc).sum() / (np.sqrt((xc**2).sum() * (yc**2).sum()) + 1e-8)


def test_pearson_across_positions_perfect():
    t = torch.tensor([[[10., 20., 30., 40., 50.]]])
    p = torch.tensor([[[12., 22., 32., 42., 52.]]])
    result = PearsonAcrossPositions()(t, p)
    assert abs(result.item() - 1.0) < 1e-6


def test_pearson_across_positions_negative():
    t = torch.tensor([[[10., 20., 30., 40., 50.]]])
    p = torch.tensor([[[50., 40., 30., 20., 10.]]])
    result = PearsonAcrossPositions()(t, p)
    assert abs(result.item() - (-1.0)) < 1e-6


def test_pearson_across_tasks_single_channel_nan():
    t = torch.tensor([[[10., 20., 30., 40., 50.]]])
    p = torch.tensor([[[12., 22., 32., 42., 52.]]])
    result = PearsonAcrossTasks()(t, p)
    assert torch.isnan(result)


def test_all_below_threshold_nan():
    t = torch.ones(2, 3, 10) * 2.0
    p = torch.ones(2, 3, 10) * 3.0
    assert torch.isnan(PearsonAcrossPositions()(t, p))
    assert torch.isnan(PearsonAcrossTasks()(t, p))


def test_hand_computable_2var_2ch_3pos():
    """Both metrics hand-computed for a small tensor."""
    t = torch.tensor([
        [[10., 20., 30.], [40., 50., 60.]],
        [[15., 25., 35.], [45., 55., 65.]],
    ])
    p = torch.tensor([
        [[11., 19., 31.], [39., 51., 59.]],
        [[16., 24., 36.], [44., 56., 64.]],
    ])
    tn = t.numpy()
    pn = p.numpy()

    # PearsonAcrossPositions: r per (variant, channel) row, then mean
    t_flat = tn.reshape(4, 3)
    p_flat = pn.reshape(4, 3)
    expected_pap = np.mean([hand_pearson(t_flat[i], p_flat[i]) for i in range(4)])
    assert abs(PearsonAcrossPositions()(t, p).item() - expected_pap) < 1e-5

    # PearsonAcrossTasks: r across channels at each (variant x position), variance-weighted
    t_task = tn.transpose(1, 0, 2).reshape(2, 6)
    p_task = pn.transpose(1, 0, 2).reshape(2, 6)
    rs = np.array([hand_pearson(t_task[:, j], p_task[:, j]) for j in range(6)])
    vs = np.array([t_task[:, j].var() for j in range(6)])
    expected_pat = (rs * vs).sum() / (vs.sum() + 1e-8)
    assert abs(PearsonAcrossTasks()(t, p).item() - expected_pat) < 1e-5


def test_masking():
    """Positions below min_counts should be masked appropriately per metric."""
    t = torch.tensor([[[3., 20., 30.], [40., 2., 60.]]])
    p = torch.tensor([[[99., 19., 31.], [39., 99., 59.]]])

    # PearsonAcrossPositions: nan-masks individual positions per row
    # row0 (var0,ch0): active at pos 1,2
    r0 = hand_pearson(np.array([20., 30.]), np.array([19., 31.]))
    # row1 (var0,ch1): active at pos 0,2
    r1 = hand_pearson(np.array([40., 60.]), np.array([39., 59.]))
    expected_pap = np.mean([r0, r1])
    assert abs(PearsonAcrossPositions()(t, p).item() - expected_pap) < 1e-5

    # PearsonAcrossTasks: keeps position if *any* channel > threshold
    # All 3 positions active; correlates across 2 channels at each
    tn = t.numpy()
    pn = p.numpy()
    t_task = tn.transpose(1, 0, 2).reshape(2, 3)
    p_task = pn.transpose(1, 0, 2).reshape(2, 3)
    rs = np.array([hand_pearson(t_task[:, j], p_task[:, j]) for j in range(3)])
    vs = np.array([t_task[:, j].var() for j in range(3)])
    expected_pat = (rs * vs).sum() / (vs.sum() + 1e-8)
    assert abs(PearsonAcrossTasks()(t, p).item() - expected_pat) < 1e-5


def test_shuffled_tasks_sanity():
    """Shuffling channels should tank PearsonAcrossTasks but not necessarily PearsonAcrossPositions."""
    torch.manual_seed(789)
    t = torch.rand(2, 10, 50) * 50
    p_good = t * 0.9 + torch.randn_like(t) * 2
    idx = torch.randperm(10)
    p_shuffled = p_good[:, idx, :]

    pat_good = PearsonAcrossTasks()(t, p_good).item()
    pat_shuf = PearsonAcrossTasks()(t, p_shuffled).item()
    assert pat_good > 0.5, "Good predictions should have high cross-task correlation"
    assert pat_shuf < pat_good - 0.3, "Shuffled channels should substantially reduce cross-task correlation"


def test_random_smoke():
    """Smoke test at modest scale — no crashes and returns sensible values."""
    torch.manual_seed(123)
    t = torch.rand(2, 8, 40) * 50
    p = t * 0.7 + torch.randn_like(t) * 5

    for MetricCls in [PearsonAcrossPositions, PearsonAcrossTasks]:
        result = MetricCls()(t, p)
        assert torch.isfinite(result), f"{MetricCls.__name__} returned non-finite value"
        assert result.item() > 0, f"{MetricCls.__name__} expected positive correlation on correlated data"


def test_genomic_scale_smoke():
    """Smoke test at realistic scale."""
    torch.manual_seed(456)
    t = torch.rand(2, 63, 896) * 50
    p = t * 0.8 + torch.randn_like(t) * 3

    for MetricCls in [PearsonAcrossPositions, PearsonAcrossTasks]:
        result = MetricCls()(t, p)
        assert torch.isfinite(result), f"{MetricCls.__name__} returned non-finite at genomic scale"

# ---------------------------------------------------------------------------------------------------------------
# masks: masked entries take no part in a metric, whatever the targets and predictions hold there
# ---------------------------------------------------------------------------------------------------------------
METRICS = [PearsonAcrossPositions, PearsonAcrossTasks]


def correlated_pair(seed=0, shape=(2, 4, 60)):
    torch.manual_seed(seed)
    t = torch.rand(*shape) * 40 + 6
    return t, t * 0.8 + torch.randn_like(t) * 3


@pytest.mark.parametrize('MetricCls', METRICS)
def test_all_true_mask_is_no_mask(MetricCls):
    t, p = correlated_pair()
    assert MetricCls()(t, p, torch.ones_like(t, dtype=torch.bool)).item() == pytest.approx(MetricCls()(t, p).item(), abs=1e-6)


@pytest.mark.parametrize('MetricCls', METRICS)
def test_values_at_masked_entries_do_not_matter(MetricCls):
    t, p = correlated_pair()
    mask = torch.rand_like(t) > 0.4
    reference = MetricCls()(t, p, mask).item()
    t_junk, p_junk = t.clone(), p.clone()
    t_junk[~mask] = torch.rand(int((~mask).sum())) * 500
    p_junk[~mask] = torch.rand(int((~mask).sum())) * 500
    assert MetricCls()(t_junk, p_junk, mask).item() == pytest.approx(reference, abs=1e-5)
    t_zero = t.clone()
    t_zero[~mask] = 0
    assert MetricCls()(t_zero, p, mask).item() == pytest.approx(reference, abs=1e-5)


def test_masked_positions_equal_removed_positions_across_positions():
    t, p = correlated_pair()
    keep = torch.rand(t.shape[-1]) > 0.3
    mask = keep.expand_as(t)
    assert PearsonAcrossPositions()(t, p, mask).item() == pytest.approx(PearsonAcrossPositions()(t[..., keep], p[..., keep]).item(), abs=1e-5)


def test_masked_positions_equal_removed_positions_across_tasks():
    t, p = correlated_pair()
    keep = torch.rand(t.shape[-1]) > 0.3
    mask = keep.expand_as(t)
    assert PearsonAcrossTasks()(t, p, mask).item() == pytest.approx(PearsonAcrossTasks()(t[..., keep], p[..., keep]).item(), abs=1e-5)


def test_across_tasks_uses_only_unmasked_channels_at_each_position():
    t, p = correlated_pair(shape=(1, 5, 30))
    mask = torch.ones_like(t, dtype=torch.bool)
    mask[0, 4, :] = False          # channel 4 masked everywhere: same as dropping the channel
    assert PearsonAcrossTasks()(t, p, mask).item() == pytest.approx(PearsonAcrossTasks()(t[:, :4], p[:, :4]).item(), abs=1e-5)
    # a channel masked at some positions only: hand computation of the per-position correlation over what remains
    mask = torch.ones_like(t, dtype=torch.bool)
    mask[0, 1, :10] = False
    mask[0, 3, 10:20] = False
    tn, pn = t[0].numpy(), p[0].numpy()
    rs, vs = [], []
    for j in range(30):
        keep = mask[0, :, j].numpy()
        if tn[keep, j].max() <= 5:
            continue
        rs.append(hand_pearson(tn[keep, j], pn[keep, j]))
        vs.append(tn[keep, j].var(ddof=1))
    expected = (np.array(rs) * np.array(vs)).sum() / (np.sum(vs) + 1e-8)
    assert PearsonAcrossTasks()(t, p, mask).item() == pytest.approx(expected, abs=1e-5)


def test_across_tasks_needs_two_unmasked_channels():
    t, p = correlated_pair(shape=(1, 3, 20))
    mask = torch.zeros_like(t, dtype=torch.bool)
    mask[0, 0, :] = True            # one unmasked channel everywhere: no correlation anywhere
    assert torch.isnan(PearsonAcrossTasks()(t, p, mask))
    mask[0, 1, 5:] = True           # two unmasked channels from position 5 on
    assert PearsonAcrossTasks()(t, p, mask).item() == pytest.approx(PearsonAcrossTasks()(t[:, :2, 5:], p[:, :2, 5:]).item(), abs=1e-5)


@pytest.mark.parametrize('MetricCls', METRICS)
def test_fully_masked_is_nan(MetricCls):
    t, p = correlated_pair()
    assert torch.isnan(MetricCls()(t, p, torch.zeros_like(t, dtype=torch.bool)))


@pytest.mark.parametrize('MetricCls', METRICS)
def test_masks_accumulate_across_batches_and_ranks(MetricCls):
    t, p = correlated_pair(shape=(4, 2, 4, 40))        # 4D: (batch, variants, channels, positions)
    mask = torch.rand_like(t) > 0.4
    whole = MetricCls()(t, p, mask).item()
    first, second, pooled = MetricCls(), MetricCls(), MetricCls()
    first.update(t[:2], p[:2], mask[:2])
    second.update(t[2:], p[2:], mask[2:])
    pooled.merge(first)
    pooled.merge(second)
    assert pooled.compute().item() == pytest.approx(whole, abs=1e-4)


def test_mask_shape_must_match():
    t, p = correlated_pair()
    with pytest.raises(ValueError, match='shape of the targets'):
        PearsonAcrossPositions()(t, p, torch.ones(2, 4, 59, dtype=torch.bool))
