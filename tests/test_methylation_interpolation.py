"""
Interpolation of methylation across CpG sites (tensor_ops): each row of a batch is interpolated on its own sites, whatever
the numbers of sites of the other rows (the rows are the conditioning states of a sample when they are used by the model).
"""
import numpy as np
import pytest
import torch

from methylseqnet import tensor_ops


def reference(values, valid):
    """Per row, numpy.interp between the valid entries (constant beyond the first and last), zeros for a row without any."""
    out = np.zeros(values.shape, dtype=np.float64)
    positions = np.arange(values.shape[1])
    for b in range(values.shape[0]):
        sites = np.flatnonzero(valid[b])
        if len(sites):
            out[b] = np.interp(positions, sites, values[b, sites])
    return out


def random_rows(counts, length=300, seed=0):
    g = np.random.default_rng(seed)
    valid = np.zeros((len(counts), length), dtype=bool)
    for b, n in enumerate(counts):
        valid[b, g.choice(length, size=n, replace=False)] = True
    return g.random((len(counts), length)).astype(np.float32), valid


@pytest.mark.parametrize('counts', [
    [40, 40, 40],            # equal numbers of sites
    [60, 25, 3],             # unequal
    [60, 0, 25],             # a row without sites
    [1, 60, 1],              # single sites
    [0, 0],                  # no sites at all
    [7],                     # one row
    [299, 300, 150],         # nearly every position
])
def test_every_row_is_interpolated_on_its_own_sites(counts):
    values, valid = random_rows(counts)
    got = tensor_ops._interpolate_between_valid_points(torch.from_numpy(values), torch.from_numpy(valid)).numpy()
    np.testing.assert_allclose(got, reference(values, valid), atol=1e-4)
    # and a row does not depend on the other rows
    for b in range(len(counts)):
        alone = tensor_ops._interpolate_between_valid_points(torch.from_numpy(values[b:b + 1]), torch.from_numpy(valid[b:b + 1])).numpy()
        np.testing.assert_allclose(got[b], alone[0], atol=1e-6)


def test_a_row_with_fewer_sites_is_not_zeroed_by_a_row_with_more():
    """The two rows of a batch, 6 sites and 3 sites; the second used to come out as all zeros."""
    def row(points, length=40):
        x = torch.zeros(1, 7, length)
        for position, value in points.items():
            x[0, 4, position] = value
            x[0, 6, position] = 1
        return x
    a = row({5: 0.2, 10: 0.4, 15: 0.6, 20: 0.8, 25: 1.0, 30: 0.9})
    b = row({10: 0.5, 20: 0.7, 30: 0.9})
    batched = tensor_ops.interpolate_collapsed_methylation(torch.cat([a, b]))
    assert torch.allclose(batched[1], tensor_ops.interpolate_collapsed_methylation(b)[0], atol=1e-6)
    assert torch.allclose(batched[0], tensor_ops.interpolate_collapsed_methylation(a)[0], atol=1e-6)
    assert batched[1].max() > 0.8 and batched[1, 0, 0] == pytest.approx(0.5)      # constant before the first site


def make_methylation_input(counts, length=300, seed=1):
    """[B, 7, L] with a one-hot C/G, stranded methylation and the CpG mask; the numbers of CpG sites per row are `counts`."""
    g = np.random.default_rng(seed)
    x = torch.zeros(len(counts), 7, length)
    for b, n in enumerate(counts):
        sites = g.choice(length - 1, size=n, replace=False)
        x[b, 1, sites] = 1                    # C at the site, G at the next position
        x[b, 2, sites + 1] = 1
        x[b, 4, sites] = torch.from_numpy(g.random(n).astype(np.float32))
        x[b, 5, sites + 1] = torch.from_numpy(g.random(n).astype(np.float32))
        x[b, 6, sites] = 1
        x[b, 6, sites + 1] = 1
    return x


@pytest.mark.parametrize('function', [tensor_ops.interpolate_collapsed_methylation, tensor_ops.interpolate_stranded_methylation])
def test_batched_equals_row_by_row_for_the_methylation_encodings(function):
    x = make_methylation_input([50, 12, 0, 33])
    batched = function(x)
    for b in range(x.shape[0]):
        torch.testing.assert_close(batched[b], function(x[b:b + 1])[0], atol=1e-6, rtol=0)
    assert batched[0].abs().sum() > 0 and batched[2].abs().sum() == 0


def test_interpolate_methyl_with_mask_handles_unequal_rows_and_one_dimension():
    values, valid = random_rows([30, 5, 12])
    got = tensor_ops.interpolate_methyl_with_mask(torch.from_numpy(values), torch.from_numpy(valid)).numpy()
    np.testing.assert_allclose(got, reference(values, valid), atol=1e-4)
    one = tensor_ops.interpolate_methyl_with_mask(torch.from_numpy(values[1]), torch.from_numpy(valid[1])).numpy()
    np.testing.assert_allclose(one[0], reference(values[1:2], valid[1:2])[0], atol=1e-4)
