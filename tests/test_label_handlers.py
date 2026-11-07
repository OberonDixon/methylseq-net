import numpy as np
import pyBigWig
import pytest

from methylseqnet.builders import MultiBigWigLabelHandler, DepthCorrectedBigWigLabelHandler

CHROM_LENGTH = 1024
BIN_SIZE = 128
NUM_BINS = CHROM_LENGTH // BIN_SIZE


def write_bigwig(path, values):
    bw = pyBigWig.open(str(path), 'w')
    bw.addHeader([('chr1', CHROM_LENGTH)])
    bw.addEntries('chr1', 0, values=[float(v) for v in values], span=1, step=1)
    bw.close()
    return str(path)


@pytest.fixture
def tracks(tmp_path):
    """acc / link / nuc per-base tracks with constant values within each 128 bp bin."""
    acc_bins = np.array([0, 1, 2, 4, 0, 3, 1, 0], dtype=float)
    link_bins = np.array([0, 3, 5, 6, 0, 9, 4, 0], dtype=float)
    nuc_bins = np.array([0, 6, 13, 10, 0, 28, 5, 0], dtype=float)
    files = {
        name: write_bigwig(tmp_path / f'{name}.bw', np.repeat(bins, BIN_SIZE))
        for name, bins in (('acc', acc_bins), ('link', link_bins), ('nuc', nuc_bins))
    }
    return files, acc_bins, acc_bins + link_bins + nuc_bins


def make_handler(files, **kwargs):
    return DepthCorrectedBigWigLabelHandler(
        bigwig_files=[files['acc']],
        depth_bigwig_files=[[files['acc'], files['link'], files['nuc']]],
        label_bin_size=BIN_SIZE,
        soft_clip=False,
        clip=1e9,
        **kwargs,
    )


def load(handler):
    return handler.load_labels_batch([{'source': 'chr1', 'start': 0, 'end': CHROM_LENGTH}])[0]


def test_depth_correction_ratio_without_normalization(tracks):
    files, acc, depth = tracks
    labels = load(make_handler(files, depth_pseudocount=1.0))
    np.testing.assert_allclose(labels, acc / (depth + 1.0))


def test_zero_depth_bins_are_zero(tracks):
    files, acc, depth = tracks
    labels = load(make_handler(files, depth_pseudocount=1.0, normalize_counts_per=1e3))
    assert np.all(labels[depth == 0] == 0)


def test_normalization_units(tracks):
    files, acc, depth = tracks
    n = 1e3
    labels = load(make_handler(files, depth_pseudocount=1.0, normalize_counts_per=n))
    p0 = acc.sum() / depth.sum()
    expected = acc / (depth + 1.0) / (p0 * CHROM_LENGTH / n)
    np.testing.assert_allclose(labels, expected)


def test_zero_pseudocount_is_exact_fraction_scaled_to_acc_units(tracks):
    files, acc, depth = tracks
    n = 1e3
    labels = load(make_handler(files, depth_pseudocount=0.0, normalize_counts_per=n))
    nonzero = depth > 0
    assert np.all(np.isfinite(labels))
    assert np.all(labels[~nonzero] == 0)
    # with no pseudocount, corrected value is (acc/depth)/p0 * (N/genome_length)
    p0 = acc.sum() / depth.sum()
    np.testing.assert_allclose(labels[nonzero], (acc[nonzero] / depth[nonzero]) / p0 * (n / CHROM_LENGTH))


def test_base_handler_unchanged_by_refactor(tracks):
    files, acc, depth = tracks
    handler = MultiBigWigLabelHandler(
        bigwig_files=[files['acc']],
        label_bin_size=BIN_SIZE,
        normalize_counts_per=1e3,
        soft_clip=False,
        clip=1e9,
    )
    labels = handler.load_labels_batch([{'source': 'chr1', 'start': 0, 'end': CHROM_LENGTH}])[0]
    expected = acc / (acc.sum() * BIN_SIZE / 1e3)
    np.testing.assert_allclose(labels, expected)


def test_depth_files_must_match_signal_files(tracks):
    files, _, _ = tracks
    with pytest.raises(ValueError):
        DepthCorrectedBigWigLabelHandler(
            bigwig_files=[files['acc']],
            depth_bigwig_files=[],
            label_bin_size=BIN_SIZE,
        )


def test_bigwig_total_counts_cache_gives_the_same_normalization_and_is_used_on_the_second_call(tmp_path, monkeypatch):
    import json
    import pyBigWig
    from methylseqnet import builders
    path = tmp_path / 'a.bw'
    with pyBigWig.open(str(path), 'w') as bw:
        bw.addHeader([('chr1', 1000), ('chr2', 500)])
        bw.addEntries(['chr1', 'chr1', 'chr2'], [0, 100, 0], ends=[50, 200, 10], values=[2.0, 3.0, 5.0])
    kwargs = dict(bigwig_files=[path], label_bin_size=10, normalize_counts_per=1e9)
    uncached = builders.MultiBigWigLabelHandler(**kwargs)
    cache = tmp_path / 'cache'
    cached = builders.MultiBigWigLabelHandler(**kwargs, total_counts_cache_dir=str(cache))
    assert cached.counts_normalization == pytest.approx(uncached.counts_normalization, rel=1e-12)
    files = list(cache.glob('a.bw.*.total.json'))
    assert len(files) == 1 and json.load(open(files[0]))['total_counts'] == pytest.approx(2 * 50 + 3 * 100 + 5 * 10)
    # a second handler reads the cache: it must not open the bigwig again
    monkeypatch.setattr(builders.pyBigWig, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('bigwig was scanned again')))
    again = builders.MultiBigWigLabelHandler(**kwargs, total_counts_cache_dir=str(cache))
    assert again.counts_normalization == cached.counts_normalization
