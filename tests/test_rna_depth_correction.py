import json

import numpy as np
import pyBigWig
import pysam
import pytest

from methylseqnet.builders import MultiBedGzLabelHandler

CONTIG_LENGTH = 1024
BIN = 128
SAMPLE = {'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH}
# depth is 60 on bins 0-3, 30 on bins 4-6 and 0 (a gap) on bin 7, so the genome-wide mean depth is
# (60*512 + 30*384)/1024 = 41.25
DEPTH_SEGMENTS = [(0, 512, 60.0), (512, 896, 30.0)]
MEAN_DEPTH = 41.25


def write_depth_bigwig(path, segments, contig_length=CONTIG_LENGTH):
    bw = pyBigWig.open(str(path), 'w')
    bw.addHeader([('chr1', contig_length)])
    for start, end, value in segments:
        bw.addEntries(['chr1'], [start], ends=[end], values=[value])
    bw.close()


def write_counts_bedgz(path, positions_and_counts, other_contig_rows=()):
    """chr1 rows from {position: counts}, then rows (contig, position, counts) on other contigs, which must sort after chr1."""
    plain = str(path)[:-3]
    with open(plain, 'w') as f:
        for position, counts in sorted(positions_and_counts.items()):
            f.write(f"chr1\t{position}\t{position+1}\ttss\t{counts}\n")
        for contig, position, counts in other_contig_rows:
            f.write(f"{contig}\t{position}\t{position+1}\ttss\t{counts}\n")
    pysam.tabix_index(plain, preset='bed', force=True)  # writes plain + '.gz'


@pytest.fixture
def files(tmp_path):
    bedgz = tmp_path / 'rna.bed.gz'
    # 10 counts in bin 0 (depth ratio > 1), bin 5 (ratio < 1) and bin 7 (zero depth, so the ratio is clamped)
    write_counts_bedgz(bedgz, {100: 10, 700: 10, 950: 10})
    depth_a = tmp_path / 'depth_a.bw'
    depth_b = tmp_path / 'depth_b.bw'
    # the depth is the sum of the files: split the segments evenly over two bigwigs
    write_depth_bigwig(depth_a, [(s, e, v / 2) for s, e, v in DEPTH_SEGMENTS])
    write_depth_bigwig(depth_b, [(s, e, v / 2) for s, e, v in DEPTH_SEGMENTS])
    return bedgz, [depth_a, depth_b]


def labels(handler):
    return np.array(handler.load_labels_batch([SAMPLE])[0])


def test_no_depth_files_leaves_counts_unchanged(files):
    bedgz, _ = files
    values = labels(MultiBedGzLabelHandler([bedgz], label_bin_size=BIN))
    assert values[0] == pytest.approx(10 / BIN) and values[5] == pytest.approx(10 / BIN) and values[7] == pytest.approx(10 / BIN)


def test_depth_correction_divides_by_clamped_depth_ratio(files):
    bedgz, depth_files = files
    values = labels(MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, depth_bigwig_files=depth_files))
    assert values[0] == pytest.approx(10 / BIN / (60 / MEAN_DEPTH))
    assert values[5] == pytest.approx(10 / BIN / (30 / MEAN_DEPTH))
    assert values[7] == pytest.approx(10 / BIN / 0.25)  # zero depth is clamped to depth_ratio_min
    assert np.count_nonzero(values) == 3


def test_depth_ratio_clamps_and_exponent(files):
    bedgz, depth_files = files
    values = labels(MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, depth_bigwig_files=depth_files,
                                           depth_ratio_min=0.9, depth_ratio_max=1.1, depth_exponent=0.5))
    assert values[0] == pytest.approx(10 / BIN / 1.1 ** 0.5)
    assert values[5] == pytest.approx(10 / BIN / 0.9 ** 0.5)
    assert values[7] == pytest.approx(10 / BIN / 0.9 ** 0.5)


# The depth-corrected total of the counts in the fixture: 10 reads in a bin with ratio 60/41.25, 10 in one with 30/41.25 and
# 10 in the gap, whose ratio is clamped to 0.25
CORRECTED_TOTAL = 10 / (60 / MEAN_DEPTH) + 10 / (30 / MEAN_DEPTH) + 10 / 0.25
LARGE_CLIP = 1e15  # the values are huge on this tiny contig and would otherwise be soft-clipped


def make_normalized_handler(bedgz, depth_files, cache_dir, **kwargs):
    return MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, normalize_counts_per=1e9, clip=LARGE_CLIP,
                                  depth_bigwig_files=depth_files, depth_total_cache_dir=str(cache_dir), **kwargs)


def test_library_size_is_that_of_the_depth_corrected_counts(files, tmp_path):
    bedgz, depth_files = files
    handler = make_normalized_handler(bedgz, depth_files, tmp_path)
    assert handler.counts_normalization == pytest.approx(CORRECTED_TOTAL / 1e9)
    # so the corrected track again sums to normalize_counts_per, as the track without correction does
    corrected = labels(handler)
    assert corrected.sum() * BIN == pytest.approx(1e9)
    plain = labels(MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, normalize_counts_per=1e9, clip=LARGE_CLIP))
    assert plain.sum() * BIN == pytest.approx(1e9)
    # and the correction is still the depth ratio of each bin, now on the new library size
    assert corrected[0] / corrected[5] == pytest.approx((1 / (60 / MEAN_DEPTH)) / (1 / (30 / MEAN_DEPTH)))


def test_counts_on_contigs_without_depth_are_not_corrected(tmp_path):
    bedgz = tmp_path / 'rna.bed.gz'
    write_counts_bedgz(bedgz, {100: 10, 700: 10, 950: 10}, other_contig_rows=[('chr2', 5, 7)])
    depth_files = [tmp_path / 'depth.bw']
    write_depth_bigwig(depth_files[0], DEPTH_SEGMENTS)  # chr1 only
    handler = make_normalized_handler(bedgz, depth_files, tmp_path)
    assert handler.counts_normalization == pytest.approx((CORRECTED_TOTAL + 7) / 1e9)
    cache = json.load(open(next(tmp_path.glob('rna.bed.gz.cn_total.*.json'))))
    assert cache['raw_total'] == 37 and cache['uncorrected_counts'] == 7


def test_corrected_library_size_is_cached_and_the_cache_follows_its_inputs(files, tmp_path, monkeypatch):
    bedgz, depth_files = files
    cache_dir = tmp_path / 'cache'
    first = make_normalized_handler(bedgz, depth_files, cache_dir)
    assert len(list(cache_dir.glob('*.cn_total.*.json'))) == 1
    calls = []
    original = MultiBedGzLabelHandler._compute_depth_corrected_total
    monkeypatch.setattr(MultiBedGzLabelHandler, '_compute_depth_corrected_total',
                        lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    again = make_normalized_handler(bedgz, depth_files, cache_dir)       # same inputs: read from the cache
    assert not calls and again.counts_normalization == first.counts_normalization
    make_normalized_handler(bedgz, depth_files, cache_dir, depth_ratio_min=0.5)   # a different clamp: not the cached total
    assert len(calls) == 1
    write_counts_bedgz(bedgz, {100: 10, 700: 10, 950: 11})              # a changed bed: not the cached total
    changed = make_normalized_handler(bedgz, depth_files, cache_dir)
    assert len(calls) == 2 and changed.counts_normalization != first.counts_normalization


def test_depth_correction_handles_region_past_contig_end(files):
    bedgz, depth_files = files
    handler = MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, depth_bigwig_files=depth_files)
    # the last two bins are off the end of the contig, where depth is zero (clamped), and have no counts
    values = np.array(handler.load_labels_batch([{'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH + 2 * BIN}])[0])
    assert values.shape == (10,)
    assert values[0] == pytest.approx(10 / BIN / (60 / MEAN_DEPTH)) and np.all(values[8:] == 0)


@pytest.mark.parametrize('kwargs', [
    dict(depth_bigwig_files=[]),
    dict(depth_ratio_min=0.0),
    dict(depth_ratio_min=2.0, depth_ratio_max=1.0),
])
def test_invalid_depth_arguments(files, kwargs):
    bedgz, depth_files = files
    with pytest.raises(ValueError):
        MultiBedGzLabelHandler([bedgz], label_bin_size=BIN, **{'depth_bigwig_files': depth_files, **kwargs})
