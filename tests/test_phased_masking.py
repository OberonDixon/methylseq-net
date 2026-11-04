"""PhasedFiberRNA masks, per task and per bin, the bins where too few of the reads could be phased (min_phased_fraction)."""
import threading
from pathlib import Path

import numpy as np
import pyBigWig
import pysam
import pytest

from methylseqnet.builders import PhasedFiberRNA, MultiBedGzLabelHandler

DATA = Path(__file__).parent / 'data'
BIN = 128
NUM_BINS = 8
CONTIG_LENGTH = BIN * NUM_BINS
HEADER = '\t'.join(PhasedFiberRNA.TSV_COLUMNS)

# RNA reads per bin: of the two haplotypes, and the reads that could not be phased. In the unphased file all reads are there.
#   bin:                0   1   2   3   4   5   6   7
RNA_HAP1 = np.array([10,  0,  2,  6,  0,  0,  0,  4])
RNA_HAP2 = np.array([10,  0,  2,  0,  0,  0,  0,  0])
RNA_UNPHASED_ONLY = np.array([0, 0, 16, 6, 0,  5,  0,  0])
# fraction phased of the RNA:  1  -  .2  .5   -   0   -   1       (- = no reads)
RNA_POORLY_PHASED_AT_HALF = [2, 5]
# Fiber-seq signal per base (constant within a bin) of each haplotype and of all reads
FIBER_HAP1 = np.array([5., 5, 5, 5, 0, 0, 5, 5])
FIBER_HAP2 = np.array([5., 5, 0, 0, 0, 0, 5, 5])
FIBER_ALL = np.array([10., 10, 10, 10, 10, 0, 10, 5])
# fraction phased of the Fiber-seq: 1   1  .5  .5   0   -   1   2 (capped to 1)
FIBER_POORLY_PHASED_AT_HALF = [4]


def write_bigwig(path, bin_values):
    bw = pyBigWig.open(str(path), 'w')
    bw.addHeader([('chr1', CONTIG_LENGTH)])
    bw.addEntries(['chr1'] * NUM_BINS, [BIN * i for i in range(NUM_BINS)], ends=[BIN * (i + 1) for i in range(NUM_BINS)],
                  values=[float(v) for v in bin_values])
    bw.close()
    return str(path)


def write_counts_bedgz(path, counts_list):
    rows = sorted((BIN * b + 10, int(counts[b])) for counts in counts_list for b in range(NUM_BINS) if counts[b] > 0)
    plain = str(path)[:-3]
    with open(plain, 'w') as f:
        for position, counts in rows:
            f.write(f"chr1\t{position}\t{position + 1}\ttss\t{counts}\n")
    pysam.tabix_index(plain, preset='bed', force=True)
    return str(path)


@pytest.fixture
def files(tmp_path):
    fasta = tmp_path / 'ref.fa'
    fasta.write_text('>chr1\n' + 'ACGT' * (CONTIG_LENGTH // 4) + '\n')
    pysam.faidx(str(fasta))
    return dict(
        fasta=str(fasta),
        methylation=str(DATA / 'hg38_test_zeros.hg38.bigwig'),
        rna_hap1=write_counts_bedgz(tmp_path / 'rna_hap1.bed.gz', [RNA_HAP1]),
        rna_hap2=write_counts_bedgz(tmp_path / 'rna_hap2.bed.gz', [RNA_HAP2]),
        rna_all=write_counts_bedgz(tmp_path / 'rna_all.bed.gz', [RNA_HAP1, RNA_HAP2, RNA_UNPHASED_ONLY]),
        fiber_hap1=write_bigwig(tmp_path / 'fiber_hap1.bw', FIBER_HAP1),
        fiber_hap2=write_bigwig(tmp_path / 'fiber_hap2.bw', FIBER_HAP2),
        fiber_all=write_bigwig(tmp_path / 'fiber_all.bw', FIBER_ALL),
    )


def make_handler(tmp_path, files, fiber=True, rna=True, haploid=False, unphased_fiber=True, unphased_rna=True, **kwargs):
    methylation = f"{files['methylation']};{files['methylation']}"
    fiberseq = 'None'
    if fiber:
        fiberseq = f"{files['fiber_all']};{files['fiber_all']}" if haploid else f"{files['fiber_hap1']};{files['fiber_hap2']}"
    rna_files = 'None'
    if rna:
        rna_files = f"{files['rna_all']};{files['rna_all']}" if haploid else f"{files['rna_hap1']};{files['rna_hap2']}"
    row = ['Cell', methylation, fiberseq, 'None', rna_files, 'None',
           files['rna_all'] if rna and unphased_rna else 'None', 'None',
           files['fiber_all'] if fiber and unphased_fiber else 'None']
    path = tmp_path / 'cell_lines.tsv'
    path.write_text('\n'.join([HEADER, '\t'.join(row)]) + '\n')
    return PhasedFiberRNA(
        sequence_files_by_phase=[files['fasta'], files['fasta']],
        cell_lines_tsv=path,
        label_bin_size=BIN,
        label_num_bins=NUM_BINS,
        rna_handler_cls=MultiBedGzLabelHandler,
        kwargs_by_data_type={
            'methylation': {'binarize': False, 'threshold': None, 'extend_cpg_sites': True, 'cpg_values_rescale': 0.01},
            'fiberseq': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
            'rna': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
        },
        normalize_phased_to_unphased_counts=True,
        phase_normalization_pseudocount=1e-12,
        **kwargs,
    )


class StubWriter:
    def write_chunk(self, indices_list, sample_specifier_list, onehot_dna_list, methylation_info_list, label_list, mask_list):
        self.labels, self.masks = label_list, mask_list


def process(handler):
    writer = StubWriter()
    handler.process_batch([0], [{'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH}], writer, threading.Lock())
    return writer.labels[0], writer.masks[0]    # (num_phases, label_num_bins, num_tracks) each


def masked_bins(mask, track):
    """Bins masked for the track; the same in every phase."""
    assert (mask[0, :, track] == mask[1, :, track]).all()
    return np.where(~mask[0, :, track])[0].tolist()


def test_no_mask_by_default(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files))
    assert mask.shape == (2, NUM_BINS, 2) and mask.all()


def test_rna_bins_with_too_few_phased_reads_are_masked_in_both_phases(tmp_path, files):
    labels, mask = process(make_handler(tmp_path, files, fiber=False, min_phased_fraction=0.5))
    assert mask.shape == (2, NUM_BINS, 1)
    assert masked_bins(mask, 0) == RNA_POORLY_PHASED_AT_HALF
    # bins without any read are not masked; neither is a bin that is exactly at the threshold (bin 3 is 6/12 phased)
    assert mask[0, [1, 3, 4, 6], 0].all()


def test_threshold_decides(tmp_path, files):
    assert masked_bins(process(make_handler(tmp_path, files, fiber=False, min_phased_fraction=0.6))[1], 0) == [2, 3, 5]
    assert masked_bins(process(make_handler(tmp_path, files, fiber=False, min_phased_fraction=0.1))[1], 0) == [5]
    assert masked_bins(process(make_handler(tmp_path, files, fiber=False, min_phased_fraction=1.0))[1], 0) == [2, 3, 5]


def test_fiberseq_and_rna_are_masked_separately_per_task(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, min_phased_fraction=0.5))
    assert mask.shape == (2, NUM_BINS, 2)                      # tracks: Fiber-seq, then RNA
    assert masked_bins(mask, 0) == FIBER_POORLY_PHASED_AT_HALF
    assert masked_bins(mask, 1) == RNA_POORLY_PHASED_AT_HALF


def test_fraction_phased_is_capped_so_more_phased_than_all_reads_is_not_masked(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, min_phased_fraction=1.0))
    assert 7 not in masked_bins(mask, 0)                       # bin 7: phased signal 10 of 5 in all reads


def test_labels_do_not_change_with_the_mask(tmp_path, files):
    labels_masked, _ = process(make_handler(tmp_path, files, min_phased_fraction=0.5))
    labels_unmasked, _ = process(make_handler(tmp_path, files))
    assert np.array_equal(labels_masked, labels_unmasked)


def test_haploid_cell_line_is_never_masked(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, haploid=True, min_phased_fraction=1.0))
    assert mask.all()


@pytest.mark.parametrize('kwargs, message', [
    ({'unphased_rna': False}, 'unphased_rna_file'),
    ({'unphased_fiber': False}, 'unphased_fiberseq_file'),
])
def test_mask_needs_the_unphased_files(tmp_path, files, kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_handler(tmp_path, files, min_phased_fraction=0.5, **kwargs)


def test_unphased_files_are_not_needed_without_the_mask(tmp_path, files):
    make_handler(tmp_path, files, unphased_fiber=False)


@pytest.mark.parametrize('fraction', [0, -0.1, 1.5])
def test_min_phased_fraction_must_be_a_fraction(tmp_path, files, fraction):
    with pytest.raises(ValueError, match='min_phased_fraction'):
        make_handler(tmp_path, files, min_phased_fraction=fraction)


def test_raw_read_counts_of_the_handlers(tmp_path, files):
    handler = make_handler(tmp_path, files, min_phased_fraction=0.5)
    sample = [{'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH}]
    assert np.allclose(handler.unphased_rna_loaders[0].load_read_counts_batch(sample)[0], RNA_HAP1 + RNA_HAP2 + RNA_UNPHASED_ONLY)
    assert np.allclose(handler.rna_label_handlers[0][0].load_read_counts_batch(sample)[0], RNA_HAP1)
    assert np.allclose(handler.unphased_fiberseq_loaders[0].load_read_counts_batch(sample)[0], FIBER_ALL * BIN)
    assert np.allclose(handler.fiber_label_handlers[0][1].load_read_counts_batch(sample)[0], FIBER_HAP2 * BIN)
