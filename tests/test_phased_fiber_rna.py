import threading
from pathlib import Path

import numpy as np
import pyBigWig
import pysam
import pytest

from methylseqnet.builders import PhasedFiberRNA, MultiBedGzLabelHandler

HEADER = '\t'.join(PhasedFiberRNA.TSV_COLUMNS)


def write_tsv(tmp_path, *rows):
    path = tmp_path / 'cell_lines.tsv'
    path.write_text('\n'.join([HEADER, *['\t'.join(row) for row in rows]]) + '\n')
    return path


# columns: state_name, methylation_files, fiberseq_files, fiberseq_depth_files, rna_files, rna_depth_files,
#          unphased_rna_file, unphased_rna_depth_files, unphased_fiberseq_file
def test_parse_multiple_cell_lines_with_omitted_tasks(tmp_path):
    path = write_tsv(
        tmp_path,
        ['A', 'm1;m2', 'f1;f2', 'a1,l1,n1;a2,l2,n2', 'r1;r2', 'a1,l1,n1;a2,l2,n2', 'u', 'x1,x2,x3', 'fu'],
        ['B', 'm1;m2', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'None'],
        ['C', 'm1;m2', '', '', 'r1;r2', '', 'u', '', 'None'],
    )
    a, b, c = PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=2)
    assert a['fiberseq_depth_files'] == [['a1', 'l1', 'n1'], ['a2', 'l2', 'n2']]
    assert a['rna_files'] == ['r1', 'r2'] and a['unphased_rna_file'] == 'u'
    assert a['rna_depth_files'] == [['a1', 'l1', 'n1'], ['a2', 'l2', 'n2']]
    assert a['unphased_rna_depth_files'] == ['x1', 'x2', 'x3']  # one group, no phases
    assert a['unphased_fiberseq_file'] == 'fu' and b['unphased_fiberseq_file'] is None and c['unphased_fiberseq_file'] is None
    assert b['rna_depth_files'] is None and c['rna_depth_files'] is None
    assert b['unphased_rna_depth_files'] is None and c['unphased_rna_depth_files'] is None
    assert b['rna_files'] is None and b['unphased_rna_file'] is None
    assert c['fiberseq_files'] is None and c['fiberseq_depth_files'] is None


def test_parse_reads_state_name(tmp_path):
    path = write_tsv(tmp_path, ['HepG2', 'm1;m2', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'None'])
    assert PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=2)[0]['state_name'] == 'HepG2'


def test_parse_unphased(tmp_path):
    path = write_tsv(tmp_path, ['A', 'm', 'f', 'None', 'r', 'd1,d2', 'u', 'None', 'None'])
    assert PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=1)[0]['methylation_files'] == ['m']


@pytest.mark.parametrize('row', [
    ['A', 'm1;m2', 'f1', 'None', 'r1;r2', 'None', 'u', 'None', 'None'],          # wrong number of phases
    ['A', 'None', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'None'],      # missing methylation
    ['A', 'm1;m2', 'None', 'a1;a2', 'None', 'None', 'None', 'None', 'None'],     # depth without fiberseq
    ['A', 'm1;m2', 'None', 'None', 'None', 'None', 'u', 'None', 'None'],         # unphased RNA without RNA
    ['', 'm1;m2', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'None'],      # missing state_name
    ['A', 'm1;m2', 'None', 'None', 'None', 'd1;d2', 'None', 'None', 'None'],     # RNA depth without RNA
    ['A', 'm1;m2', 'None', 'None', 'r1;r2', 'd1', 'u', 'None', 'None'],          # RNA depth with wrong number of phases
    ['A', 'm1;m2', 'None', 'None', 'r1;r2', 'None', 'None', 'x1', 'None'],       # unphased RNA depth without unphased RNA
    ['A', 'm1;m2', 'None', 'None', 'r1;r2', 'None', 'u', 'x1;x2', 'None'],       # unphased RNA depth has phases
    ['A', 'm1;m2', 'None', 'None', 'r1;r2', 'None', 'u', 'None', 'f'],           # unphased Fiber-seq without Fiber-seq
    ['A', 'm1;m2', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'f1;f2'],    # unphased Fiber-seq has phases
])
def test_parse_rejects_invalid_rows(tmp_path, row):
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(write_tsv(tmp_path, row), num_phases=2)


def test_parse_rejects_duplicate_names_and_bad_header(tmp_path):
    row = ['A', 'm1;m2', 'f1;f2', 'None', 'None', 'None', 'None', 'None', 'None']
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(write_tsv(tmp_path, row, row), num_phases=2)
    bad = tmp_path / 'bad.tsv'
    bad.write_text('cell_line\tmethylation_files\n')
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(bad, num_phases=2)


# ---- RNA depth correction through PhasedFiberRNA, on a tiny synthetic cell line (one contig of 8 bins)

DATA = Path(__file__).parent / 'data'
BIN = 128
NUM_BINS = 8
CONTIG_LENGTH = BIN * NUM_BINS
# TSS counts per bin: reads of each haplotype and reads that could not be phased
COUNTS_HAP1 = np.array([10, 0, 30, 6, 0, 8, 0, 4])
COUNTS_HAP2 = np.array([10, 0, 10, 2, 0, 8, 6, 0])
COUNTS_UNPHASED_ONLY = np.array([0, 0, 0, 0, 0, 4, 0, 0])
# per-base depth (constant within a bin): hap1 has twice the depth of hap2 on bins 2-3 (a haplotype-specific gain) and half
# on bin 6, and the depth of all reads is not the sum of the haplotypes' (reads that could not be phased, varying by bin)
DEPTH_HAP1 = np.array([40, 40, 80, 80, 40, 40, 20, 40], dtype=float)
DEPTH_HAP2 = np.array([40, 40, 40, 40, 40, 40, 40, 40], dtype=float)
DEPTH_ALL = np.array([100, 100, 150, 150, 100, 100, 75, 100], dtype=float)
PSEUDOCOUNT = 1e-12


def write_depth_bigwig(path, bin_values):
    bw = pyBigWig.open(str(path), 'w')
    bw.addHeader([('chr1', CONTIG_LENGTH)])
    bw.addEntries(['chr1'] * NUM_BINS, [BIN * i for i in range(NUM_BINS)], ends=[BIN * (i + 1) for i in range(NUM_BINS)],
                  values=[float(v) for v in bin_values])
    bw.close()
    return str(path)


def write_counts_bedgz(path, counts_by_offset):
    """Counts at a position inside each bin; counts_by_offset is a list of (offset within bin, counts per bin)."""
    rows = sorted((BIN * b + offset, int(counts[b])) for offset, counts in counts_by_offset for b in range(NUM_BINS) if counts[b] > 0)
    plain = str(path)[:-3]
    with open(plain, 'w') as f:
        for position, counts in rows:
            f.write(f"chr1\t{position}\t{position + 1}\ttss\t{counts}\n")
    pysam.tabix_index(plain, preset='bed', force=True)
    return str(path)


@pytest.fixture
def cell_line_files(tmp_path):
    fasta = tmp_path / 'ref.fa'
    fasta.write_text('>chr1\n' + 'ACGT' * (CONTIG_LENGTH // 4) + '\n')
    pysam.faidx(str(fasta))
    return dict(
        fasta=str(fasta),
        methylation=str(DATA / 'hg38_test_zeros.hg38.bigwig'),
        rna_hap1=write_counts_bedgz(tmp_path / 'rna_hap1.bed.gz', [(10, COUNTS_HAP1)]),
        rna_hap2=write_counts_bedgz(tmp_path / 'rna_hap2.bed.gz', [(20, COUNTS_HAP2)]),
        rna_unphased=write_counts_bedgz(tmp_path / 'rna_all.bed.gz', [(10, COUNTS_HAP1), (20, COUNTS_HAP2), (30, COUNTS_UNPHASED_ONLY)]),
        depth_hap1=write_depth_bigwig(tmp_path / 'depth_hap1.bw', DEPTH_HAP1),
        depth_hap2=write_depth_bigwig(tmp_path / 'depth_hap2.bw', DEPTH_HAP2),
        depth_all=write_depth_bigwig(tmp_path / 'depth_all.bw', DEPTH_ALL),
    )


def make_handler(tmp_path, files, unphased_depth=True, unphased_fiberseq='None', **kwargs):
    row = ['Cell', f"{files['methylation']};{files['methylation']}", 'None', 'None',
           f"{files['rna_hap1']};{files['rna_hap2']}", f"{files['depth_hap1']};{files['depth_hap2']}",
           files['rna_unphased'], files['depth_all'] if unphased_depth else 'None', unphased_fiberseq]
    return PhasedFiberRNA(
        sequence_files_by_phase=[files['fasta'], files['fasta']],
        cell_lines_tsv=write_tsv(tmp_path, row),
        label_bin_size=BIN,
        label_num_bins=NUM_BINS,
        rna_handler_cls=MultiBedGzLabelHandler,
        kwargs_by_data_type={
            'methylation': {'binarize': False, 'threshold': None, 'extend_cpg_sites': True, 'cpg_values_rescale': 0.01},
            'fiberseq': {'normalize_counts_per': 1e9, 'scale': 1, 'clip': 32},
            'rna': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
        },
        phase_normalization_pseudocount=PSEUDOCOUNT,
        **kwargs,
    )


class StubWriter:
    def write_chunk(self, indices_list, sample_specifier_list, onehot_dna_list, methylation_info_list, label_list, mask_list):
        self.labels = label_list


def process(handler):
    writer = StubWriter()
    handler.process_batch([0], [{'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH}], writer, threading.Lock())
    return writer.labels[0]  # (num_phases, label_num_bins, num_tracks)


def depth_ratio(depth):
    return np.clip(depth / depth.mean(), 0.25, 32)  # the genome is this one contig, so its mean is the mean over the bins


def test_phased_rna_is_corrected_per_haplotype_and_averages_to_the_depth_of_all_reads(tmp_path, cell_line_files):
    labels = process(make_handler(tmp_path, cell_line_files, normalize_phased_to_unphased_counts=True, rna_depth_correction=True))
    # independent calculation: counts per base in each bin, each haplotype by its own depth ratio, the unphased level by the depth
    # of all reads, and each haplotype on the scale of the unphased level (times the number of phases)
    phased = [COUNTS_HAP1 / BIN / depth_ratio(DEPTH_HAP1), COUNTS_HAP2 / BIN / depth_ratio(DEPTH_HAP2)]
    total = (COUNTS_HAP1 + COUNTS_HAP2 + COUNTS_UNPHASED_ONLY) / BIN / depth_ratio(DEPTH_ALL)
    scale = total * 2 / (phased[0] + phased[1] + PSEUDOCOUNT)
    expected = np.stack([phased[0] * scale, phased[1] * scale])
    assert np.allclose(labels[:, :, 0], expected)
    # the phases average to the unphased level, which is corrected by the depth of all reads
    has_phased_counts = (COUNTS_HAP1 + COUNTS_HAP2) > 0
    assert np.allclose(labels[:, :, 0].mean(axis=0)[has_phased_counts], total[has_phased_counts])
    # on bin 2 hap1 is at 80/47.5 = 1.68x its own mean depth and hap2 at 1.0x, so hap1's raw share of 30/(30+10) = 0.75 is
    # corrected to (30/1.68)/(30/1.68 + 10/1.0) = 0.64
    ratio_hap1, ratio_hap2 = depth_ratio(DEPTH_HAP1)[2], depth_ratio(DEPTH_HAP2)[2]
    assert ratio_hap1 == pytest.approx(80 / 47.5) and ratio_hap2 == pytest.approx(1.0)
    assert labels[0, 2, 0] / labels[:, 2, 0].sum() == pytest.approx((30 / ratio_hap1) / (30 / ratio_hap1 + 10 / ratio_hap2))
    assert labels[0, 2, 0] / labels[:, 2, 0].sum() < 0.75
    # a bin with counts of only one haplotype: that haplotype is on the scale of the unphased level for itself, i.e. twice it
    assert labels[0, 6, 0] == 0 and labels[1, 6, 0] == pytest.approx(2 * total[6])


def test_without_per_haplotype_depth_the_split_would_be_the_raw_split(tmp_path, cell_line_files):
    labels = process(make_handler(tmp_path, cell_line_files, normalize_phased_to_unphased_counts=True, rna_depth_correction=False))
    assert labels[0, 2, 0] / labels[:, 2, 0].sum() == pytest.approx(0.75)


def test_depth_files_are_wired_per_phase_and_unphased_by_all_reads(tmp_path, cell_line_files):
    handler = make_handler(tmp_path, cell_line_files, normalize_phased_to_unphased_counts=True, rna_depth_correction=True)
    phase_handlers = handler.rna_label_handlers[0]
    assert [h.depth_bigwig_files for h in phase_handlers] == [[cell_line_files['depth_hap1']], [cell_line_files['depth_hap2']]]
    assert handler.unphased_rna_loaders[0].depth_bigwig_files == [cell_line_files['depth_all']]


def test_without_phase_normalization_each_phase_is_corrected_by_its_own_depth(tmp_path, cell_line_files):
    handler = make_handler(tmp_path, cell_line_files, unphased_depth=False, normalize_phased_to_unphased_counts=False, rna_depth_correction=True)
    assert [h.depth_bigwig_files for h in handler.rna_label_handlers[0]] == [[cell_line_files['depth_hap1']], [cell_line_files['depth_hap2']]]
    labels = process(handler)
    assert np.allclose(labels[0, :, 0], COUNTS_HAP1 / BIN / depth_ratio(DEPTH_HAP1))
    assert np.allclose(labels[1, :, 0], COUNTS_HAP2 / BIN / depth_ratio(DEPTH_HAP2))


def test_depth_files_are_ignored_when_correction_is_off(tmp_path, cell_line_files):
    handler = make_handler(tmp_path, cell_line_files, normalize_phased_to_unphased_counts=True, rna_depth_correction=False)
    assert all(h.depth_bigwig_files is None for h in handler.rna_label_handlers[0])
    assert handler.unphased_rna_loaders[0].depth_bigwig_files is None


def test_phase_normalization_with_depth_correction_requires_unphased_rna_depth_files(tmp_path, cell_line_files):
    with pytest.raises(ValueError, match='unphased_rna_depth_files'):
        make_handler(tmp_path, cell_line_files, unphased_depth=False, normalize_phased_to_unphased_counts=True, rna_depth_correction=True)


def test_phased_rna_is_on_the_scale_of_the_unphased_rna(tmp_path, cell_line_files):
    """Each phase's track sums to about what the unphased track does (where all phases are phased), so one task fits both."""
    labels = process(make_handler(tmp_path, cell_line_files, normalize_phased_to_unphased_counts=True, rna_depth_correction=True))
    total = (COUNTS_HAP1 + COUNTS_HAP2 + COUNTS_UNPHASED_ONLY) / BIN / depth_ratio(DEPTH_ALL)
    both = (COUNTS_HAP1 > 0) & (COUNTS_HAP2 > 0)
    assert both.any()
    # where both haplotypes have reads, the haplotype labels are the unphased level split in proportion, so they average to it
    assert np.allclose(labels[:, both, 0].mean(axis=0), total[both])
    # and neither is a share (half) of the unphased level: the larger one is at least the unphased level
    assert (labels[:, both, 0].max(axis=0) >= total[both] - 1e-9).all()


def test_haploid_cell_line_has_the_unphased_labels(tmp_path, cell_line_files):
    """A cell line given as unphased//unphased gets, in both phases, its unphased label."""
    files = cell_line_files
    row = ['Cell', f"{files['methylation']};{files['methylation']}", 'None', 'None',
           f"{files['rna_unphased']};{files['rna_unphased']}", f"{files['depth_all']};{files['depth_all']}",
           files['rna_unphased'], files['depth_all'], 'None']
    handler = PhasedFiberRNA(
        sequence_files_by_phase=[files['fasta'], files['fasta']],
        cell_lines_tsv=write_tsv(tmp_path, row),
        label_bin_size=BIN, label_num_bins=NUM_BINS,
        rna_handler_cls=MultiBedGzLabelHandler,
        kwargs_by_data_type={
            'methylation': {'binarize': False, 'threshold': None, 'extend_cpg_sites': True, 'cpg_values_rescale': 0.01},
            'fiberseq': {'normalize_counts_per': 1e9, 'scale': 1, 'clip': 32},
            'rna': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
        },
        phase_normalization_pseudocount=PSEUDOCOUNT,
        normalize_phased_to_unphased_counts=True,
        rna_depth_correction=True,
    )
    labels = process(handler)
    unphased = (COUNTS_HAP1 + COUNTS_HAP2 + COUNTS_UNPHASED_ONLY) / BIN / depth_ratio(DEPTH_ALL)
    assert np.allclose(labels[0, :, 0], unphased, rtol=1e-4, atol=1e-9)
    assert np.allclose(labels[1, :, 0], unphased, rtol=1e-4, atol=1e-9)
