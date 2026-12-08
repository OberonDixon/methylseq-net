"""PhasedFiberRNA masks, per task and per bin, the bins where any phase has too little depth (min_phase_depth)."""
import numpy as np
import pytest

from methylseqnet.builders import PhasedFiberRNA, MultiBedGzLabelHandler, DepthCorrectedBigWigLabelHandler, MultiBigWigLabelHandler
from test_phased_masking import BIN, NUM_BINS, HEADER, files, process, masked_bins, write_bigwig  # noqa: F401 (files is a fixture)

# depth per base (constant within a bin) of each haplotype, here as two files per haplotype that add up
#   bin:             0    1    2    3    4    5    6    7
DEPTH_HAP1 = np.array([20., 5,  4,  20,  0,  20,  20,  20])
DEPTH_HAP2 = np.array([20., 5,  20, 0,   0,  20,  6,   20])
THIN_AT_5 = [2, 3, 4]                       # bin 1 is exactly at the cutoff and is kept
DEPTH_RNA_HAP2 = np.array([20., 20, 20, 20, 20, 2, 20, 20])   # a different depth set for the RNA: only bin 5 is thin


def make_handler(tmp_path, files, fiber=True, rna=True, phases=2, depths=True, rna_depth=None, **kwargs):
    def depth_group(name, values):
        # two files whose sum is the depth, to check that the files of a group are added, not averaged
        return ','.join(write_bigwig(tmp_path / f'{name}_{part}.bw', values / 2) for part in ('a', 'b'))
    hap1, hap2 = depth_group('depth_hap1', DEPTH_HAP1), depth_group('depth_hap2', DEPTH_HAP2)
    fiber_depth = [hap1, hap2][:phases]
    if rna_depth is None:
        rna_depth = fiber_depth
    else:
        rna_depth = [hap1, depth_group('depth_rna_hap2', rna_depth)][:phases]
    join = ';'.join
    row = ['Cell',
           join([files['methylation']] * phases),
           join([files['fiber_hap1'], files['fiber_hap2']][:phases]) if fiber else 'None',
           join(fiber_depth) if fiber and depths else 'None',
           join([files['rna_hap1'], files['rna_hap2']][:phases]) if rna else 'None',
           join(rna_depth) if rna and depths else 'None',
           files['rna_all'] if rna else 'None', 'None',
           files['fiber_all'] if fiber else 'None']
    path = tmp_path / 'cell_lines.tsv'
    path.write_text('\n'.join([HEADER, '\t'.join(row)]) + '\n')
    return PhasedFiberRNA(
        sequence_files_by_phase=[files['fasta']] * phases,
        cell_lines_tsv=path,
        label_bin_size=BIN,
        label_num_bins=NUM_BINS,
        rna_handler_cls=MultiBedGzLabelHandler,
        fiberseq_handler_cls=DepthCorrectedBigWigLabelHandler if fiber and depths else MultiBigWigLabelHandler,
        kwargs_by_data_type={
            'methylation': {'binarize': False, 'threshold': None, 'extend_cpg_sites': True, 'cpg_values_rescale': 0.01},
            'fiberseq': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
            'rna': {'normalize_counts_per': None, 'scale': 1, 'clip': 1e12},
        },
        **kwargs,
    )


def test_a_thin_haplotype_masks_both_phases_of_both_assays(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, min_phase_depth=5))
    assert mask.shape == (2, NUM_BINS, 2)
    assert masked_bins(mask, 0) == THIN_AT_5
    assert masked_bins(mask, 1) == THIN_AT_5


def test_cutoff_decides(tmp_path, files):
    assert masked_bins(process(make_handler(tmp_path, files, min_phase_depth=1))[1], 0) == [3, 4]
    assert masked_bins(process(make_handler(tmp_path, files, min_phase_depth=7))[1], 0) == [1, 2, 3, 4, 6]


def test_each_track_uses_its_own_depth_files(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, rna_depth=DEPTH_RNA_HAP2, min_phase_depth=5))
    assert masked_bins(mask, 0) == THIN_AT_5
    assert masked_bins(mask, 1) == [2, 4, 5]          # hap1 is thin in bins 2 and 4, the RNA's hap2 in bin 5


def test_unphased_data_is_masked_by_its_depth(tmp_path, files):
    _, mask = process(make_handler(tmp_path, files, phases=1, min_phase_depth=5))
    assert mask.shape == (1, NUM_BINS, 2)
    assert np.where(~mask[0, :, 0])[0].tolist() == [2, 4]
    assert np.where(~mask[0, :, 1])[0].tolist() == [2, 4]


def test_adds_to_the_phasing_mask(tmp_path, files):
    phasing = process(make_handler(tmp_path, files, min_phased_fraction=0.5))[1]
    depth = process(make_handler(tmp_path, files, min_phase_depth=5))[1]
    both = process(make_handler(tmp_path, files, min_phased_fraction=0.5, min_phase_depth=5))[1]
    assert np.array_equal(both, phasing & depth)


def test_off_by_default_and_labels_unchanged(tmp_path, files):
    labels_unmasked, mask = process(make_handler(tmp_path, files))
    labels_masked, _ = process(make_handler(tmp_path, files, min_phase_depth=5))
    assert mask.all()
    assert np.array_equal(labels_masked, labels_unmasked)
    make_handler(tmp_path, files, depths=False)       # depth files are not needed without the mask


@pytest.mark.parametrize('fiber, rna, message', [(True, False, 'fiberseq_depth_files'), (False, True, 'rna_depth_files')])
def test_needs_depth_files(tmp_path, files, fiber, rna, message):
    with pytest.raises(ValueError, match=message):
        make_handler(tmp_path, files, fiber=fiber, rna=rna, depths=False, min_phase_depth=5)


@pytest.mark.parametrize('depth', [0, -1])
def test_cutoff_must_be_positive(tmp_path, files, depth):
    with pytest.raises(ValueError, match='min_phase_depth'):
        make_handler(tmp_path, files, min_phase_depth=depth)
