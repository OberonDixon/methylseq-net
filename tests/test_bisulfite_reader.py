import os
from pathlib import Path

import numpy as np
import pyBigWig
import pytest

from methylseqnet.builders import MultiBigWigCpGHandler, MultiFileCpGHandler, MultiMethylAtacCageAtlases
from methylseqnet.readers import load_masked_track, load_track

DATA = Path(__file__).parent / 'data'
REF_GENOME = '/clusterfs/nilah/oberon/genomes/hg38.fa'
CONTIG_LENGTH = 200
CPG_STARTS = [10, 20, 25, 30, 32, 40, 42, 50]  # the C of each CpG of the synthetic sequence (its G is the next base)


def make_sequence(cpg_starts=CPG_STARTS, length=CONTIG_LENGTH):
    bases = ['A'] * length
    for position in cpg_starts:
        bases[position], bases[position + 1] = 'C', 'G'
    return ''.join(bases)


def write_bigwig(path, values_by_position):
    """A bigwig with 1 bp entries, like the per-strand bisulfite files."""
    positions = sorted(values_by_position)
    with pyBigWig.open(str(path), 'w') as bw:
        bw.addHeader([('chr1', CONTIG_LENGTH)])
        bw.addEntries(['chr1'] * len(positions), positions, ends=[p + 1 for p in positions],
                      values=[float(values_by_position[p]) for p in positions])


def write_pair(directory, name, entries):
    """entries: {position: (reads, methylated fraction, or None for 0%, which is absent from the methyl file)}"""
    cover_path, methyl_path = directory / f'{name}.cover.bw', directory / f'{name}.methyl.bw'
    write_bigwig(cover_path, {p: reads for p, (reads, _) in entries.items()})
    write_bigwig(methyl_path, {p: fraction for p, (_, fraction) in entries.items() if fraction is not None})
    return {'methyl': methyl_path, 'cover': cover_path}


@pytest.fixture
def pair(tmp_path):
    entries = {
        # CpG at 10,11 covered on both strands: merged by reads, (0.5*10 + 1.0*20) / 30
        10: (10, 0.5), 11: (20, 1.0),
        # CpG at 20,21 with only its C (+) strand covered: its fraction fills the G as well
        20: (8, 0.25),
        # CpG at 25,26 with only its G (-) strand covered: its fraction fills the C as well
        26: (6, 0.75),
        # two adjacent CpGs, CGCG at 30..33, all four strands covered: merged per CpG, not across them
        30: (10, 1.0), 31: (10, 0.5), 32: (5, 0.2), 33: (15, 0.6),
        # CpG at 40,41 with only its G covered next to the CpG at 42,43 with both: three consecutive covered
        # positions, which only the sequence can assign to their CpGs
        41: (6, 0.5), 42: (6, 1.0), 43: (6, 0.5),
        # an unmethylated CpG on both strands: in cover, absent from methyl (0%)
        50: (12, None), 51: (4, None),
    }
    return write_pair(tmp_path, 'line.SRX1', entries)


def load(pair, start=0, end=CONTIG_LENGTH, sequence=None, **kwargs):
    sequence = make_sequence() if sequence is None else sequence
    return load_track(pair, 'chr1', start, end, sequence=sequence, **kwargs)


def test_strands_of_a_cpg_are_merged_by_reads_onto_both_bases(pair):
    track = load(pair)
    assert track[10] == track[11] == pytest.approx((0.5 * 10 + 1.0 * 20) / 30)


def test_a_single_strand_cpg_is_completed_on_both_bases_from_either_strand(pair):
    track = load(pair)
    assert track[20] == track[21] == pytest.approx(0.25)   # only the C strand was covered
    assert track[25] == track[26] == pytest.approx(0.75)   # only the G strand was covered
    assert np.isnan(track[19]) and np.isnan(track[22]) and np.isnan(track[24]) and np.isnan(track[27])


def test_adjacent_cpgs_are_merged_each_on_its_own(pair):
    track = load(pair)
    assert track[30] == track[31] == pytest.approx((1.0 * 10 + 0.5 * 10) / 20)
    assert track[32] == track[33] == pytest.approx((0.2 * 5 + 0.6 * 15) / 20)


def test_consecutive_entries_are_assigned_to_their_cpgs_by_the_sequence(pair):
    track = load(pair)
    assert track[40] == track[41] == pytest.approx(0.5)    # the lone G of the CpG at 40
    assert track[42] == track[43] == pytest.approx((1.0 * 6 + 0.5 * 6) / 12)


def test_absent_from_methyl_but_in_cover_is_zero_percent_and_uncovered_is_nan(pair):
    track = load(pair)
    assert track[50] == track[51] == 0.0
    assert np.isnan(track[0]) and np.isnan(track[60]) and np.isnan(track[199])


def test_values_are_fractions_and_both_bases_of_every_covered_cpg_are_valid(pair):
    track, valid = load_masked_track(pair, 'chr1', 0, CONTIG_LENGTH, sequence=make_sequence())
    assert np.nanmax(track) <= 1.0 and np.nanmin(track) >= 0.0
    assert set(np.flatnonzero(valid)) == {10, 11, 20, 21, 25, 26, 30, 31, 32, 33, 40, 41, 42, 43, 50, 51}


def test_regions_off_the_contig_are_padded_with_nan(pair):
    track = load(pair, start=-5, end=CONTIG_LENGTH + 5, sequence='N' * 5 + make_sequence() + 'N' * 5)
    assert len(track) == CONTIG_LENGTH + 10
    assert np.isnan(track[:5]).all() and np.isnan(track[-5:]).all()
    assert track[5 + 10] == pytest.approx((0.5 * 10 + 1.0 * 20) / 30)


def test_a_window_gives_the_same_track_as_the_contig_it_is_cut_from(pair):
    whole = load(pair)
    window = load(pair, start=22, end=60, sequence=make_sequence()[22:60])
    np.testing.assert_allclose(window, whole[22:60], equal_nan=True)


def test_a_soft_masked_lowercase_sequence_works(pair):
    np.testing.assert_allclose(load(pair, sequence=make_sequence().lower()), load(pair), equal_nan=True)


def test_covered_positions_off_cpgs_are_dropped_and_warned_about_when_frequent(tmp_path):
    pair = write_pair(tmp_path, 'wrong_genome', {**{p: (10, 0.5) for p in (10, 11)}, **{p: (10, 0.5) for p in range(100, 140)}})
    with pytest.warns(UserWarning, match='same genome'):
        track = load(pair)
    assert track[10] == track[11] == pytest.approx(0.5)
    assert np.isnan(track[100:140]).all()


def test_the_sequence_is_required_and_must_match_the_region(pair):
    with pytest.raises(ValueError, match='need the DNA sequence'):
        load_track(pair, 'chr1', 0, CONTIG_LENGTH)
    with pytest.raises(ValueError, match='has length'):
        load(pair, sequence='ACGT')


def test_unsupported_dicts_and_bins_raise(pair):
    with pytest.raises(NotImplementedError, match="exactly the keys"):
        load_track({'methyl': pair['methyl']}, 'chr1', 0, 10)
    with pytest.raises(NotImplementedError, match='bin_size=1'):
        load(pair, bin_size=2)


# ---- the handler -----------------------------------------------------------------------------------------------

def test_handler_pools_replicates_over_the_files_that_cover_a_site(tmp_path):
    rep1 = write_pair(tmp_path, 'rep1', {10: (10, 0.8), 11: (10, 0.8), 30: (10, 0.2), 31: (10, 0.2)})
    rep2 = write_pair(tmp_path, 'rep2', {10: (10, 0.4), 11: (10, 0.4)})
    sequence = make_sequence()
    handler = MultiFileCpGHandler(cpg_files=[rep1, rep2], combine_operation='valid_mean')
    fractions, valid = handler.load_cpg('chr1', 0, CONTIG_LENGTH, sequence=sequence)
    assert fractions[10] == fractions[11] == pytest.approx(0.6)       # mean of the two replicates
    assert fractions[30] == fractions[31] == pytest.approx(0.2)       # covered by one replicate only: not diluted
    assert valid[10] == 1.0 and valid[30] == 0.5 and valid[60] == 0.0
    # the default 'mean' keeps its behavior: a site missing from a file counts as 0 in that file
    plain = MultiFileCpGHandler(cpg_files=[rep1, rep2])
    assert plain.load_cpg('chr1', 0, CONTIG_LENGTH, sequence=sequence)[0][30] == pytest.approx(0.1)


def test_handler_batch_passes_each_region_its_sequence(pair):
    sequence = make_sequence()
    handler = MultiFileCpGHandler(cpg_files=[pair], combine_operation='valid_mean')
    samples = [{'source': 'chr1', 'start': 0, 'end': CONTIG_LENGTH}, {'source': 'chr1', 'start': 22, 'end': 60}]
    fractions_list, valid_list = handler.load_cpg_batch(samples, sequence_list=[sequence, sequence[22:60]])
    assert fractions_list[0][20] == fractions_list[0][21] == pytest.approx(0.25)
    np.testing.assert_allclose(fractions_list[1], fractions_list[0][22:60])
    with pytest.raises(ValueError, match='need the DNA sequence'):
        handler.load_cpg_batch(samples)


def test_handlers_that_do_not_need_the_sequence_ignore_it():
    handler = MultiBigWigCpGHandler(bigwig_files=[DATA / 'hg38_test_zeros.hg38.bigwig'])
    samples = [{'source': 'chr1', 'start': 1000, 'end': 1100}]
    with_sequence = handler.load_cpg_batch(samples, sequence_list=['N' * 100])
    without = handler.load_cpg_batch(samples)
    np.testing.assert_array_equal(with_sequence[0][0], without[0][0])


def test_handler_checks_that_both_files_of_a_pair_exist(tmp_path):
    pair = write_pair(tmp_path, 'x', {10: (10, 0.5)})
    os.remove(pair['cover'])
    with pytest.raises(OSError, match='does not exist'):
        MultiFileCpGHandler(cpg_files=[pair])


def test_a_single_file_pair_is_unaffected_by_the_combine_operation(pair):
    for operation in ('mean', 'valid_mean'):
        fractions, valid = MultiFileCpGHandler(cpg_files=[pair], combine_operation=operation).load_cpg('chr1', 0, CONTIG_LENGTH, sequence=make_sequence())
        assert fractions[10] == pytest.approx((0.5 * 10 + 1.0 * 20) / 30) and valid[10] == 1.0 and valid[0] == 0.0


# ---- the pair syntax of the atlas match file -------------------------------------------------------------------

HEADER = 'state_name\tmethylation_files\tatac_files\tatac_scale\tatac_clip\tcage_files\tcage_scale\tcage_clip\n'


@pytest.fixture
def match_setup(tmp_path):
    methylation = tmp_path / 'methylation'
    methylation.mkdir()
    reps = [write_pair(methylation, f'LINE.SRX{i}', {10: (10, 0.5), 11: (10, 0.5)}) for i in (1, 2)]
    atac = tmp_path / 'a.bw'
    os.symlink((DATA / 'hg38_test_zeros.bw').resolve(), atac)
    plain = tmp_path / 'plain.hg38.bigwig'
    os.symlink((DATA / 'hg38_test_zeros.hg38.bigwig').resolve(), plain)
    return tmp_path, methylation, reps, atac, plain


def make(tmp_path, methylation_cell, atac, methylation_directory=None):
    match_file = tmp_path / 'match.tsv'
    match_file.write_text(HEADER + f'LINE\t{methylation_cell}\t{atac}\t1\t32\t\t\t\n')
    return MultiMethylAtacCageAtlases(
        ref_genome=REF_GENOME, match_file=str(match_file), label_bin_size=32, label_num_bins=16384,
        methylation_directory=methylation_directory)


def test_pairs_in_the_match_file_use_the_bisulfite_handler_and_record_the_methyl_names(match_setup):
    tmp_path, methylation, reps, atac, plain = match_setup
    cell = ';'.join(f'LINE.SRX{i}.methyl.bw|LINE.SRX{i}.cover.bw' for i in (1, 2))
    handler = make(tmp_path, cell, atac, methylation_directory=str(methylation))
    cpg_handler = handler.labels_specifier_list[0]['cpg_handler']
    assert isinstance(cpg_handler, MultiFileCpGHandler) and cpg_handler.combine_operation == 'valid_mean'
    assert cpg_handler.cpg_files == reps
    assert handler.io_mappings_list[0]['methylation_files'] == ('LINE.SRX1.methyl.bw', 'LINE.SRX2.methyl.bw')


def test_pairs_can_be_absolute_paths_without_a_directory(match_setup):
    tmp_path, methylation, reps, atac, plain = match_setup
    cell = f"{reps[0]['methyl']}|{reps[0]['cover']}"
    handler = make(tmp_path, cell, atac)
    assert handler.labels_specifier_list[0]['cpg_handler'].cpg_files == [reps[0]]


def test_pairs_and_plain_files_cannot_be_mixed_and_pairs_are_for_methylation_only(match_setup):
    tmp_path, methylation, reps, atac, plain = match_setup
    with pytest.raises(ValueError, match='mixes'):
        make(tmp_path, f"{reps[0]['methyl']}|{reps[0]['cover']};{plain}", atac)
    with pytest.raises(ValueError, match='only methylation_files can have'):
        make(tmp_path, str(plain), f'{atac}|{atac}')
    with pytest.raises(ValueError, match='exactly one'):
        make(tmp_path, f"{reps[0]['methyl']}|{reps[0]['cover']}|{reps[0]['cover']}", atac)
