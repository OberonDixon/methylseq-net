import os
from pathlib import Path

import pytest

from methylseqnet.builders import MultiMethylAtacCageAtlases

DATA = Path(__file__).parent / 'data'
REF_GENOME = '/clusterfs/nilah/oberon/genomes/hg38.fa'
HEADER = 'state_name\tmethylation_files\tatac_files\tatac_scale\tatac_clip\tcage_files\tcage_scale\tcage_clip\n'


@pytest.fixture
def atlas_dirs(tmp_path):
    """Methylation, ATAC and CAGE directories with a few files each (CAGE files are empty: label handlers do not open
    their files until labels are loaded when there is no count normalization). One CAGE name contains a comma, as the
    real FANTOM5 library names do."""
    dirs = {name: tmp_path / name for name in ('methylation', 'atac', 'cage')}
    for directory in dirs.values():
        directory.mkdir()
    for name in ('m1.hg38.bigwig', 'm2.hg38.bigwig'):
        os.symlink((DATA / 'hg38_test_zeros.hg38.bigwig').resolve(), dirs['methylation'] / name)
    for name in ('a1.bw', 'a2 with space.bw'):
        os.symlink((DATA / 'hg38_test_zeros.bw').resolve(), dirs['atac'] / name)
    for name in ('c1.sorted.bed.gz', 'c2, donor1.sorted.bed.gz'):
        (dirs['cage'] / name).touch()
    return dirs


def write_match_file(tmp_path, *rows, header=HEADER):
    path = tmp_path / 'match.tsv'
    path.write_text(header + ''.join('\t'.join(row) + '\n' for row in rows))
    return str(path)


def make_handler(tmp_path, dirs, *rows, header=HEADER, use_directories=True, **kwargs):
    directories = {f'{name}_directory': str(directory) for name, directory in dirs.items()} if use_directories else {}
    return MultiMethylAtacCageAtlases(
        ref_genome=REF_GENOME,
        match_file=write_match_file(tmp_path, *rows, header=header),
        label_bin_size=32,
        label_num_bins=16384,
        **directories,
        **kwargs,
    )


ROWS = [
    ('state one', 'm1.hg38.bigwig', 'a1.bw', '2', '32', 'c1.sorted.bed.gz', '128', '384'),
    ('state two', 'm1.hg38.bigwig;m2.hg38.bigwig', 'a1.bw;a2 with space.bw', '1', '16', 'c1.sorted.bed.gz;c2, donor1.sorted.bed.gz', '64', '100'),
    ('state three', 'm2.hg38.bigwig', 'a2 with space.bw', '1', '16', '', '', ''),
]


def test_merged_tasks_files_and_state_names(tmp_path, atlas_dirs):
    handler = make_handler(tmp_path, atlas_dirs, *ROWS)
    assert handler.state_names == ['state one', 'state two', 'state three']
    assert handler.cell_types == 3
    # merged: one ATAC task per row, and one CAGE task for each row that has CAGE
    assert [(m['cell_type'], m['data_type']) for m in handler.io_mappings_list] == [
        (0, 'ATAC-seq'), (0, 'CAGE-seq'), (1, 'ATAC-seq'), (1, 'CAGE-seq'), (2, 'ATAC-seq')]
    assert handler.num_tracks == 5
    assert [m['channel'] for m in handler.io_mappings_list] == list(range(5))
    assert [m['state_name'] for m in handler.io_mappings_list] == ['state one'] * 2 + ['state two'] * 2 + ['state three']
    two_atac, two_cage = handler.io_mappings_list[2], handler.io_mappings_list[3]
    assert two_atac['methylation_files'] == ('m1.hg38.bigwig', 'm2.hg38.bigwig')
    assert two_atac['label_files'] == ('a1.bw', 'a2 with space.bw')
    assert two_cage['label_files'] == ('c1.sorted.bed.gz', 'c2, donor1.sorted.bed.gz')  # a comma in a name is fine
    # handlers carry the resolved files and the scale and clip of the row
    spec = handler.labels_specifier_list[1]
    assert [Path(f).name for f in spec['cpg_handler'].bigwig_files] == ['m1.hg38.bigwig', 'm2.hg38.bigwig']
    atac_handler, cage_handler = spec['label_handlers']
    assert (atac_handler.scale, atac_handler.clip) == (1, 16)
    assert (cage_handler.scale, cage_handler.clip) == (64, 100)
    assert spec['indices'] == [2, 3]


def test_unmerged_tasks_are_per_file(tmp_path, atlas_dirs):
    handler = make_handler(tmp_path, atlas_dirs, *ROWS, merge_labels=False)
    # state one: 1 ATAC + 1 CAGE; state two: 2 ATAC + 2 CAGE; state three: 1 ATAC
    assert [m['data_type'] for m in handler.io_mappings_list] == ['ATAC-seq', 'CAGE-seq'] + ['ATAC-seq'] * 2 + ['CAGE-seq'] * 2 + ['ATAC-seq']
    assert [m['label_files'] for m in handler.io_mappings_list] == [
        ('a1.bw',), ('c1.sorted.bed.gz',), ('a1.bw',), ('a2 with space.bw',),
        ('c1.sorted.bed.gz',), ('c2, donor1.sorted.bed.gz',), ('a2 with space.bw',)]
    assert [m['cell_type'] for m in handler.io_mappings_list] == [0, 0, 1, 1, 1, 1, 2]


def test_absolute_paths_override_directories_and_directories_are_optional(tmp_path, atlas_dirs):
    absolute = lambda kind, name: str(atlas_dirs[kind] / name)
    row = ('abs', absolute('methylation', 'm1.hg38.bigwig'), absolute('atac', 'a1.bw'), '1', '16', '', '', '')
    # no directories at all
    handler = make_handler(tmp_path, atlas_dirs, row, use_directories=False)
    assert handler.io_mappings_list[0]['label_files'] == ('a1.bw',)
    # directories configured, but pointing somewhere else: the absolute paths still resolve
    elsewhere = {name: tmp_path / 'nonexistent' for name in atlas_dirs}
    handler = make_handler(tmp_path, elsewhere, row)
    assert Path(handler.labels_specifier_list[0]['cpg_handler'].bigwig_files[0]) == atlas_dirs['methylation'] / 'm1.hg38.bigwig'


def test_relative_directories_are_allowed(tmp_path, atlas_dirs, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative_dirs = {name: Path(directory.name) for name, directory in atlas_dirs.items()}
    handler = make_handler(tmp_path, relative_dirs, ROWS[0])
    assert handler.io_mappings_list[0]['label_files'] == ('a1.bw',)


def test_extra_columns_and_column_order_and_comments(tmp_path, atlas_dirs):
    header = 'notes\tcage_clip\tcage_scale\tcage_files\tatac_clip\tatac_scale\tatac_files\tmethylation_files\tstate_name\n'
    rows = [('a note', '384', '128', 'c1.sorted.bed.gz', '32', '2', 'a1.bw', 'm1.hg38.bigwig', 'reordered')]
    path = tmp_path / 'match.tsv'
    path.write_text('# a comment\n\n' + header + '\t'.join(rows[0]) + '\n')
    handler = MultiMethylAtacCageAtlases(
        ref_genome=REF_GENOME, match_file=str(path), label_bin_size=32, label_num_bins=16384,
        **{f'{name}_directory': str(directory) for name, directory in atlas_dirs.items()})
    assert handler.state_names == ['reordered']
    atac_handler, cage_handler = handler.labels_specifier_list[0]['label_handlers']
    assert (atac_handler.scale, atac_handler.clip, cage_handler.scale, cage_handler.clip) == (2, 32, 128, 384)


@pytest.mark.parametrize('row, error, match', [
    (('x', 'missing.hg38.bigwig', 'a1.bw', '1', '16', '', '', ''), OSError, 'does not exist'),
    (('x', 'm1.hg38.bigwig', 'missing.bw', '1', '16', '', '', ''), OSError, 'does not exist'),
    (('x', '', 'a1.bw', '1', '16', '', '', ''), ValueError, 'methylation_files is required'),
    (('x', 'm1.hg38.bigwig', '', '', '', '', '', ''), ValueError, 'at least one of'),
    (('x', 'm1.hg38.bigwig', 'a1.bw', '', '16', '', '', ''), ValueError, 'atac_scale must be a number'),
    (('x', 'm1.hg38.bigwig', '', '', '', 'c1.sorted.bed.gz', '1', 'big'), ValueError, 'cage_clip must be a number'),
    (('', 'm1.hg38.bigwig', 'a1.bw', '1', '16', '', '', ''), ValueError, 'state_name is required'),
])
def test_invalid_rows_raise(tmp_path, atlas_dirs, row, error, match):
    with pytest.raises(error, match=match):
        make_handler(tmp_path, atlas_dirs, row)


def test_duplicate_state_names_raise(tmp_path, atlas_dirs):
    row = ROWS[0]
    with pytest.raises(ValueError, match='duplicate state_name'):
        make_handler(tmp_path, atlas_dirs, row, row)


def test_relative_name_without_directory_raises(tmp_path, atlas_dirs):
    with pytest.raises(ValueError, match='not an absolute path'):
        make_handler(tmp_path, atlas_dirs, ROWS[0], use_directories=False)


def test_missing_column_raises(tmp_path, atlas_dirs):
    with pytest.raises(ValueError, match='missing columns'):
        make_handler(tmp_path, atlas_dirs, ('x', 'm1.hg38.bigwig'), header='state_name\tmethylation_files\n')


def test_test_data_match_file(atlas_dirs):
    """The match file that the preprocessing integration test uses parses (ATAC only, 4 states)."""
    handler = MultiMethylAtacCageAtlases(
        ref_genome=REF_GENOME, match_file=str(DATA / 'cell_type_matching_test.tsv'),
        methylation_directory=str(DATA), atac_directory=str(DATA), cage_directory=str(DATA),
        label_bin_size=32, label_num_bins=16384)
    assert [m['state_name'] for m in handler.io_mappings_list] == ['test_1', 'test_2', 'test_3', 'test_4']
    assert {m['data_type'] for m in handler.io_mappings_list} == {'ATAC-seq'}
