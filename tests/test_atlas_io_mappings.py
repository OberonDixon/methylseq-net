import os
from pathlib import Path

import pytest

from methylseqnet.builders import MultiMethylAtacCageAtlases

DATA = Path(__file__).parent / 'data'
REF_GENOME = '/clusterfs/nilah/oberon/genomes/hg38.fa'


@pytest.mark.parametrize('merge_labels', [True, False])
def test_io_mappings_data_types_and_state_names(tmp_path, merge_labels):
    """Each task's data_type must match its assay, whether the labels are merged per cell type or kept per file."""
    methylation_dir, atac_dir, cage_dir = (tmp_path / name for name in ('methylation', 'atac', 'cage'))
    for directory in (methylation_dir, atac_dir, cage_dir):
        directory.mkdir()
    os.symlink((DATA / 'hg38_test_zeros.hg38.bigwig').resolve(), methylation_dir / 'test.hg38.bigwig')
    os.symlink((DATA / 'hg38_test_zeros.bw').resolve(), atac_dir / 'test.bw')
    # label handlers do not open their files until labels are loaded (no count normalization), so an empty file suffices
    (cage_dir / 'test.sorted.bed.gz').touch()

    handler = MultiMethylAtacCageAtlases(
        ref_genome=REF_GENOME,
        methylation_directory=str(methylation_dir),
        atac_directory=str(atac_dir),
        cage_directory=str(cage_dir),
        match_file=str(DATA / 'cell_type_matching_test.tsv'),
        label_bin_size=32,
        label_num_bins=16384,
        merge_labels=merge_labels,
    )
    # the test match file has 4 rows, each with one ATAC and one CAGE file
    data_types = [mapping['data_type'] for mapping in handler.io_mappings_list]
    assert sorted(data_types) == ['ATAC-seq'] * 4 + ['CAGE-seq'] * 4
    for mapping in handler.io_mappings_list:
        expected_stem = 'test' if mapping['data_type'] == 'ATAC-seq' else 'test.sorted.bed'
        if not merge_labels:
            assert mapping['label_files'] == expected_stem
    assert [mapping['state_name'] for mapping in handler.io_mappings_list if mapping['data_type'] == 'CAGE-seq'] \
        == ['test_1', 'test_2', 'test_3', 'test_4']
