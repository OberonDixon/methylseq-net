import pytest
from methylseqnet.builders import PhasedFiberRNA

HEADER = '\t'.join(PhasedFiberRNA.TSV_COLUMNS)


def write_tsv(tmp_path, *rows):
    path = tmp_path / 'cell_lines.tsv'
    path.write_text('\n'.join([HEADER, *['\t'.join(row) for row in rows]]) + '\n')
    return path


def test_parse_multiple_cell_lines_with_omitted_tasks(tmp_path):
    path = write_tsv(
        tmp_path,
        ['A', 'm1;m2', 'f1;f2', 'a1,l1,n1;a2,l2,n2', 'r1;r2', 'u'],
        ['B', 'm1;m2', 'f1;f2', 'None', 'None', 'None'],
        ['C', 'm1;m2', '', '', 'r1;r2', 'u'],
    )
    a, b, c = PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=2)
    assert a['fiberseq_depth_files'] == [['a1', 'l1', 'n1'], ['a2', 'l2', 'n2']]
    assert a['rna_files'] == ['r1', 'r2'] and a['unphased_rna_file'] == 'u'
    assert b['rna_files'] is None and b['unphased_rna_file'] is None
    assert c['fiberseq_files'] is None and c['fiberseq_depth_files'] is None


def test_parse_reads_state_name(tmp_path):
    path = write_tsv(tmp_path, ['HepG2', 'm1;m2', 'f1;f2', 'None', 'None', 'None'])
    assert PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=2)[0]['state_name'] == 'HepG2'


def test_parse_unphased(tmp_path):
    path = write_tsv(tmp_path, ['A', 'm', 'f', 'None', 'r', 'u'])
    assert PhasedFiberRNA._parse_cell_lines_tsv(path, num_phases=1)[0]['methylation_files'] == ['m']


@pytest.mark.parametrize('row', [
    ['A', 'm1;m2', 'f1', 'None', 'r1;r2', 'u'],          # wrong number of phases
    ['A', 'None', 'f1;f2', 'None', 'None', 'None'],      # missing methylation
    ['A', 'm1;m2', 'None', 'a1;a2', 'None', 'None'],     # depth without fiberseq
    ['A', 'm1;m2', 'None', 'None', 'None', 'u'],         # unphased RNA without RNA
    ['', 'm1;m2', 'f1;f2', 'None', 'None', 'None'],      # missing state_name
])
def test_parse_rejects_invalid_rows(tmp_path, row):
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(write_tsv(tmp_path, row), num_phases=2)


def test_parse_rejects_duplicate_names_and_bad_header(tmp_path):
    row = ['A', 'm1;m2', 'f1;f2', 'None', 'None', 'None']
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(write_tsv(tmp_path, row, row), num_phases=2)
    bad = tmp_path / 'bad.tsv'
    bad.write_text('cell_line\tmethylation_files\n')
    with pytest.raises(ValueError):
        PhasedFiberRNA._parse_cell_lines_tsv(bad, num_phases=2)
