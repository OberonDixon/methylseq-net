"""
Datasets that describe the same tasks share them: io_mappings rows with the same state_name and data_type are one task
(one output channel) and the same state_name is one conditioning state (see CompositeDataset.get_io_mappings_str).
"""
import warnings
from io import StringIO

import pandas as pd
import pytest
import torch.nn as nn

from methylseqnet.dataset import CompositeDataset
from methylseqnet.model import ConditionedSeqNN


class StubDataset:
    """Just the part of a dataset that CompositeDataset reads: a length and the io_mappings."""

    def __init__(self, rows, columns=('channel', 'cell_type', 'state_name', 'data_type')):
        self.df = pd.DataFrame(rows, columns=list(columns))

    def __len__(self):
        return 1

    def get_io_mappings_df(self):
        return self.df.copy()


def combined(**datasets):
    return pd.read_csv(StringIO(CompositeDataset(datasets).get_io_mappings_str()), sep='\t')


def consecutive_absolute_columns(dfs):
    """The numbering of datasets that share nothing: the channels and states of each dataset follow those of the previous one."""
    channel_offset, cell_type_offset, out = 0, 0, []
    for df in dfs:
        out.append((df['channel'] + channel_offset, df['cell_type'] + cell_type_offset))
        channel_offset += df['channel'].max() + 1
        cell_type_offset += df['cell_type'].max() + 1
    return out


ATLAS = [(0, 0, 'Acinar', 'ATAC-seq'), (1, 1, 'Adipocyte', 'ATAC-seq'), (2, 1, 'Adipocyte', 'CAGE-seq')]
PHASED = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'GM12878', 'RNA-seq'), (2, 1, 'HepG2', 'Fiber-seq'), (3, 1, 'HepG2', 'RNA-seq')]
UNPHASED = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'GM12878', 'RNA-seq'), (2, 1, 'HepG2', 'Fiber-seq'), (3, 1, 'HepG2', 'RNA-seq')]


def test_disjoint_datasets_are_numbered_consecutively():
    datasets = {'atlas': StubDataset(ATLAS), 'cell_lines': StubDataset(PHASED)}
    df = combined(**datasets)
    expected = consecutive_absolute_columns([d.df for d in datasets.values()])
    assert df['absolute_channel'].tolist() == pd.concat([e[0] for e in expected]).tolist()
    assert df['absolute_cell_type'].tolist() == pd.concat([e[1] for e in expected]).tolist()
    assert df['absolute_channel'].tolist() == list(range(7))
    assert df['absolute_cell_type'].tolist() == [0, 1, 1, 2, 2, 3, 3]


def test_datasets_without_state_name_never_share():
    columns = ('channel', 'cell_type', 'data_type')
    rows = [(0, 0, 'ATAC-seq'), (1, 1, 'ATAC-seq')]
    datasets = {'a': StubDataset(rows, columns), 'b': StubDataset(rows, columns)}
    df = combined(**datasets)
    expected = consecutive_absolute_columns([d.df for d in datasets.values()])
    assert df['absolute_channel'].tolist() == pd.concat([e[0] for e in expected]).tolist() == [0, 1, 2, 3]
    assert df['absolute_cell_type'].tolist() == [0, 1, 2, 3]


def test_same_state_name_and_data_type_is_one_task():
    df = combined(atlas=StubDataset(ATLAS), phased=StubDataset(PHASED), unphased=StubDataset(UNPHASED))
    phased, unphased = df[df.dataset_key == 'phased'], df[df.dataset_key == 'unphased']
    assert phased['absolute_channel'].tolist() == unphased['absolute_channel'].tolist() == [3, 4, 5, 6]
    assert phased['absolute_cell_type'].tolist() == unphased['absolute_cell_type'].tolist() == [2, 2, 3, 3]
    # the tasks and states of the datasets that came first and are not shared keep their numbers
    assert df[df.dataset_key == 'atlas']['absolute_channel'].tolist() == [0, 1, 2]
    assert df['absolute_channel'].nunique() == 7 and df['absolute_cell_type'].nunique() == 4
    # relative indices, which are per dataset, never change
    assert unphased['channel'].tolist() == [0, 1, 2, 3] and unphased['cell_type'].tolist() == [0, 0, 1, 1]


def test_a_different_data_type_or_state_name_is_a_different_task():
    other = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'GM12878', 'CAGE-seq'), (2, 1, 'HepG2 treated', 'RNA-seq')]
    df = combined(phased=StubDataset(PHASED), other=StubDataset(other))
    other_df = df[df.dataset_key == 'other']
    # Fiber-seq of GM12878 is shared; CAGE-seq of the same state is a new task of the shared state; a new state_name is all new
    assert other_df['absolute_channel'].tolist() == [0, 4, 5]
    assert other_df['absolute_cell_type'].tolist() == [0, 0, 2]


def test_state_without_shared_tracks_still_shares_the_state():
    other = [(0, 0, 'GM12878', 'ATAC-seq')]
    df = combined(phased=StubDataset(PHASED), other=StubDataset(other))
    row = df[df.dataset_key == 'other'].iloc[0]
    assert row['absolute_cell_type'] == 0 and row['absolute_channel'] == 4


def test_partly_unnamed_dataset_is_not_shared():
    rows = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 1, None, 'Fiber-seq')]
    df = combined(a=StubDataset(PHASED), b=StubDataset(rows))
    b = df[df.dataset_key == 'b']
    assert b['absolute_channel'].tolist() == [0, 4]
    assert b['absolute_cell_type'].tolist() == [0, 2]


def test_one_state_name_for_two_cell_types_is_an_error():
    rows = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 1, 'GM12878', 'RNA-seq')]
    with pytest.raises(ValueError, match='several cell_types'):
        combined(a=StubDataset(rows))


def test_two_state_names_for_one_cell_type_is_an_error():
    rows = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'HepG2', 'RNA-seq')]
    with pytest.raises(ValueError, match='several state_names'):
        combined(a=StubDataset(rows))


def test_several_tracks_of_one_task_in_a_dataset_are_not_shared():
    per_file = [(0, 0, 'Heart', 'CAGE-seq'), (1, 0, 'Heart', 'CAGE-seq'), (2, 0, 'Heart', 'ATAC-seq')]
    merged = [(0, 0, 'Heart', 'CAGE-seq'), (1, 0, 'Heart', 'ATAC-seq')]
    with pytest.warns(UserWarning, match='not shared'):
        df = combined(per_file=StubDataset(per_file), merged=StubDataset(merged))
    assert df[df.dataset_key == 'per_file']['absolute_channel'].tolist() == [0, 1, 2]
    # the unique ATAC-seq track is shared, the CAGE-seq tracks of the per-file dataset are not
    assert df[df.dataset_key == 'merged']['absolute_channel'].tolist() == [3, 2]
    assert df['absolute_cell_type'].nunique() == 1


def test_no_warning_when_nothing_is_duplicated():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        combined(phased=StubDataset(PHASED), unphased=StubDataset(UNPHASED))


def test_io_mappings_are_computed_once():
    composite = CompositeDataset({'a': StubDataset(ATLAS)})
    assert composite.get_io_mappings_str() is composite.get_io_mappings_str()


def make_model(io_mappings_str, out_tracks):
    """A model with just the io_mappings bookkeeping (no layers)."""
    model = ConditionedSeqNN.__new__(ConditionedSeqNN)
    nn.Module.__init__(model)
    model.out_tracks = out_tracks
    model.set_io_mappings(io_mappings_str)
    return model


def test_model_bookkeeping_without_sharing():
    datasets = {'atlas': StubDataset(ATLAS), 'cell_lines': StubDataset(PHASED)}
    model = make_model(CompositeDataset(datasets).get_io_mappings_str(), out_tracks=7)
    assert model.num_states == {'atlas': 2, 'cell_lines': 2, 'all': 4}
    assert model.cell_type_list_per_dataset == {'atlas': [0, 1], 'cell_lines': [2, 3], 'all': [0, 1, 2, 3]}
    assert dict(model.get_input_to_outputs_dict('all')) == {0: [0], 1: [1, 2], 2: [3, 4], 3: [5, 6]}
    assert dict(model.get_input_to_outputs_dict('cell_lines')) == {0: [0, 1], 1: [2, 3]}


def test_model_bookkeeping_with_shared_tasks():
    datasets = {'atlas': StubDataset(ATLAS), 'phased': StubDataset(PHASED), 'unphased': StubDataset(UNPHASED)}
    model = make_model(CompositeDataset(datasets).get_io_mappings_str(), out_tracks=7)
    assert model.num_states == {'atlas': 2, 'phased': 2, 'unphased': 2, 'all': 4}
    assert model.cell_type_list_per_dataset['phased'] == model.cell_type_list_per_dataset['unphased'] == [2, 3]
    assert model.cell_type_list_per_dataset['all'] == [0, 1, 2, 3]
    # a shared task is one channel of its state, listed once for all datasets together
    assert dict(model.get_input_to_outputs_dict('all')) == {0: [0], 1: [1, 2], 2: [3, 4], 3: [5, 6]}
    # and each dataset still selects its own channels, in its own order
    for key in ('phased', 'unphased'):
        assert dict(model.get_input_to_outputs_dict(key)) == {0: [0, 1], 1: [2, 3]}
        assert dict(model.get_input_to_outputs_dict(key, absolute_and_relative_channels=True)) == \
            {0: [(0, 3), (1, 4)], 1: [(2, 5), (3, 6)]}
    assert model.get_io_mappings_df().query("dataset_key == 'unphased'")['absolute_channel'].tolist() == [3, 4, 5, 6]


def test_model_out_tracks_must_count_the_shared_tasks_once():
    datasets = {'phased': StubDataset(PHASED), 'unphased': StubDataset(UNPHASED)}
    io_mappings_str = CompositeDataset(datasets).get_io_mappings_str()
    make_model(io_mappings_str, out_tracks=4)
    with pytest.raises(AssertionError):
        make_model(io_mappings_str, out_tracks=8)
