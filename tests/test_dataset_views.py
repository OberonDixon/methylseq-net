"""
A dataset file with a subset of the tasks of a dataset key (e.g. one cell line of the cell lines dataset) predicts and saves only its
tasks, through a view key added with ConditionedSeqNN.add_dataset_view, and the option restrict_to_dataset_tasks of Predictor.predict_dataset.
"""
from io import StringIO

import h5py
import pandas as pd
import pytest
import torch
import torch.nn as nn

from methylseqnet import predict as predict_module
from methylseqnet.dataset import CompositeDataset
from methylseqnet.model import ConditionedSeqNN


class StubDataset:
    def __init__(self, rows, columns=('channel', 'cell_type', 'state_name', 'data_type')):
        self.df = pd.DataFrame(rows, columns=list(columns))

    def __len__(self):
        return 1

    def get_io_mappings_df(self):
        return self.df.copy()


ATLAS = [(0, 0, 'Acinar', 'ATAC-seq'), (1, 1, 'Adipocyte', 'ATAC-seq'), (2, 1, 'Adipocyte', 'CAGE-seq')]
PHASED = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'GM12878', 'RNA-seq'), (2, 1, 'HepG2', 'Fiber-seq'), (3, 1, 'HepG2', 'RNA-seq'),
          (4, 2, 'K562', 'Fiber-seq'), (5, 2, 'K562', 'RNA-seq')]
UNPHASED = [(0, 0, 'GM12878', 'Fiber-seq'), (1, 0, 'GM12878', 'RNA-seq'), (2, 1, 'HepG2', 'Fiber-seq'), (3, 1, 'HepG2', 'RNA-seq')]
# absolute channels: atlas 0-2, phased 3-8 (GM12878 3-4, HepG2 5-6, K562 7-8); unphased shares GM12878 and HepG2 with phased
# absolute cell types: Acinar 0, Adipocyte 1, GM12878 2, HepG2 3, K562 4
OUT_TRACKS = 9
LENGTH = 7


def make_model(datasets=None, out_tracks=OUT_TRACKS):
    """A model with the io_mappings bookkeeping only; forward gives each channel its own constant, so the channels can be told apart."""
    datasets = datasets or {'atlas': StubDataset(ATLAS), 'phased': StubDataset(PHASED), 'unphased': StubDataset(UNPHASED)}
    model = ConditionedSeqNN.__new__(ConditionedSeqNN)
    nn.Module.__init__(model)
    model.out_tracks = out_tracks
    model.hooked_activations = {}
    model.hooked_supplemental_outputs = {}
    model.set_io_mappings(CompositeDataset(datasets).get_io_mappings_str())
    model.forward = lambda sequence, conditioning_state, dataset_key: (
        torch.arange(out_tracks, dtype=torch.float32).view(1, out_tracks, 1).expand(sequence.shape[0], out_tracks, LENGTH).clone())
    return model


def file_df(rows):
    return pd.DataFrame(rows, columns=['channel', 'cell_type', 'state_name', 'data_type'])


HEPG2_FILE = [(0, 0, 'HepG2', 'Fiber-seq'), (1, 0, 'HepG2', 'RNA-seq')]


def snapshot(model):
    return {
        'num_states': dict(model.num_states),
        'cell_types': {k: list(v) for k, v in model.cell_type_list_per_dataset.items()},
        'by_key': {k: dict(model.get_input_to_outputs_dict(k, absolute_and_relative_channels=True)) for k in model.dataset_keys},
        # (relative, absolute) cell types are per dataset key (set_io_mappings reads them for the keys of the table only): for 'all' they
        # would mix the relative numbering of different datasets, and nothing reads them, so a view's own numbering may appear there
        'by_key_relative_states': {k: dict(model.get_input_to_outputs_dict(k, absolute_and_relative_cell_types=True))
                                   for k in model.dataset_keys if k != 'all'},
    }


def test_view_of_one_cell_line():
    model = make_model()
    model.add_dataset_view('hepg2', 'phased', file_df(HEPG2_FILE))
    assert model.num_states['hepg2'] == 1 and model.cell_type_list_per_dataset['hepg2'] == [3]
    assert dict(model.get_input_to_outputs_dict('hepg2')) == {0: [0, 1]}          # relative, like the other dataset keys
    assert dict(model.get_input_to_outputs_dict('hepg2', absolute_and_relative_cell_types=True, absolute_and_relative_channels=True)) == \
        {(0, 3): [(0, 5), (1, 6)]}
    view = model.get_io_mappings_df().query("dataset_key == 'hepg2'")
    assert view['absolute_channel'].tolist() == [5, 6] and view['channel'].tolist() == [0, 1] and view['cell_type'].tolist() == [0, 0]
    assert 'hepg2' in model.dataset_keys


def test_existing_keys_and_all_are_unchanged():
    model = make_model()
    before = snapshot(model)
    model.add_dataset_view('hepg2', 'phased', file_df(HEPG2_FILE))
    after = snapshot(model)
    for what in before:
        for key in before[what]:
            assert after[what][key] == before[what][key], (what, key)
    assert model.num_states['all'] == 5 and dict(model.get_input_to_outputs_dict('all')) == {0: [0], 1: [1, 2], 2: [3, 4], 3: [5, 6], 4: [7, 8]}


def test_view_follows_the_order_of_the_files_tracks():
    model = make_model()
    model.add_dataset_view('swapped', 'phased', file_df([(0, 0, 'HepG2', 'RNA-seq'), (1, 0, 'HepG2', 'Fiber-seq')]))
    assert model.get_io_mappings_df().query("dataset_key == 'swapped'")['absolute_channel'].tolist() == [6, 5]


def test_view_of_several_cell_lines_has_several_states():
    model = make_model()
    rows = [(0, 0, 'K562', 'Fiber-seq'), (1, 0, 'K562', 'RNA-seq'), (2, 1, 'HepG2', 'Fiber-seq'), (3, 1, 'HepG2', 'RNA-seq')]
    model.add_dataset_view('two', 'phased', file_df(rows))
    assert model.num_states['two'] == 2 and model.cell_type_list_per_dataset['two'] == [4, 3]
    assert dict(model.get_input_to_outputs_dict('two', absolute_and_relative_cell_types=True, absolute_and_relative_channels=True)) == \
        {(0, 4): [(0, 7), (1, 8)], (1, 3): [(2, 5), (3, 6)]}


def test_view_of_one_task_of_a_state():
    model = make_model()
    model.add_dataset_view('rna', 'phased', file_df([(0, 0, 'HepG2', 'RNA-seq')]))
    assert dict(model.get_input_to_outputs_dict('rna', absolute_and_relative_cell_types=True, absolute_and_relative_channels=True)) == {(0, 3): [(0, 6)]}


def test_view_against_all_matches_tasks_shared_by_datasets_once():
    model = make_model()
    # GM12878 Fiber-seq is in phased and in unphased (one task), Adipocyte CAGE-seq only in the atlas
    model.add_dataset_view('mixed', 'all', file_df([(0, 0, 'GM12878', 'Fiber-seq'), (1, 1, 'Adipocyte', 'CAGE-seq')]))
    assert model.get_io_mappings_df().query("dataset_key == 'mixed'")['absolute_channel'].tolist() == [3, 2]


def test_predict_step_saves_only_the_views_channels_equal_to_the_full_keys():
    model = make_model()
    model.add_dataset_view('hepg2', 'phased', file_df(HEPG2_FILE))
    def batch(key):
        return {'sequence': torch.zeros(2, 1, 4, LENGTH), 'conditioning_state': torch.zeros(2, 1, 1, 3, LENGTH),
                'specifier': ['a', 'b'], 'dataset_key': [key] * 2}
    full = model.predict_step(batch('phased'), 0)['predictions']       # (2, variants, channels, L)
    view = model.predict_step(batch('hepg2'), 0)['predictions']
    assert full.shape[2] == 6 and view.shape == (2, 1, 2, LENGTH)
    # phased channels 3-8 are positions 0-5 of the full predictions, HepG2 is positions 2 and 3 of them
    assert torch.equal(view, full[:, :, [2, 3], :])
    # a key without a view still gives every task of the key
    assert model.predict_step(batch('atlas'), 0)['predictions'].shape[2] == 3
    assert model.predict_step(batch('all'), 0)['predictions'].shape[2] == OUT_TRACKS


def test_errors():
    model = make_model()
    with pytest.raises(ValueError, match='not found'):
        model.add_dataset_view('v', 'nothing', file_df(HEPG2_FILE))
    with pytest.raises(ValueError, match='already exists'):
        model.add_dataset_view('phased', 'phased', file_df(HEPG2_FILE))
    with pytest.raises(ValueError, match='not in dataset key'):
        model.add_dataset_view('v', 'unphased', file_df([(0, 0, 'K562', 'Fiber-seq')]))   # K562 is not in the unphased dataset
    with pytest.raises(ValueError, match='not in dataset key'):
        model.add_dataset_view('v', 'phased', file_df([(0, 0, 'HepG2', 'CAGE-seq')]))
    with pytest.raises(ValueError, match='no state_name'):
        model.add_dataset_view('v', 'phased', file_df(HEPG2_FILE).drop(columns='state_name'))
    with pytest.raises(ValueError, match='without a state_name'):
        model.add_dataset_view('v', 'phased', file_df([(0, 0, '', 'Fiber-seq')]))
    with pytest.raises(ValueError, match='same state_name and data_type'):
        model.add_dataset_view('v', 'phased', file_df([(0, 0, 'HepG2', 'Fiber-seq'), (1, 0, 'HepG2', 'Fiber-seq')]))
    with pytest.raises(ValueError, match='several states of the model'):
        model.add_dataset_view('v', 'phased', file_df([(0, 0, 'HepG2', 'Fiber-seq'), (1, 0, 'K562', 'Fiber-seq')]))
    with pytest.raises(ValueError, match='several cell_types'):
        model.add_dataset_view('v', 'phased', file_df([(0, 0, 'HepG2', 'Fiber-seq'), (1, 1, 'HepG2', 'RNA-seq')]))
    assert 'v' not in model.dataset_keys        # failed views leave the model untouched


def test_view_works_for_a_model_of_any_size():
    # a one-cell-line model: the view of its one cell line has the same tasks as the key; a one-task view of a bigger one is also fine
    rows = [(0, 0, 'HepG2', 'Fiber-seq'), (1, 0, 'HepG2', 'RNA-seq')]
    model = make_model({'lines': StubDataset(rows)}, out_tracks=2)
    model.add_dataset_view('same', 'lines', file_df(rows))
    model.add_dataset_view('one', 'lines', file_df([(0, 0, 'HepG2', 'RNA-seq')]))
    assert model.num_states['same'] == model.num_states['one'] == 1
    assert model.get_io_mappings_df().query("dataset_key == 'same'")['absolute_channel'].tolist() == [0, 1]
    assert model.get_io_mappings_df().query("dataset_key == 'one'")['absolute_channel'].tolist() == [1]


def test_model_without_state_names_cannot_match_by_name():
    columns = ('channel', 'cell_type', 'data_type')
    model = make_model({'a': StubDataset([(0, 0, 'Fiber-seq'), (1, 0, 'RNA-seq')], columns)}, out_tracks=2)
    with pytest.raises(ValueError, match="model's io_mappings have no state_name"):
        model.add_dataset_view('v', 'a', file_df(HEPG2_FILE))


# ---- Predictor.predict_dataset(restrict_to_dataset_tasks=True)

def write_dataset_file(directory, name, rows, io_mappings=True):
    path = directory / name
    with h5py.File(path, 'w') as f:
        if io_mappings:
            f.attrs['io_mappings'] = file_df(rows).to_csv(sep='\t', index=False)
    return path


@pytest.fixture
def recorded(monkeypatch):
    calls = {}

    class StubDataModule:
        def __init__(self, **kwargs):
            calls['dataset_path'] = kwargs['predict_dataset_file']
            calls['transforms'] = kwargs.get('transforms', 'not passed')
        def setup(self, stage):
            pass

    class StubTrainer:
        def __init__(self, **kwargs):
            pass
        def predict(self, **kwargs):
            calls['predicted'] = True

    class StubWriter:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(predict_module, 'MethylSeqDataModule', StubDataModule)
    monkeypatch.setattr(predict_module, 'Trainer', StubTrainer)
    monkeypatch.setattr(predict_module, 'HDF5PredictionWriter', StubWriter)
    return calls


def make_predictor(model):
    predictor = predict_module.Predictor.__new__(predict_module.Predictor)
    predictor.model = model
    return predictor


def test_predict_dataset_restricts_to_the_files_tasks(tmp_path, recorded):
    (tmp_path / 'HepG2').mkdir()
    path = write_dataset_file(tmp_path / 'HepG2', 'fold3.h5', HEPG2_FILE)
    predictor = make_predictor(make_model())
    predictor.predict_dataset({'phased': path}, tmp_path / 'out', restrict_to_dataset_tasks=True)
    (view_key, file), = recorded['dataset_path'].items()
    assert view_key == 'phased:HepG2/fold3' and file == path and recorded['predicted']
    assert predictor.model.get_io_mappings_df().query("dataset_key == @view_key")['absolute_channel'].tolist() == [5, 6]
    # a second call with the same file reuses the view
    predictor.predict_dataset({'phased': path}, tmp_path / 'out', restrict_to_dataset_tasks=True)


def test_predict_dataset_default_keeps_all_tasks_of_the_key(tmp_path, recorded):
    path = write_dataset_file(tmp_path, 'fold3.h5', HEPG2_FILE)
    predictor = make_predictor(make_model())
    keys_before = set(predictor.model.dataset_keys)
    predictor.predict_dataset({'phased': path}, tmp_path / 'out')
    assert recorded['dataset_path'] == {'phased': path} and set(predictor.model.dataset_keys) == keys_before


def test_predict_dataset_restriction_needs_a_dict_and_io_mappings(tmp_path, recorded):
    path = write_dataset_file(tmp_path, 'fold3.h5', HEPG2_FILE)
    with pytest.raises(ValueError, match='as \\{dataset_key: file\\}'):
        make_predictor(make_model()).predict_dataset(path, tmp_path / 'out', restrict_to_dataset_tasks=True)
    bare = write_dataset_file(tmp_path, 'bare.h5', [], io_mappings=False)
    with pytest.raises(KeyError):
        make_predictor(make_model()).predict_dataset({'phased': bare}, tmp_path / 'out', restrict_to_dataset_tasks=True)


def test_predict_dataset_passes_no_transforms_by_default(tmp_path, recorded):
    # the data module must never fall back to the transforms bound by the checkpoint's gin config (training augmentations)
    path = write_dataset_file(tmp_path, 'fold3.h5', HEPG2_FILE)
    make_predictor(make_model()).predict_dataset({'phased': path}, tmp_path / 'out')
    assert recorded['transforms'] == ()
    marker = (object,)
    make_predictor(make_model()).predict_dataset({'phased': path}, tmp_path / 'out', transforms=marker)
    assert recorded['transforms'] == marker


def test_supplemental_outputs_default_is_the_same_for_api_and_cli():
    import argparse, inspect
    predictor_default = inspect.signature(predict_module.Predictor.__init__).parameters['supplemental_outputs'].default
    assert predictor_default is None          # resolved to DEFAULT_SUPPLEMENTAL_OUTPUTS in __init__; set() still means none
    assert set(predict_module.DEFAULT_SUPPLEMENTAL_OUTPUTS) == {
        'conditional_seq_rep', 'unconditional_seq_rep', 'true_conditioning_state_rep', 'imputed_conditioning_state_rep', 'cpg_density'}
