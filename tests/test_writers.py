import pytest
import tempfile
import shutil
import os
import h5py
import numpy as np
import torch
from unittest.mock import Mock, MagicMock

from methylseqnet.writers import HDF5PredictionWriter

def test_hdf5_prediction_writer():
    """Test HDF5PredictionWriter callback with dummy data and temporary directory."""
    
    # Create temporary directory that auto-cleans
    with tempfile.TemporaryDirectory() as temp_dir:
        io_mappings_str = "mapping"
        # Initialize the callback
        writer = HDF5PredictionWriter(
            output_dir=temp_dir,
            write_interval="batch",
        )
        
        # Create mock train and pl_module
        mock_train = Mock()
        mock_train.global_rank = 0  # Simulate rank 0
        mock_train.world_size = 1
        mock_pl_module = Mock()
        mock_pl_module.targets_from_batch = lambda batch: batch['target']  # Identity function for trimming
        mock_pl_module.io_mappings_str = io_mappings_str
        
        pred_shape = (1, 10, 3)  # Example prediction shape
        
        # Batch 1 data
        predictions_1 = torch.randn(4, *pred_shape)
        specifiers_1 = [f"sample_{i}" for i in range(4)]
        batch_indices_1 = [0, 1, 2, 3]
        
        prediction_1 = {
            "predictions": predictions_1,
            "specifier": specifiers_1
        }

        mock_batch_1 = {
            'sequence':Mock(),
            'target':torch.randn(4, *pred_shape),
            'mask':Mock(),
            'specifier':Mock(),
        }
        
        # Batch 2 data (simulate non-contiguous indices)
        predictions_2 = torch.randn(3, *pred_shape)
        specifiers_2 = [f"sample_{i}" for i in range(4, 7)]
        batch_indices_2 = [4, 5, 6]
        
        prediction_2 = {
            "predictions": predictions_2,
            "specifier": specifiers_2
        }

        mock_batch_2 = {
            'sequence':Mock(),
            'target':torch.randn(3, *pred_shape),
            'mask':Mock(),
            'specifier':Mock(),
        }
        
        # Test writing first batch
        writer.write_on_batch_end(
            train=mock_train,
            pl_module=mock_pl_module,
            prediction=prediction_1,
            batch_indices=batch_indices_1,
            batch=mock_batch_1,
            batch_idx=0,
            dataloader_idx=0
        )
        
        # Test writing second batch
        writer.write_on_batch_end(
            train=mock_train,
            pl_module=mock_pl_module,
            prediction=prediction_2,
            batch_indices=batch_indices_2,
            batch=mock_batch_2,
            batch_idx=1,
            dataloader_idx=0
        )
        
        # Test prediction end (closes files)
        writer.on_predict_end(mock_train, mock_pl_module)
        
        # Verify the HDF5 file was created and contains expected data
        h5_path = os.path.join(temp_dir, "predictions.h5")
        assert os.path.exists(h5_path), "HDF5 file should be created"
        
        # Read and verify the data
        with h5py.File(h5_path, "r") as f:
            # Check datasets exist
            assert "predictions" in f, "Predictions dataset should exist"
            assert "indices" in f, "Indices dataset should exist"
            assert "specifier" in f, "Specifier dataset should exist"
            
            # Check io_mappings attribute
            assert f.attrs['io_mappings'] == io_mappings_str, "IO mappings should be stored as attribute"
            
            # Check data shapes and content
            stored_predictions = f["predictions"][:]
            stored_indices = f["indices"][:]
            stored_specifiers = f["specifier"][:]
            
            # Should have 7 samples total (indices 0-6)
            assert stored_predictions.shape[0] == 7, "Should have 7 prediction samples"
            assert stored_indices.shape[0] == 7, "Should have 7 index samples"
            assert stored_specifiers.shape[0] == 7, "Should have 7 specifier samples"
            
            # Check prediction shape matches
            assert stored_predictions.shape[1:] == pred_shape, f"Prediction shape should be {pred_shape}"
            
            # Verify indices are correct
            expected_indices = np.array([0, 1, 2, 3, 4, 5, 6])
            np.testing.assert_array_equal(stored_indices[:7], expected_indices)
            
            # Verify some predictions match (first batch)
            np.testing.assert_array_almost_equal(
                stored_predictions[0], 
                predictions_1[0].detach().cpu().numpy(),
                decimal=5
            )
            
            # Verify specifiers
            expected_specifiers = [f"sample_{i}".encode('utf-8') for i in range(7)]
            assert list(stored_specifiers[:7]) == expected_specifiers


def test_hdf5_prediction_writer_file_cleanup():
    """Test that files are properly closed and cleaned up."""
    
    with tempfile.TemporaryDirectory() as temp_dir:
        writer = HDF5PredictionWriter(output_dir=temp_dir)
        
        # Create mock data
        mock_train = Mock()
        mock_train.global_rank = 0
        mock_train.world_size = 1
        mock_pl_module = Mock()
        mock_pl_module.targets_from_batch = lambda batch: batch['target']  # Identity function for trimming
        mock_pl_module.io_mappings_str = ""
        
        predictions = torch.randn(2, 5, 3)
        pred_shape = predictions.shape[1:]
        specifiers = ["sample_0", "sample_1"]
        batch_indices = [0, 1]
        
        prediction = {
            "predictions": predictions,
            "specifier": specifiers
        }

        mock_batch = {
            'sequence':Mock(),
            'target':torch.randn(2, *pred_shape),
            'mask':Mock(),
            'specifier':Mock(),
        }
        
        # Write some data to create file handles
        writer.write_on_batch_end(
            train=mock_train,
            pl_module=mock_pl_module,
            prediction=prediction,
            batch_indices=batch_indices,
            batch=mock_batch,
            batch_idx=0,
            dataloader_idx=0
        )
        
        # Verify file handle exists
        assert len(writer.file_handles) == 1, "Should have one file handle"
        
        # Test _close_all method
        writer._close_all()
        assert len(writer.file_handles) == 0, "File handles should be cleared"
        
        # Test that __del__ doesn't crash (simulate garbage collection)
        writer.__del__()

# ---------------------------------------------------------------------------------------------------------------
# Multi-rank prediction: per-rank shards merged into the same predictions.h5 a single rank writes
# ---------------------------------------------------------------------------------------------------------------

from methylseqnet.writers import merge_prediction_shards, _shard_path


def _make_samples(n_samples, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "predictions": torch.tensor(rng.standard_normal((n_samples, 1, 6, 5)), dtype=torch.float32),
        "supp_rep": torch.tensor(rng.standard_normal((n_samples, 1, 4, 3)), dtype=torch.float32),
        "target": torch.tensor(rng.standard_normal((n_samples, 1, 6, 5)), dtype=torch.float32),
        "specifier": [f"chr{i % 3}:{i * 10}-{i * 10 + 7}|ünï" for i in range(n_samples)],
    }


def _train_mock(rank, world_size, barriers):
    train = Mock()
    train.global_rank = rank
    train.world_size = world_size
    train.is_global_zero = rank == 0
    train.strategy.barrier = lambda name=None: barriers.append((rank, name))
    return train


def _pl_module_mock():
    pl_module = Mock()
    pl_module.targets_from_batch = lambda batch: batch["target"]
    pl_module.io_mappings_str = "col_a\tcol_b\nx\ty\n"
    return pl_module


def _write_rank(writer, train, pl_module, samples, indices, batch_size=1):
    """Feed the samples at `indices` through the writer in batches of batch_size, as one rank would see them."""
    for batch_number, start in enumerate(range(0, len(indices), batch_size)):
        batch_indices = indices[start:start + batch_size]
        prediction = {
            "predictions": samples["predictions"][batch_indices],
            "supp_rep": samples["supp_rep"][batch_indices],
            "specifier": [samples["specifier"][i] for i in batch_indices],
        }
        batch = {"target": samples["target"][batch_indices]}
        writer.write_on_batch_end(train, pl_module, prediction, batch_indices, batch, batch_number, 0)


def _assert_h5_identical(path_a, path_b):
    with h5py.File(path_a, "r") as a, h5py.File(path_b, "r") as b:
        assert set(a.keys()) == set(b.keys())
        assert dict(a.attrs) == dict(b.attrs)
        for key in a:
            assert a[key].shape == b[key].shape, key
            assert a[key].dtype == b[key].dtype, key
            assert a[key].chunks == b[key].chunks, key
            assert a[key].maxshape == b[key].maxshape, key
            assert a[key].compression == b[key].compression, key
            assert dict(a[key].attrs) == dict(b[key].attrs), key
            assert np.array_equal(a[key][:], b[key][:]), key


def _run_single(output_dir, samples, no_targets=False):
    writer = HDF5PredictionWriter(output_dir=output_dir, no_targets=no_targets)
    train, pl_module = _train_mock(0, 1, []), _pl_module_mock()
    _write_rank(writer, train, pl_module, samples, list(range(len(samples["specifier"]))))
    writer.on_predict_end(train, pl_module)


def _run_ranks(output_dir, samples, indices_per_rank, no_targets=False, batch_size=1, keep_shards=False):
    """Simulate the ranks one after another in this process. Rank 0 goes last, as it merges once the others are done."""
    world_size = len(indices_per_rank)
    barriers = []
    pl_module = _pl_module_mock()
    writers = [HDF5PredictionWriter(output_dir=output_dir, no_targets=no_targets, keep_shards=keep_shards) for _ in range(world_size)]
    trains = [_train_mock(rank, world_size, barriers) for rank in range(world_size)]
    for rank in range(world_size):
        _write_rank(writers[rank], trains[rank], pl_module, samples, indices_per_rank[rank], batch_size)
    for rank in reversed(range(world_size)):
        writers[rank].on_predict_end(trains[rank], pl_module)
    return barriers


@pytest.mark.parametrize("no_targets", [False, True])
@pytest.mark.parametrize("n_samples,world_size", [(10, 2), (9, 2), (7, 3), (2, 2)])
def test_sharded_merge_identical_to_single_rank(tmp_path, n_samples, world_size, no_targets):
    samples = _make_samples(n_samples)
    _run_single(str(tmp_path / "single"), samples, no_targets=no_targets)
    # what Lightning's unrepeated distributed sampler gives: rank r gets samples r, r + world_size, ...
    indices_per_rank = [list(range(r, n_samples, world_size)) for r in range(world_size)]
    barriers = _run_ranks(str(tmp_path / "multi"), samples, indices_per_rank, no_targets=no_targets)
    _assert_h5_identical(tmp_path / "single" / "predictions.h5", tmp_path / "multi" / "predictions.h5")
    # shards cleaned up, and every rank passed both barriers
    assert not (tmp_path / "multi" / "_shards").exists()
    assert sorted(barriers) == sorted((r, name) for r in range(world_size) for name in ("prediction-shards-written", "prediction-shards-merged"))


def test_sharded_merge_handles_any_assignment_of_samples_to_ranks(tmp_path):
    samples = _make_samples(11)
    _run_single(str(tmp_path / "single"), samples)
    # not strided, not sorted within a rank, uneven, with a multi-sample batch size
    indices_per_rank = [[9, 2, 10, 0, 5], [1, 8, 3], [7, 4, 6]]
    _run_ranks(str(tmp_path / "multi"), samples, indices_per_rank, batch_size=2)
    _assert_h5_identical(tmp_path / "single" / "predictions.h5", tmp_path / "multi" / "predictions.h5")


def test_sharded_merge_in_small_blocks_matches(tmp_path):
    samples = _make_samples(9)
    _run_single(str(tmp_path / "single"), samples)
    _run_ranks(str(tmp_path / "multi"), samples, [list(range(0, 9, 2)), list(range(1, 9, 2))], keep_shards=True)
    shard_paths = [_shard_path(str(tmp_path / "multi"), r) for r in range(2)]
    os.remove(tmp_path / "multi" / "predictions.h5")
    merge_prediction_shards(shard_paths, str(tmp_path / "multi" / "predictions.h5"), delete_shards=False, max_block_bytes=1)
    _assert_h5_identical(tmp_path / "single" / "predictions.h5", tmp_path / "multi" / "predictions.h5")


def test_keep_shards_leaves_shards(tmp_path):
    samples = _make_samples(4)
    _run_ranks(str(tmp_path), samples, [[0, 2], [1, 3]], keep_shards=True)
    assert all(os.path.exists(_shard_path(str(tmp_path), r)) for r in range(2))
    assert (tmp_path / "predictions.h5").exists()


def test_rank_without_batches_is_fine_and_clears_its_stale_shard(tmp_path):
    samples = _make_samples(1)
    stale = _shard_path(str(tmp_path / "multi"), 1)
    os.makedirs(os.path.dirname(stale))
    with h5py.File(stale, "w") as f:  # a leftover from an earlier run; would corrupt the merge if used
        f.create_dataset("indices", data=np.array([0]))
    _run_single(str(tmp_path / "single"), samples)
    _run_ranks(str(tmp_path / "multi"), samples, [[0], []])
    _assert_h5_identical(tmp_path / "single" / "predictions.h5", tmp_path / "multi" / "predictions.h5")


def test_merge_refuses_missing_or_duplicated_samples(tmp_path):
    samples = _make_samples(6)
    # a rank that died: samples 1, 3, 5 never written
    with pytest.raises(ValueError, match="missing indices"):
        _run_ranks(str(tmp_path / "missing"), samples, [[0, 2, 4], []])
    assert (tmp_path / "missing" / "_shards").exists(), "shards must be kept for inspection after a failed merge"
    assert not (tmp_path / "missing" / "predictions.h5").exists()
    assert not (tmp_path / "missing" / "predictions.h5.merging").exists()
    # the same sample on two ranks
    with pytest.raises(ValueError, match="duplicated indices"):
        _run_ranks(str(tmp_path / "dup"), samples, [[0, 1, 2], [2, 3, 4, 5]])
    assert not (tmp_path / "dup" / "predictions.h5").exists()


def test_failed_merge_still_reaches_every_barrier(tmp_path):
    samples = _make_samples(4)
    barriers = []
    pl_module = _pl_module_mock()
    writers = [HDF5PredictionWriter(output_dir=str(tmp_path)) for _ in range(2)]
    trains = [_train_mock(r, 2, barriers) for r in range(2)]
    _write_rank(writers[0], trains[0], pl_module, samples, [0, 2])  # rank 1 "died" before writing anything
    writers[1].on_predict_end(trains[1], pl_module)
    with pytest.raises(ValueError):
        writers[0].on_predict_end(trains[0], pl_module)
    assert (0, "prediction-shards-merged") in barriers, "rank 0 must not skip the barrier the other ranks are waiting on"


def test_single_rank_writes_no_shards(tmp_path):
    _run_single(str(tmp_path), _make_samples(3))
    assert (tmp_path / "predictions.h5").exists()
    assert not (tmp_path / "_shards").exists()


# ---------------------------------------------------------------------------------------------------------------
# Per-key dataset options (large optional outputs such as attributions): dtype, compression, per-sample chunks
# ---------------------------------------------------------------------------------------------------------------

ATTRIBUTION_OPTIONS = {"attribution_": {"dtype": np.float16, "compression": "lzf", "per_sample_chunks": True, "attrs": {"attribution_method": "IG"}}}


def _make_samples_with_attributions(n_samples, seed=0):
    samples = _make_samples(n_samples, seed)
    rng = np.random.default_rng(seed + 1)
    attribution = rng.standard_normal((n_samples, 1, 3, 3, 40)).astype(np.float32) * (rng.random((n_samples, 1, 3, 3, 40)) < 0.1)  # sparse, like CpG-only attributions
    samples["attribution_conditioning_state_ATAC-seq"] = torch.tensor(attribution)
    return samples


def _write_rank_with_attributions(writer, train, pl_module, samples, indices):
    for batch_number, i in enumerate(indices):
        prediction = {
            "predictions": samples["predictions"][[i]],
            "supp_rep": samples["supp_rep"][[i]],
            "attribution_conditioning_state_ATAC-seq": samples["attribution_conditioning_state_ATAC-seq"][[i]],
            "specifier": [samples["specifier"][i]],
        }
        writer.write_on_batch_end(train, pl_module, prediction, [i], {"target": samples["target"][[i]]}, batch_number, 0)


def test_dataset_options_layout_single_rank(tmp_path):
    samples = _make_samples_with_attributions(5)
    writer = HDF5PredictionWriter(output_dir=str(tmp_path), dataset_options=ATTRIBUTION_OPTIONS)
    train, pl_module = _train_mock(0, 1, []), _pl_module_mock()
    _write_rank_with_attributions(writer, train, pl_module, samples, range(5))
    writer.on_predict_end(train, pl_module)
    with h5py.File(tmp_path / "predictions.h5", "r") as f:
        attribution = f["attribution_conditioning_state_ATAC-seq"]
        assert attribution.dtype == np.float16 and attribution.compression == "lzf" and attribution.chunks == (1, 1, 3, 3, 40)
        assert attribution.shape == (5, 1, 3, 3, 40) and attribution.maxshape == (None, 1, 3, 3, 40)
        assert dict(attribution.attrs) == {"attribution_method": "IG"} and dict(f["predictions"].attrs) == {}
        np.testing.assert_array_equal(attribution[:], samples["attribution_conditioning_state_ATAC-seq"].numpy().astype(np.float16))
        # keys outside the options keep the default layout
        for key in ("predictions", "supp_rep", "tracks"):
            assert f[key].dtype == np.float32 and f[key].compression is None


@pytest.mark.parametrize("indices_per_rank", [[[0, 2, 4], [1, 3]], [[4, 0], [2], [3, 1]]])
def test_dataset_options_survive_the_shard_merge(tmp_path, indices_per_rank):
    samples = _make_samples_with_attributions(5)
    # single-rank reference
    writer = HDF5PredictionWriter(output_dir=str(tmp_path / "single"), dataset_options=ATTRIBUTION_OPTIONS)
    train, pl_module = _train_mock(0, 1, []), _pl_module_mock()
    _write_rank_with_attributions(writer, train, pl_module, samples, range(5))
    writer.on_predict_end(train, pl_module)
    # the same samples through ranks and the merge
    world_size, barriers = len(indices_per_rank), []
    writers = [HDF5PredictionWriter(output_dir=str(tmp_path / "multi"), dataset_options=ATTRIBUTION_OPTIONS) for _ in range(world_size)]
    trains = [_train_mock(r, world_size, barriers) for r in range(world_size)]
    for r in range(world_size):
        _write_rank_with_attributions(writers[r], trains[r], pl_module, samples, indices_per_rank[r])
    for r in reversed(range(world_size)):
        writers[r].on_predict_end(trains[r], pl_module)
    _assert_h5_identical(tmp_path / "single" / "predictions.h5", tmp_path / "multi" / "predictions.h5")
    with h5py.File(tmp_path / "multi" / "predictions.h5", "r") as f:
        attribution = f["attribution_conditioning_state_ATAC-seq"]
        assert attribution.dtype == np.float16 and attribution.compression == "lzf" and attribution.chunks == (1, 1, 3, 3, 40)
