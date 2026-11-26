import h5py
from pathlib import Path
import numpy as np
import gin
import pandas as pd
from tqdm.auto import tqdm
import warnings
import os
from abc import ABC, abstractmethod
import glob
from contextlib import ExitStack

import torch
from lightning.pytorch.callbacks import BasePredictionWriter

@gin.register
@gin.configurable
class DatasetWriter:
    """
    Write a dataset wherein each sample is only for one cell type and its associated tasks
    """
    def __init__(
        self,
        seq_length: int,
        cpg_input: bool,
        track_length: int,
        num_tracks: int,
        output_path: str | Path,
        mask: bool = True,
        io_mappings_list: list=[],
        append=False,
    ):
        """
        Args:
            seq_length: the length of the nucleotide sequence
            cpg_input: True if you are providing methylation tracks to write into the dataset
            track_length: the number of predicton track bins
            num_tracks: the number of different prediction tasks
            output_path: the place to which the dataset will be written, including filename
            mask: True if some tasks are masked out for some samples
            io_mappings_list: the task identification for each output task - what cell type, etc
        """
        warnings.warn("DatasetWriter is deprecated; please use MultiMethylWriter instead for new datasets.")

        # The length of the input sequence
        self.seq_length = seq_length
        # True if we are going to provide CpG methylation in the input encoding
        self.cpg_input = cpg_input
        # The length of the label tracks
        self.track_length = track_length
        # The number of label tracks
        self.num_tracks = num_tracks
        # The path for the output hdf5 file
        if Path(output_path).suffix in ['.h5','.hdf5']:
            self.output_path = Path(output_path)
        else:
            raise ValueError(f'{Path(output_path)} is not an .h5 or .hdf5 path')
        # True means we are using a mask for the loss function
        self.mask = mask
        self.io_mappings_list = io_mappings_list
        self.append = append
        
        self.initialize_h5()
    def initialize_h5(self):
        if not self.append:
            with h5py.File(self.output_path,'w') as f:
                if 'specifier' in f:
                    del f['specifier']
                f.create_dataset(
                    'specifier',
                    (0,),
                    maxshape=(None,),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    compression='lzf',
                    chunks=(1,),
                )
                if 'sequence' in f:
                    del f['sequence']
                f.create_dataset(
                    'sequence',
                    (0,7,self.seq_length),
                    maxshape=(None,7,self.seq_length),
                    dtype=np.float16,
                    compression='lzf',
                    chunks=(1,7,self.seq_length),
                )
                if 'tracks' in f:
                    del f['tracks']
                f.create_dataset(
                    'tracks',
                    (0,self.num_tracks,self.track_length),
                    maxshape=(None,self.num_tracks,self.track_length),
                    dtype='float',
                    compression='lzf',
                    chunks=(1,self.num_tracks,self.track_length),
                )
                if self.mask:
                    if 'mask' in f:
                        del f['mask']
                    f.create_dataset(
                        'mask',
                        (0,self.num_tracks,self.track_length),
                        maxshape=(None,self.num_tracks,self.track_length),
                        dtype='bool',
                        compression='lzf',
                        chunks=(1,self.num_tracks,self.track_length),
                    )
                # Log the gin config string and io mappings as attributes in the HDF5 file
                gin_config_str = gin.operative_config_str()
                f.attrs['gin_config'] = gin_config_str
                f.attrs['io_mappings'] = pd.DataFrame(self.io_mappings_list).to_csv(sep='\t', index=False)
                
    def __len__(self):
        with h5py.File(self.output_path, 'r') as f:
            return f['sequence'].shape[0]
    
    def write_chunk(
        self,
        indices_list,
        sample_specifier_list,
        onehot_seq_list,
        labels_list=None,
        mask_list=None,
    ):
        if labels_list is not None and len(onehot_seq_list)!=len(labels_list):
            raise ValueError(f'Cannot write chunk, unbalanced lengths:{len(onehot_seq_list)} sequences and {len(labels_list)} labels.')
        if len(onehot_seq_list[0])!=self.seq_length:
            raise ValueError(f'Cannot write chunk, seq length is {len(onehot_seq_list[0])} and should be {self.seq_length}.')
        if labels_list is not None and labels_list[0].shape[0]!=self.track_length:
            raise ValueError(f'Cannot write chunk, track length is {labels_list[0].shape[0]} and should be {self.track_length}.')

        if self.mask:
            if mask_list is None:
                raise ValueError("Datasetwriter initialized with 'mask=True', must provide a mask_list when writing chunk. Got 'None'")
            if mask_list[0].shape[0]!=self.track_length:
                raise ValueError(f'Cannot write chunk, mask length is {mask_list[0].shape[0]} and should be {self.track_length}.')
                
            
        with h5py.File(self.output_path, 'a') as f:
            specifier_dataset = f['specifier']
            seq_dataset = f['sequence']
            track_dataset = f['tracks']
            if self.mask:
                mask_dataset = f['mask']

            current_specifier_size = specifier_dataset.shape[0]
            current_seq_size = seq_dataset.shape[0]
            current_track_size = track_dataset.shape[0]
            if self.mask:
                current_mask_size = mask_dataset.shape[0]
            else:
                current_mask_size = 0

            samples_per_region = int(len(onehot_seq_list)/len(indices_list))
            start_index = np.min(np.array(indices_list))*samples_per_region
            end_index = (np.max(np.array(indices_list)) + 1)*samples_per_region

            if current_specifier_size==current_seq_size and current_seq_size==current_track_size and (not self.mask or current_mask_size==current_track_size):  
                if current_specifier_size<end_index:
                    specifier_dataset.resize(end_index, axis=0)
                    seq_dataset.resize(end_index, axis=0)
                    track_dataset.resize(end_index, axis=0) 
                    if self.mask:
                        mask_dataset.resize(end_index, axis=0)
            else:
                raise ValueError(f"Dataset sizes in {self.output_path} do not match: region={current_regions_size},sequence={current_seq_size},tracks={current_track_size}")

            try:
                specifier_dataset[start_index:end_index] = sample_specifier_list
                seq_dataset[start_index:end_index, :, :] = [np.transpose(onehot_seq,(1,0)) for onehot_seq in onehot_seq_list]
                if labels_list is None:
                    track_dataset[start_index:end_index, :, :] = np.nan
                else:
                    track_dataset[start_index:end_index, :, :] = [np.transpose(label,(1,0)) for label in labels_list]
                if self.mask:
                    mask_dataset[start_index:end_index, :, :] = [np.transpose(mask,(1,0)) for mask in mask_list]
            except IndexError as e:
                raise IndexError(f"Indexing error with indices_list: {indices_list}. Ensure all indices are within bounds.") from e
            except ValueError as e:
                raise ValueError(f"Value assignment error: check dimensions of assigned data. {e}") from e

@gin.register
@gin.configurable
class MultiMethylWriter:
    """
    Writes a dataset containing sequence and methylation information for all cell types/states in a single sample,
    with support for multiple variants per sample (e.g., different haplotypes, epigenetic edits, or environmental contexts).
    """
    def __init__(
        self,
        seq_length: int,
        track_length: int,
        num_tracks: int,
        output_path: str | Path,
        num_variants: int = 1,
        mask: bool = True,
        io_mappings_list: list=[],
        append=False,
    ):
        """
        Args:
            seq_length: the length of the nucleotide sequence
            track_length: the number of predicton track bins
            num_tracks: the number of different prediction tasks
            output_path: the place to which the dataset will be written, including filename
            num_variants: the number of variants per sample (e.g., haplotypes, epigenetic edits)
            mask: True if some tasks are masked out for some samples
            io_mappings_list: the task identification for each output task - what cell type, etc. This will be used to determine dataset shapes.
                The 'channel' and 'cell_type' (conditioning state index) entries determine the dataset shapes; other entries,
                including the human-readable 'state_name', are saved as-is in the file's io_mappings attribute.
        """
        # The length of the input sequence
        self.seq_length = seq_length
        # The length of the label tracks
        self.track_length = track_length

        self.num_tracks = num_tracks
        if io_mappings_list:
            if self.num_tracks != max([io_mapping["channel"] for io_mapping in io_mappings_list]) + 1:
                raise ValueError(f"num_tracks unexpected value: calculated {max([io_mapping['channel'] for io_mapping in io_mappings_list]) + 1} from io_mappings_list but {self.num_tracks} was provided instead.")
            self.num_states = max([io_mapping["cell_type"] for io_mapping in io_mappings_list]) + 1
        else:
            warnings.warn("io_mappings_list is empty; setting num_states to 1 by default.")
            self.num_states = 1
        
        
        self.num_variants = num_variants
        
        # The path for the output hdf5 file
        if Path(output_path).suffix in ['.h5','.hdf5']:
            self.output_path = Path(output_path)
        else:
            raise ValueError(f'{Path(output_path)} is not an .h5 or .hdf5 path')
            
        # True means we are using a mask for the loss function
        self.mask = mask
        self.io_mappings_list = io_mappings_list

        self.append = append
        
        self.initialize_h5()
        
    def initialize_h5(self):
        if not self.append:
            with h5py.File(self.output_path,'w') as f:
                if 'specifier' in f:
                    del f['specifier']
                f.create_dataset(
                    'specifier',
                    (0,),
                    maxshape=(None,),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    compression='lzf',
                    chunks=(1,),
                )
                if 'sequence' in f:
                    del f['sequence']
                f.create_dataset(
                    'sequence',
                    (0,self.num_variants,4,self.seq_length),
                    maxshape=(None,self.num_variants,4,self.seq_length),
                    dtype=np.float16,
                    compression='lzf',
                    chunks=(1,self.num_variants,4,self.seq_length),
                )
                if 'methylation' in f:
                    del f['methylation']
                f.create_dataset(
                    'methylation',
                    (0,self.num_variants,self.num_states,3,self.seq_length),
                    maxshape=(None,self.num_variants,self.num_states,3,self.seq_length),
                    dtype=np.float16,
                    compression='lzf',
                    chunks=(1,self.num_variants,self.num_states,3,self.seq_length),
                )
                if 'tracks' in f:
                    del f['tracks']
                f.create_dataset(
                    'tracks',
                    (0,self.num_variants,self.num_tracks,self.track_length),
                    maxshape=(None,self.num_variants,self.num_tracks,self.track_length),
                    dtype='float',
                    compression='lzf',
                    chunks=(1,self.num_variants,self.num_tracks,self.track_length),
                )
                if self.mask:
                    if 'mask' in f:
                        del f['mask']
                    f.create_dataset(
                        'mask',
                        (0,self.num_variants,self.num_tracks,self.track_length),
                        maxshape=(None,self.num_variants,self.num_tracks,self.track_length),
                        dtype='bool',
                        compression='lzf',
                        chunks=(1,self.num_variants,self.num_tracks,self.track_length),
                    )
                # Log the gin config string and io mappings as attributes in the HDF5 file
                gin_config_str = gin.operative_config_str()
                f.attrs['gin_config'] = gin_config_str
                f.attrs['io_mappings'] = pd.DataFrame(self.io_mappings_list).to_csv(sep='\t', index=False)

    def __len__(self):
        with h5py.File(self.output_path, 'r') as f:
            return f['sequence'].shape[0]
    
    def write_chunk(
        self,
        indices_list,
        sample_specifier_list,
        onehot_seq_list,
        methylation_info_list=None,
        labels_list=None,
        mask_list=None,
    ):
        """
        Write a chunk of data to the HDF5 file.
        
        Args:
            indices_list: List of sample indices to write
            sample_specifier_list: List of sample identifiers
            onehot_seq_list: List of sequences, each with shape (num_variants, seq_length, 4) 
                            OR (seq_length, 4) if num_variants=1 (will auto-expand)
            methylation_info_list: List of methylation data, each with shape (num_variants, seq_length, 3*num_states) or (num_variants, seq_length, num_states, 3)
                                  OR (seq_length, 3*num_states or (seq_length, num_states, 3) if num_variants=1 (will auto-expand)
            labels_list: List of labels, each with shape (num_variants, track_length, num_tracks)
                        OR (track_length, num_tracks) if num_variants=1 (will auto-expand)
            mask_list: List of masks, each with shape (num_variants, track_length, num_tracks)
                      OR (track_length, num_tracks) if num_variants=1 (will auto-expand)
        """
        if labels_list is not None and len(onehot_seq_list)!=len(labels_list):
            raise ValueError(f'Cannot write chunk, unbalanced lengths:{len(onehot_seq_list)} sequences and {len(labels_list)} labels.')
        # Auto-expand dimensions if num_variants=1 and input lacks variants dimension
        if self.num_variants == 1:
            # Check if sequences need expansion (shape is (seq_length, 4) instead of (1, seq_length, 4))
            if len(onehot_seq_list[0].shape) == 2:
                onehot_seq_list = [seq[np.newaxis, :, :] for seq in onehot_seq_list]
            
            # Check if methylation needs expansion
            if methylation_info_list is not None and len(methylation_info_list[0].shape) == 2:
                methylation_info_list = [methyl[np.newaxis, :, :] for methyl in methylation_info_list]
            
            # Check if labels need expansion
            if labels_list is not None and len(labels_list[0].shape) == 2:
                labels_list = [label[np.newaxis, :, :] for label in labels_list]
            
            # Check if masks need expansion
            if mask_list is not None and len(mask_list[0].shape) == 2:
                mask_list = [mask[np.newaxis, :, :] for mask in mask_list]

        # Auto-reshape methylation from old to new format if needed
        if methylation_info_list is not None:
            reshaped_methyl = []
            for methyl in methylation_info_list:
                # Check if it's the old flattened format: (..., seq_length, 3*num_states)
                if methyl.shape[-1] == 3 * self.num_states and len(methyl.shape) == 3:
                    # Reshape from (num_variants, seq_length, 3*num_states) 
                    # to (num_variants, seq_length, num_states, 3)
                    reshaped = methyl.reshape(methyl.shape[0], methyl.shape[1], self.num_states, 3)
                    reshaped_methyl.append(reshaped)
                elif methyl.shape[-1] == 3 and methyl.shape[-2] == self.num_states:
                    # Already in new format: (num_variants, seq_length, num_states, 3)
                    reshaped_methyl.append(methyl)
                else:
                    raise ValueError(f"Unexpected methylation shape: {methyl.shape}. Expected either "
                                f"(num_variants, seq_length, {3*self.num_states}) or "
                                f"(num_variants, seq_length, {self.num_states}, 3)")
            methylation_info_list = reshaped_methyl
        
        # Check shapes - now expecting (num_variants, seq_length, 4) for sequences
        if len(onehot_seq_list[0].shape) != 3:
            raise ValueError(f'Expected onehot_seq to have 3 dimensions (num_variants, seq_length, 4), got shape {onehot_seq_list[0].shape}')
        if onehot_seq_list[0].shape[0] != self.num_variants:
            raise ValueError(f'Cannot write chunk, first dimension should be {self.num_variants} variants, got {onehot_seq_list[0].shape[0]}.')
        if onehot_seq_list[0].shape[1] != self.seq_length:
            raise ValueError(f'Cannot write chunk, seq length is {onehot_seq_list[0].shape[1]} and should be {self.seq_length}.')
        
        if labels_list is not None:
            if labels_list[0].shape[0] != self.num_variants:
                raise ValueError(f'Cannot write chunk, labels first dimension should be {self.num_variants} variants, got {labels_list[0].shape[0]}.')
            if labels_list[0].shape[1] != self.track_length:
                raise ValueError(f'Cannot write chunk, track length is {labels_list[0].shape[1]} and should be {self.track_length}.')

        if self.mask:
            if mask_list is None:
                raise ValueError("Datasetwriter initialized with 'mask=True', must provide a mask_list when writing chunk. Got 'None'")
            if mask_list[0].shape[0] != self.num_variants:
                raise ValueError(f'Cannot write chunk, mask first dimension should be {self.num_variants} variants, got {mask_list[0].shape[0]}.')
            if mask_list[0].shape[1] != self.track_length:
                raise ValueError(f'Cannot write chunk, mask length is {mask_list[0].shape[1]} and should be {self.track_length}.')
                
            
        with h5py.File(self.output_path, 'a') as f:
            specifier_dataset = f['specifier']
            seq_dataset = f['sequence']
            methyl_dataset = f['methylation']
            track_dataset = f['tracks']
            if self.mask:
                mask_dataset = f['mask']

            current_specifier_size = specifier_dataset.shape[0]
            current_seq_size = seq_dataset.shape[0]
            current_methyl_size = methyl_dataset.shape[0]
            current_track_size = track_dataset.shape[0]
            if self.mask:
                current_mask_size = mask_dataset.shape[0]
            else:
                current_mask_size = 0

            start_index = np.min(np.array(indices_list))
            end_index = np.max(np.array(indices_list)) + 1

            if (
                current_specifier_size==current_seq_size 
                and current_seq_size==current_track_size 
                and current_track_size==current_methyl_size
                and (not self.mask or current_mask_size==current_track_size)):  
                if current_specifier_size<end_index:
                    specifier_dataset.resize(end_index, axis=0)
                    seq_dataset.resize(end_index, axis=0)
                    methyl_dataset.resize(end_index, axis=0)
                    track_dataset.resize(end_index, axis=0) 
                    if self.mask:
                        mask_dataset.resize(end_index, axis=0)
            else:
                raise ValueError(f"Dataset sizes in {self.output_path} do not match: region={current_regions_size},sequence={current_seq_size},tracks={current_track_size}")

            try:
                specifier_dataset[start_index:end_index] = sample_specifier_list
                seq_dataset[start_index:end_index, :, :, :] = [np.transpose(onehot_seq,(0,2,1)) for onehot_seq in onehot_seq_list]
                if labels_list is None:
                    track_dataset[start_index:end_index, :, :, :] = np.nan
                else:
                    track_dataset[start_index:end_index, :, :, :] = [np.transpose(label,(0,2,1)) for label in labels_list]
                if methylation_info_list is None:
                    methyl_dataset[start_index:end_index, :, :, :, :] = 0
                else:
                    methyl_dataset[start_index:end_index, :, :, :, :] = [np.transpose(methyl,(0,2,3,1)) for methyl in methylation_info_list]
                if self.mask:
                    mask_dataset[start_index:end_index, :, :, :] = [np.transpose(mask,(0,2,1)) for mask in mask_list]
            except IndexError as e:
                raise IndexError(f"Indexing error with indices_list: {indices_list}. Ensure all indices are within bounds.") from e
            except ValueError as e:
                raise ValueError(f"Value assignment error: check dimensions of assigned data. {e}") from e

@gin.register
@gin.configurable
class SeqEmbeddingsWriter:
    """
    Writes a dataset containing pretrained model embeddings
    """
    def __init__(
        self, 
        embeddings_shape, 
        output_path,
        append = False,
    ):
        self.embeddings_shape = embeddings_shape
        if Path(output_path).suffix in ['.h5','.hdf5']:
            self.output_path = Path(output_path)
        else:
            raise ValueError(f'{Path(output_path)} is not an .h5 or .hdf5 path')  
        
        self.append = append
        
        self.initialize_h5()

    def initialize_h5(self):
        if not self.append:
            with h5py.File(self.output_path,'w') as f:
                if 'specifier' in f:
                    del f['specifier']
                f.create_dataset(
                    'specifier',
                    (0,),
                    maxshape=(None,),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    compression='lzf',
                    chunks=(1,),
                )
                if 'embeddings' in f:
                    del f['embeddings']
                f.create_dataset(
                    'embeddings',
                    (0,) + self.embeddings_shape,
                    maxshape=(None,) + self.embeddings_shape,
                    dtype='float',
                    compression='lzf',
                    chunks=(1,) + self.embeddings_shape,
                )  
                gin_config_str = gin.operative_config_str()
                f.attrs['gin_config'] = gin_config_str
                
    def __len__(self):
        with h5py.File(self.output_path, 'r') as f:
            return f['embeddings'].shape[0]
    
    def write_chunk(
        self,
        indices_list,
        sample_specifier_list,
        embeddings_list,
    ):
        if len(indices_list)!=len(embeddings_list):
            raise ValueError(f'Cannot write chunk, unbalanced lengths: {len(indices_list)} indices and {len(embeddings_list)} embeddings.')
        end_index = np.max(np.array(indices_list))+1
        with h5py.File(self.output_path, 'a') as f:
            specifier_dataset = f['specifier']
            embeddings_dataset = f['embeddings']
            current_specifier_size = specifier_dataset.shape[0]
            current_embeddings_size = embeddings_dataset.shape[0]
            if end_index>current_embeddings_size:
                specifier_dataset.resize(end_index, axis=0) 
                embeddings_dataset.resize(end_index, axis=0) 
            specifier_dataset[indices_list] = sample_specifier_list
            embeddings_dataset[indices_list] = embeddings_list
                
class BigWigWriter:
    def __init__(self, output_file, contigs):
        """
        Initializes the BigWigWriter.

        Args:
            output_file (str): Path to the output BigWig file.
            reference_genome (str): Path to the reference genome file (FASTA).
        """
        self.output_file = output_file
        self.contigs = contigs

    def write_genome(self,genome_data_dict,chunk_size=1000):
        """
        Writes data to the specified coordinate range for a given contig.

        Args:
            contig (str): The name of the contig.
            start (int): Start position (0-based, inclusive).
            end (int): End position (0-based, exclusive).
            data (np.ndarray): Numpy array of data values to write.
        """
        import pyBigWig

        # Open the BigWig file write data
        with pyBigWig.open(self.output_file, "w") as bw:
            bw.addHeader(self.contigs)
            for contig,contig_data in tqdm(genome_data_dict.items(),desc=f"writing contigs for {Path(self.output_file).name}",leave=False):
                entries = contig_data['entries']
                motifs = contig_data['motifs']
                start = contig_data['start']
                end = contig_data['end']

                for chunk_start in range(0,len(entries)-1,chunk_size):
                    chunk_end = min(len(entries),chunk_start+chunk_size)
                    motifs_chunk = motifs[chunk_start:chunk_end]
                    entries_chunk = entries[chunk_start:chunk_end]
                    if len(motifs)>0:
                        # Write only filtered positions to the BigWig file
                        bw.addEntries(
                            ([contig] * len(entries_chunk)),  # Contig names
                            motifs_chunk.tolist(),          # Start positions
                            ends=(motifs_chunk + 1).tolist(),  # End positions
                            values=entries_chunk.tolist()       # Corresponding values
                        )

SHARD_DIRNAME = "_shards"


def _shard_path(output_dir, rank):
    return os.path.join(output_dir, SHARD_DIRNAME, f"predictions.rank{rank:03d}.h5")


def _create_growing_dataset(f, key, per_row_shape, source_dtype, chunks=True, compression=None, compression_opts=None):
    """
    Create a dataset the way the prediction writer always has: zero rows, unlimited along axis 0, auto-chunked and
    uncompressed unless told otherwise. Shared between the writer and the shard merge so the merged file has the same
    layout as a directly written one.
    """
    source_dtype = None if source_dtype is None else np.dtype(source_dtype)
    string_info = h5py.check_string_dtype(source_dtype) if source_dtype is not None else None
    if string_info is not None:
        return f.create_dataset(key, shape=(0,), maxshape=(None,), dtype=h5py.string_dtype(encoding=string_info.encoding), chunks=chunks, compression=compression, compression_opts=compression_opts)
    dtype = np.dtype("f4") if source_dtype is None else source_dtype  # f4 is what h5py defaulted to before this was explicit
    return f.create_dataset(key, shape=(0, *per_row_shape), maxshape=(None, *per_row_shape), chunks=chunks, dtype=dtype, compression=compression, compression_opts=compression_opts)


def _can_copy_chunks(datasets):
    """
    Can rows be copied between these datasets as stored chunks, without decompressing them? That needs numeric data with exactly one chunk
    per row and the same filters everywhere (as the writer makes the large per-sample datasets, such as attributions).
    """
    first = datasets[0]
    if first.dtype.kind not in "fiub" or first.chunks != (1, *first.shape[1:]):
        return False
    return all(
        d.chunks == first.chunks and d.compression == first.compression and d.compression_opts == first.compression_opts
        and not d.shuffle and not d.fletcher32 and d.scaleoffset is None
        for d in datasets
    )


def merge_prediction_shards(shard_paths, output_path, delete_shards=True, max_block_bytes=1 << 30):
    """
    Merge per-rank prediction shards (as written by HDF5PredictionWriter under multi-rank prediction) into the single
    file a one-rank run writes: row i of every dataset is dataset sample i, and the datasets, dtypes, layout and attrs
    are the same.

    Each shard holds the rows one rank computed, appended in processing order, with an 'indices' dataset giving each
    row's index in the full dataset. The union of the shards' indices must be exactly 0..N-1; anything else (a rank
    that died, a duplicated sample) raises and leaves the shards in place.

    The merge is written to a temporary file and moved into place, so output_path is never left half-written.
    Datasets with one chunk per row are copied chunk by chunk as stored, without decompressing and recompressing them, which for large
    compressed datasets is many times faster; other datasets are copied in blocks of at most max_block_bytes. Either way memory stays bounded.
    """
    shard_paths = list(shard_paths)
    if len(shard_paths) == 0:
        raise ValueError("No prediction shards to merge.")
    tmp_path = str(output_path) + ".merging"
    with ExitStack() as stack:
        shards = [stack.enter_context(h5py.File(path, "r")) for path in shard_paths]
        keys = list(shards[0].keys())
        for path, shard in zip(shard_paths, shards):
            if set(shard.keys()) != set(keys):
                raise ValueError(f"Shard {path} has datasets {sorted(shard.keys())}, expected {sorted(keys)}.")
            for key in keys:
                if shard[key].shape[1:] != shards[0][key].shape[1:] or shard[key].dtype != shards[0][key].dtype:
                    raise ValueError(f"Shard {path} dataset '{key}' has shape/dtype {shard[key].shape}/{shard[key].dtype}, expected rows of {shards[0][key].shape[1:]}/{shards[0][key].dtype}.")
        indices_per_shard = [shard["indices"][:] for shard in shards]
        all_indices = np.concatenate(indices_per_shard)
        n_total = len(all_indices)
        sorted_indices = np.sort(all_indices)
        if not np.array_equal(sorted_indices, np.arange(n_total)):
            expected = np.arange(max(n_total, int(sorted_indices.max()) + 1 if n_total else 0))
            missing = np.setdiff1d(expected, sorted_indices)
            duplicated = np.unique(sorted_indices[:-1][sorted_indices[1:] == sorted_indices[:-1]]) if n_total > 1 else np.array([])
            raise ValueError(
                f"Prediction shards do not cover the dataset exactly once: {n_total} rows in total; "
                f"missing indices {missing[:10].tolist()}{'...' if len(missing) > 10 else ''}, "
                f"duplicated indices {duplicated[:10].tolist()}{'...' if len(duplicated) > 10 else ''}. "
                f"Shards left in place: {shard_paths}"
            )
        source_shard = np.empty(n_total, dtype=np.int64)
        source_row = np.empty(n_total, dtype=np.int64)
        for shard_number, shard_indices in enumerate(indices_per_shard):
            source_shard[shard_indices] = shard_number
            source_row[shard_indices] = np.arange(len(shard_indices))

        try:
            with h5py.File(tmp_path, "w") as out:
                for key in keys:
                    template = shards[0][key]
                    dataset = _create_growing_dataset(
                        out, key, template.shape[1:], template.dtype,
                        chunks=template.chunks, compression=template.compression, compression_opts=template.compression_opts,
                    )
                    for attr_name, attr_value in template.attrs.items():
                        dataset.attrs[attr_name] = attr_value
                    dataset.resize(n_total, axis=0)
                    sources = [shard[key] for shard in shards]
                    if _can_copy_chunks(sources):
                        rest = (0,) * (template.ndim - 1)
                        for row in range(n_total):
                            source = sources[source_shard[row]]
                            filter_mask, stored = source.id.read_direct_chunk((int(source_row[row]), *rest))
                            dataset.id.write_direct_chunk((row, *rest), stored, filter_mask)
                        continue
                    row_bytes = max(1, int(np.prod(template.shape[1:], dtype=np.int64)) * template.dtype.itemsize)
                    block_rows = max(1, max_block_bytes // row_bytes)
                    for start in range(0, n_total, block_rows):
                        stop = min(start + block_rows, n_total)
                        block = np.empty((stop - start, *template.shape[1:]), dtype=template.dtype)
                        for shard_number, shard in enumerate(shards):
                            positions = np.nonzero(source_shard[start:stop] == shard_number)[0]
                            if len(positions) == 0:
                                continue
                            rows = source_row[start:stop][positions]
                            order = np.argsort(rows)  # h5py needs increasing indices for fancy reads
                            block[positions[order]] = shard[key][rows[order]]
                        dataset[start:stop] = block
                for attr_name, attr_value in shards[0].attrs.items():
                    out.attrs[attr_name] = attr_value
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    os.replace(tmp_path, output_path)
    if delete_shards:
        for path in shard_paths:
            os.remove(path)
        shard_dir = os.path.dirname(shard_paths[0])
        try:
            os.rmdir(shard_dir)
        except OSError:
            pass  # not empty (e.g. stale shards of ranks beyond this run's world size); leave it


class BaseHDF5Writer(ABC):
    def __init__(
        self,
        output_dir=None,
        no_targets=False,
        dataset_options=None,
    ):
        """
        dataset_options: optional {key prefix: options} for datasets that need more than the default layout (float32,
            auto-chunked, uncompressed), such as large attribution tensors. A prediction key uses the options of the first
            prefix it starts with. Options: 'dtype' (stored dtype; values are cast on write), 'compression' (and optionally
            'compression_opts'), 'per_sample_chunks' (True: one chunk per sample, as in the preprocessed datasets), and 'attrs' (HDF5
            attributes to put on the dataset, e.g. how it was computed).
        """
        self.dataset_options = dict(dataset_options or {})
        self.file_handles = {}
        self.pred_counter = 0
        if output_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory()
            self.output_dir = self._temp_dir_obj.name
        else:
            self.output_dir = output_dir
            os.makedirs(output_dir, exist_ok=True)
        self.no_targets = no_targets
        self._wrote_any = False

    def append_batch_to_h5(self, train, pl_module, prediction_dict, batch_indices, batch):
        """
        Single rank: write into predictions.h5, each row at its dataset index.
        Multiple ranks: this rank appends to its own shard (rows in processing order, true dataset indices recorded in
        'indices'); no communication happens here, so ranks may have different numbers of batches. The shards are
        merged into predictions.h5 once prediction is over (see on_predict_end).
        """
        if "predictions" not in prediction_dict or "specifier" not in prediction_dict:
            raise ValueError("dictionary output from predict_step method must contain 'predictions' and 'specifier' keys.")
        targets = pl_module.targets_from_batch(batch)
        sharded = train.world_size > 1
        rank = train.global_rank
        if not sharded and rank != 0:
            raise ValueError(f"Unexpected rank {rank} with world size {train.world_size}.")
        if sharded:
            path = _shard_path(self.output_dir, rank)
            os.makedirs(os.path.dirname(path), exist_ok=True)
        else:
            path = os.path.join(self.output_dir, f"predictions.h5")

        if not self.no_targets:
            targets_shape = targets.shape[1:]
            pred_shape = prediction_dict["predictions"].shape[1:]
            assert pred_shape == targets_shape, f"Predictions shape {pred_shape} does not match targets shape {targets_shape}"
        
        if path not in self.file_handles:
            self.file_handles[path] = h5py.File(path, "w")
            for key, value in prediction_dict.items():
                if key == "specifier":
                    _create_growing_dataset(self.file_handles[path], "specifier", (), h5py.string_dtype(encoding="utf-8"))
                else:
                    dataset = _create_growing_dataset(self.file_handles[path], key, value.shape[1:], **self._layout_for(key, value.shape[1:]))
                    for attr_name, attr_value in self._options_for(key).get("attrs", {}).items():
                        dataset.attrs[attr_name] = attr_value
            if not self.no_targets:
                _create_growing_dataset(self.file_handles[path], "tracks", targets_shape, None)
            _create_growing_dataset(self.file_handles[path], "indices", (), np.dtype("i8"))
            self.file_handles[path].attrs['io_mappings'] = getattr(pl_module, 'io_mappings_str', '')

        f = self.file_handles[path]
        batch_indices = np.array(batch_indices)
        targets_np = targets.detach().cpu().numpy()
        curr_size = f["predictions"].shape[0]

        if batch_indices is None:
            batch_indices = np.arange(self.pred_counter, self.pred_counter + predictions_np.shape[0])
            self.pred_counter += predictions_np.shape[0]

        if sharded:
            rows = np.arange(curr_size, curr_size + len(batch_indices))
        else:
            rows = batch_indices
        new_size = max(curr_size, max(rows) + 1)

        # Resize datasets
        for key, value in prediction_dict.items():
            f[key].resize(new_size, axis=0)
            f[key][rows] = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        
        if not self.no_targets:
            f["tracks"].resize(new_size, axis=0)
            f["tracks"][rows] = targets_np

        f["indices"].resize(new_size, axis=0)
        f["indices"][rows] = batch_indices
        self._wrote_any = True

    def _options_for(self, key):
        """The dataset_options of the first prefix this prediction key starts with, or {}."""
        return next((options for prefix, options in self.dataset_options.items() if key.startswith(prefix)), {})

    def _layout_for(self, key, per_row_shape):
        """Keyword arguments for _create_growing_dataset for this prediction key."""
        options = self._options_for(key)
        return dict(
            source_dtype=options.get("dtype"),
            chunks=(1, *per_row_shape) if options.get("per_sample_chunks") else True,
            compression=options.get("compression"),
            compression_opts=options.get("compression_opts"),
        )

    def __del__(self):
        self._close_all()
        if hasattr(self, '_temp_dir_obj') and self._temp_dir_obj:
            try:
                self._temp_dir_obj.cleanup()
            except Exception:
                pass

    def _close_all(self):
        for f in self.file_handles.values():
            try:
                f.close()
            except Exception:
                pass
        self.file_handles.clear()


class HDF5PredictionWriter(BasePredictionWriter, BaseHDF5Writer):
    def __init__(
        self, 
        output_dir, 
        write_interval="batch",
        no_targets=False,
        keep_shards=False,
        dataset_options=None,
    ):
        BasePredictionWriter.__init__(self,write_interval)
        BaseHDF5Writer.__init__(self,output_dir=output_dir,no_targets=no_targets,dataset_options=dataset_options)
        self.keep_shards = keep_shards

    def write_on_batch_end(self, train, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        self.append_batch_to_h5(train, pl_module, prediction, batch_indices, batch)

    def on_predict_end(self, train, pl_module):
        self._close_all()
        if train.world_size <= 1:
            return
        # Multiple ranks, each wrote a shard. Rank 0 merges them into predictions.h5 once every rank has finished
        # writing, and no rank returns before the merged file exists. The other ranks wait for the merge at a barrier,
        # so the process group's timeout must be longer than the merge (Predictor.predict_dataset sets a long one;
        # the default of 30 minutes would end a long merge). If a merge is cut short the shards are still there, and
        # merge_prediction_shards can be run on them afterwards.
        rank = train.global_rank
        if not self._wrote_any:
            # this rank had no batches, so make sure a shard left by an earlier run cannot be mistaken for its output
            stale = _shard_path(self.output_dir, rank)
            if os.path.exists(stale):
                os.remove(stale)
        train.strategy.barrier("prediction-shards-written")
        merge_error = None
        if train.is_global_zero:
            try:
                shard_paths = [
                    _shard_path(self.output_dir, r) for r in range(train.world_size)
                    if os.path.exists(_shard_path(self.output_dir, r))
                ]
                merge_prediction_shards(
                    shard_paths,
                    os.path.join(self.output_dir, "predictions.h5"),
                    delete_shards=not self.keep_shards,
                )
            except BaseException as e:  # still reach the barrier below, so other ranks do not wait on rank 0 forever
                merge_error = e
        train.strategy.barrier("prediction-shards-merged")
        if merge_error is not None:
            raise merge_error
