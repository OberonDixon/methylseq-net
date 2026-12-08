import gin, pyBigWig, pysam
from Bio import SeqIO
import os
import numpy as np
from methylseqnet.encoding import one_hot_encode_dna
from methylseqnet.readers import load_sequence, load_track, load_masked_track
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from collections import defaultdict
import warnings
import json
import hashlib

################################################################################################################
####                                         Abstract Base Classes                                          ####
################################################################################################################


class SampleGenerator:
    """
    A SampleGenerator class provides an interface to build a dict of lists of samples by data split (e.g.train).
    These samples must be possible to independently grab using a MultitaskIOHandler, i.e. the sample lists must 
    be possible to process in a fully parallelized fashion when building a dataset. 

    The format for a sample is {'source':str,'start':int,'end':int}, where source delineates where to grab
    information from (e.g. a contig in some reference genome or the path to a file from which every entry is
    to be loaded) and the start and end delineating subsequences to load from e.g. the reference contig. The format
    for the returned dict is {'train':[sample1,...,sampleN],...,'test':[sample1,...,sampleM]}.
    """
    def __init__(self, **kwargs):
        pass
    def create_samples(self):
        raise NotImplementedError("Subclass must implement this method.") 

class MultimethylMultitaskIOHandler:
    """
    A MultimethylMultitaskIOHandler class provides an interface to load data and build sequence, methyl, label,
    and mask tensors for a specified set of genomic region samples. MultimethylMultitaskIOHandler saves a single 
    sample per genomic region, with both many methyl tracks and many label tracks corresponding to the io_mappings_list. 
    The mask out most tasks for a given sample, but can do so if appropriate. The forward pass of the 
    methylseq model will run once for each methylation track, and the tasks will be concatenated into an output tensor.

    Subclasses populate io_mappings_list with one dict per label track (task), which is saved with the dataset.
    Keys common to the implementations:
        channel          index of the track in the label tensor
        cell_type        integer index of the conditioning state (cell type or cell line) the track is conditioned
                         on; it determines how the data is arranged and is used by the model. Despite the name it
                         is an index, not a description of the cells.
        state_name       human-readable name of the conditioning state, i.e. of the cells (or other biological
                         sample or condition) whose methylation the track is conditioned on, at the specificity
                         that the track's labels actually represent. A label only; not used by the model.
        data_type        e.g. 'ATAC-seq', 'CAGE-seq', 'Fiber-seq', 'RNA-seq'
        genome, methylation_files, label_files    source information, as file names without directories
    """
    def __init__(self, num_tracks=1, label_bin_size=128, **kwargs):
        self.num_tracks = num_tracks
        self.label_bin_size = label_bin_size
        self.io_mappings_list = []
    def process_batch(self,sample_list):
        raise NotImplementedError("Subclass must implement this method.")
    def seq_to_gc_content(
        self,
        sequence,
    ):
        """
        Returns an array of gc content fractions using the binning of the labels
        """
        sequence_array = np.array(list(sequence.lower()))
        gc_mask = (sequence_array == 'g') | (sequence_array == 'c')
        gc_counts = gc_mask.astype(int)
        num_bins = len(sequence) // self.label_bin_size
        trimmed_gc_counts = gc_counts[:num_bins * self.label_bin_size]
        gc_matrix = trimmed_gc_counts.reshape((num_bins, self.label_bin_size))
        gc_fractions = gc_matrix.sum(axis=1) / self.label_bin_size
        
        return gc_fractions     

class SequenceHandler:
    """
    A SequenceHandler class provides an interface to load string sequences for a genomic region, or
    a batch of them all at once for efficiency. A MultitaskIOHandler instance must reference one or more
    SequenceHandler instances to pull in sequences for the model input. The load_sequence and load_sequence_batch
    functions must be compatible with parallelization. load_sequence_batch is called from outside and uses
    load_sequence as a helper.
    """
    def __init__(self,**kwargs):
        raise NotImplementedError("Subclass must implement this method.")
    def load_sequence(self,source,start,end,**kwargs):
        raise NotImplementedError("Subclass must implement this method")
    def load_sequence_batch(self,sample_list,**kwargs):
        raise NotImplementedError("Subclass must implement this method")
    
class CpGHandler:
    """
    A CpGHandler class provides an interface to load CpG methylation fractions or binary maps for a genomic
    region, or a batch of them all at once for efficiency. A MultitaskIOHandler instance must reference one
    or more CpGHandler instances to pull in methylation for the model input. The load_cpg and load_cpg_batch functions
    must be compatible with parallelization. load_cpg_batch is called from outside and uses load_cpg as a helper.
    """
    def __init__(self,**kwargs):
        raise NotImplementedError("Subclass must implement this method.")
    def load_cpg(self,source,start,end,**kwargs):
        raise NotImplementedError("Subclass must implement this method")
    def load_cpg_batch(self,sample_list,**kwargs):
        raise NotImplementedError("Subclass must implement this method")
    # Handlers that need the DNA sequence of the regions (e.g. to complete the CpGs of per-strand bisulfite data) take
    # it as sequence (load_cpg) or sequence_list (load_cpg_batch); the others ignore it, so callers that have the
    # sequences can always pass them.
    
class LabelHandler:
    """
    A LabelHandler class provides an interface to load binned label data for a genomic region, or a batch of them
    all at once for efficiency. A MultitaskIOHandler instance must reference one or more LabelHandler classes,
    each of which will return a single vector of label data for each region, i.e. a single task. The load_labels and
    load_labels_batch functions must be compatible with parallelization. load_labels_batch is called from outside
    and uses load_labels as a helper.
    """
    def __init__(self,**kwargs):
        raise NotImplementedError("Subclass must implement this method.")
    def load_labels(self,source,start,end,**kwargs):
        raise NotImplementedError("Subclass must implement this method")
    def load_labels_batch(self,sample_list,**kwargs):
        raise NotImplementedError("Subclass must implement this method") 

################################################################################################################
####                                 SampleGenerator implementations                                        ####
################################################################################################################

@gin.register
@gin.configurable
class RegionBedParser(SampleGenerator):
    """
    This subclass handles creating the task dict from a bed file defining regions by split.
    """
    def __init__(
        self,
        regions_bed: str | Path,
        seq_length: str | None = None
    ):
        """
        if seq_length is not provided, the regions bed lengths are used unmodified. If provided, they are padded.
        """
        self.regions_bed = regions_bed
        self.seq_length = seq_length
    def create_samples(self):
        """
        This function exists to parse out the regions_bed file into lists for region
        batch creation.
        
        The region_list_by_split dict will contain a list of region_dict for each
        data split, e.g. test / train / validation, as each of these categories will ultimately be
        written to a separate dataset file.
        """
        region_list_by_split = defaultdict(list)
        with open(self.regions_bed) as f:
            for line in f:
                fields = line.split('\t')
                chrom = fields[0]
                start = int(fields[1])
                end = int(fields[2])
                # handle the case where the bed file isn't actually the entire sequence length we want
                if self.seq_length is not None and (end - start) < self.seq_length:
                    diff = self.seq_length - (end - start)
                    left_pad = diff // 2
                    right_pad = diff - left_pad
                    start -= left_pad
                    end += right_pad
                split = fields[3].strip()
                region_list_by_split[split].append({'source':chrom,'start':start,'end':end,}) 
        return region_list_by_split

@gin.register
@gin.configurable
class ChromosomeChunker(SampleGenerator):
    """
    This subclass handles creating the task dict from a dictionary of chromosome lists by split.
    """
    def __init__(
        self,
        chromosomes_dict: dict,
        fasta_file: str,
        seq_length: int,
        seq_overlap: int = 0
    ):
        """
        at least one chromosome in the chromosome dict, a valid fasta file with the chromosomes all in it, and a chunk 
        seq_length are required. seq_overlap is optional, and will overlap each chromosome subset by the specified number of bp.
        """
        if not isinstance(seq_length,int) or seq_length<1:
            raise ValueError(f"seq_length must be an integer >=1. seq_length={seq_length} is invalid.")
        if not isinstance(seq_overlap,int) or seq_overlap<0:
            raise ValueError(f"seq_overlap must be an integer and >=0. seq_overlap={seq_overlap} is invalid.")
        if seq_overlap > seq_length:
            raise ValueError(f"seq_overlap {seq_overlap} is greater than seq_length {seq_length}.")
        self.chromosomes_dict = chromosomes_dict
        self.fasta_file = fasta_file
        self.seq_length = seq_length
        self.seq_overlap = seq_overlap
    def create_samples(self):
        """
        This function exists to parse out the chromosomes_dict into lists for region
        batch creation.
        
        The region_list_by_split dict will contain a list of region_dict for each
        data split, i.e. the keys of the chromosomes_dict, as each of these categories will ultimately be
        written to a separate dataset file.
        """
        region_list_by_split = defaultdict(list)
        with pysam.FastaFile(self.fasta_file) as fasta:
            stride = self.seq_length - self.seq_overlap
            for split,chromosomes in self.chromosomes_dict.items():
                if isinstance(chromosomes,list):
                    for chromosome in chromosomes:
                        if chromosome not in fasta.references:
                            raise ValueError(f"Chromosome '{chromosome}' not found in FASTA file {self.fasta_file}.")
                        chrom_length = fasta.get_reference_length(chromosome)
                        for chunk_start in range(0,chrom_length - self.seq_length + 1, stride):
                            region_list_by_split[split].append({
                                'source':chromosome,
                                'start':chunk_start,
                                'end':chunk_start + self.seq_length,
                            })
                else:
                    raise ValueError(f"chromosomes_dict values must be of type list rather than {type(chromosomes)}")
        return region_list_by_split

@gin.register
@gin.configurable
class DirectoryIndexer(SampleGenerator):
    """
    This subclass handles creating the task dict for all files within a directory that match
    a given suffix. All will be put into the same split, which can be provided on initialization.

    The intended use case as of this writing is to list fasta files in a directory or a nested
    set of directories, so one can create a dataset that contains all the sequences therein, annotated
    with the paths to the files. If recursive=True, all folders within the directory will also
    be searched.
    """
    def __init__(
        self,
        directory,
        suffix='fasta',
        subsequence_start=None,
        subsequence_end=None,
        split='pred',
        recursive=False,
        pad_with_Ns=False,
        center_subsequence=False,
    ):
        self.directory=Path(directory)
        self.suffix=suffix
        self.pad_with_Ns = pad_with_Ns
        self.center_subsequence = center_subsequence
        self.start=subsequence_start
        self.end=subsequence_end
        self.split=split
        self.recursive=recursive
        if self.center_subsequence and self.start is not None and self.start!=0:
            warnings.warn(f"When center_subsequence=True, sequence length (subsequence_end - subsequence_start) is centered on each fasta entry. subsequence_end>0 therefore has no function: you set start={self.start} but instead every entry will simply be {self.end-self.start}bp centered on the fasta contig.")
    def create_samples(self):
        """
        This function will generate the samples dict, with all samples listed under the split key provided
        at initialization
        """
        samples_by_split = defaultdict(list)
        
        if self.recursive:
            files = list(self.directory.rglob(f'*.{self.suffix}'))
        else:
            files = list(self.directory.glob(f'*.{self.suffix}'))
        
        for file_path in tqdm(files,desc=f"Indexing *.{self.suffix} files in {self.directory}",leave=False):
            if self.suffix in ["fasta","fa"]:
                if ">" in str(file_path):
                    raise ValueError(f"Disallowed character `:` in file path {file_path}")
                index_path = file_path.with_suffix(".fasta.fai") if file_path.suffix == ".fasta" else file_path.with_suffix(".fa.fai")
                needs_reindex = not index_path.exists() or file_path.stat().st_mtime > index_path.stat().st_mtime
                if needs_reindex:
                    pysam.faidx(str(file_path))
                fasta = pysam.FastaFile(str(file_path))
                for record, length in tqdm(zip(fasta.references,fasta.lengths),"Indexing records in {file_path.name}",leave=False,total=len(fasta.references)):
                    if self.end is not None and self.end > length and not self.pad_with_Ns:
                        warnings.warn(f"Specified end {self.end} is greater than length {length} of record {record} in file {file_path}. Omitting. Set pad_with_Ns to True to include with N padding.")
                    else:
                        if self.center_subsequence and self.start is not None and self.end is not None:
                            seq_length = self.end - self.start
                            center = length // 2
                            half_length = seq_length // 2
                            start_for_contig = center - half_length
                            end_for_contig = center + half_length + (seq_length % 2)
                        else:
                            start_for_contig = self.start
                            end_for_contig = self.end
                        if (
                            (start_for_contig is not None and end_for_contig is not None)
                            and (start_for_contig < 0 or end_for_contig > length)
                            and not self.pad_with_Ns
                            ):
                            warnings.warn(f"Centered subsequence {start_for_contig}-{end_for_contig} goes out of bounds for record {record} in file {file_path}. Omitting. Set pad_with_Ns to True to include with N padding.")
                        else:
                            file_dict = {
                                'source': f"{str(file_path)}>{record}",
                                'start': start_for_contig,
                                'end': end_for_contig,
                            }
                            samples_by_split[self.split].append(file_dict)
        
        return samples_by_split

################################################################################################################
####                                 SequenceHandler implementations                                        ####
################################################################################################################

@gin.register
@gin.configurable
class SingleFastaHandler(SequenceHandler):
    """
    This subclass handles simple fasta sequence loading from a single fasta file where the samples
    are loaded from specified, named sequences, e.g. chromosomes or named entries where the name has meaning.
    """
    def __init__(self,ref_genome: str | dict):
        """
        ref_genome is either a path to an indexed fasta, or a dict {"fasta": path, "vcf": path, "haplotype": 1 or 2}
        (optionally "sample" and "pass_only", see readers._load_vcf_fasta_sequence) to apply that haplotype's SNVs
        to the reference on load, with no per-haplotype fasta on disk.
        """
        self.variant_spec = None
        if isinstance(ref_genome, dict):
            self.variant_spec = dict(ref_genome)
            if "fasta" not in self.variant_spec or "vcf" not in self.variant_spec or "haplotype" not in self.variant_spec:
                raise ValueError(f"ref_genome dict needs 'fasta', 'vcf' and 'haplotype' keys, got {sorted(self.variant_spec)}.")
            for key in ("fasta","vcf"):
                if not os.path.isfile(self.variant_spec[key]):
                    raise OSError(f"{self.variant_spec[key]} does not exist.")
            # check that the variant loading works, including the VCF index, before any sample is requested
            pysam.VariantFile(str(self.variant_spec["vcf"])).close()
            fasta_path = self.variant_spec["fasta"]
        else:
            fasta_path = ref_genome
        if os.path.isfile(fasta_path):
            # check that pysam can open the fasta file
            _ = pysam.FastaFile(fasta_path)
            self.ref_genome = ref_genome
            fastafile = pysam.FastaFile(fasta_path)
            self.chrom_lengths_dict = {ref: fastafile.lengths[i] for i, ref in enumerate(fastafile.references)}
        else:
            raise OSError(f"{fasta_path} does not exist.")
    def load_sequences(self,source,start,end):
        if self.variant_spec is not None:
            return load_sequence(self.variant_spec,source,start,end)
        fastafile = pysam.FastaFile(self.ref_genome)
        start_pad = 0 - min(start,0)
        chrom_length = self.chrom_lengths_dict[source]
        end_pad = max(end,chrom_length) - chrom_length
        return start_pad*"N" + fastafile.fetch(source,max(start,0),min(end,chrom_length)) + end_pad*"N"
    def load_sequence_batch(self,sample_list):
        return [self.load_sequences(**sample) for sample in sample_list]

@gin.register
@gin.configurable
class MultiFastaHandler(SequenceHandler):
    """
    This subclass handles loading sequences from a set of fasta files where the samples specifier
    tell which file to load from and all sequences are loaded up as part of the one entry, with
    no unique identifiers passed back. This makes sense if e.g. each fasta file refers to a specific
    motif insertion or other type of perturbation, and the sequences within are different versions of
    the same thing, randomly generated or otherwise not delineated from one another.
    """
    def __init__(self):
        pass
    
    def load_sequences(self,source,start,end):
        """
        Load specified record from FASTA. 
        This method only supports indexed FASTA files.

        TODO: Implement checks for start and end against contig extent
        """
        file_path = source.split(">")[0]
        contig = source.split(">")[1]
        sequence = load_sequence(file_path,contig,start,end)
        return sequence
        
    
    def load_sequence_batch(self, sample_list):
        """
        Load a batch of samples, where each sample refers to a record in a FASTA file.
        """
        return [self.load_sequences(**sample) for sample in sample_list]

################################################################################################################
####                                    CpGHandler implementations                                          ####
################################################################################################################

@gin.register
@gin.configurable
class MultiBigWigCpGHandler(CpGHandler):
    """
    This subclass handles CpG methylation data from one or more bigwig files, combining the files by the 
    specified operation and binarizing by a threshold if binarize=True
    """
    def __init__(
            self,
            bigwig_files: list,
            combine_operation='mean',
            binarize=False,
            threshold=0.5):
        if not isinstance(bigwig_files,list):
            raise ValueError("bigwig_files input is not a list.")
        for bigwig_file in bigwig_files:   
            if os.path.isfile(bigwig_file):
                try:
                    bw = pyBigWig.open(str(bigwig_file))
                    self.chroms = bw.chroms()
                    bw.close()
                except:
                    raise ValueError(f"{bigwig_file} cannot be opened by pyBigWig.")
            else:
                raise OSError(f"{bigwig_file} does not exist.")
        self.bigwig_files = bigwig_files
        self.combine_operation = combine_operation
        self.binarize = binarize
        self.threshold = threshold
    def load_cpg(self,source,start,end,bws):
        cpg_fractions_list = []
        num_bws = len(bws)
        aggregated_valid_cpgs = np.zeros(end - start)
        for bw in bws:
            start_pad = max(-start,0)
            end_pad = max(end,self.chroms[source]) - self.chroms[source]
            try:
                raw_values = np.array(start_pad*[0] + bw.values(
                    source,
                    max(start,0),
                    min(end,self.chroms[source])
                    ) + end_pad*[0])
            except Exception as e:
                raise RuntimeError(f"Error in bigwig loading for {source}:{start}-{end}. contig length {self.chroms[source]}") from e
            # interpolate -1 values
            raw_values[raw_values < 0] = 1
            valid_mask = ~np.isnan(raw_values)
            normalized_mask = valid_mask.astype(int) / num_bws       
            # Add the normalized mask to the aggregated_valid_cpgs
            aggregated_valid_cpgs += normalized_mask
            # set nan (not a CpG) to zero
            cpg_fractions_list.append(np.nan_to_num(raw_values,nan=0.0))
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(cpg_fractions_list, axis=0)
            aggregated_fractions = np.mean(stacked_values, axis=0)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        if self.binarize:
            return aggregated_fractions>self.threshold,aggregated_valid_cpgs
        else:
            return (aggregated_fractions,aggregated_valid_cpgs)      
   
    def load_cpg_batch(self,sample_list,**kwargs):
        bws = [pyBigWig.open(str(bigwig_file)) for bigwig_file in self.bigwig_files]
        cpgs = [self.load_cpg(**sample,bws=bws) for sample in sample_list]
        for bw in bws:
            bw.close()
        return tuple(map(list,zip(*cpgs))) # this converts the list of many tuples into a tuple of two lists

@gin.register
@gin.configurable
class MultiBedMethylModHandler(CpGHandler):
    """
    This subclass handles methylation data from one or more bedmethyl files, combining the files by the 
    specified operation and binarizing by a threshold if binarize=True
    """
    def __init__(
            self,
            bedmethyl_files: list,
            motif: str='CG,0',
            combine_operation='mean',
            binarize=False,
            threshold=0.5):    
        if not isinstance(bedmethyl_files,list):
            raise ValueError("bedmethyl_files input is not a list.")
        for bedmethyl_file in bedmethyl_files:   
            if not os.path.isfile(bedmethyl_file):
                raise OSError(f"{bedmethyl_file} does not exist.")
        self.bedmethyl_files = bedmethyl_files
        self.motif = motif
        self.combine_operation = combine_operation
        self.binarize = binarize
        self.threshold = threshold    
        
    def load_cpg(self,source,start,end):
        """
        This cpg loader is actually for any mod type specifier by motif
        """
        from dimelo import load_processed
        cpg_fractions_list = []
        aggregated_valid_cpgs = np.zeros(end - start)
        for bedmethyl_file in self.bedmethyl_files:
            start_pad = 0 - min(start,0)
            try:
                modified_base_counts,valid_base_counts = load_processed.pileup_vectors_from_bedmethyl(
                    bedmethyl_file=bedmethyl_file,
                    motif=self.motif,
                    regions=f'{source}:{max(start,0)}-{end}',
                    cores=1,
                    quiet=True,
                )
                nans_everywhere = np.full_like(
                    modified_base_counts, np.nan, dtype=float
                )
                raw_values = np.array(
                    start_pad*[np.nan] + list(
                        np.divide(
                            modified_base_counts,
                            valid_base_counts,
                            out=nans_everywhere,
                            where=valid_base_counts != 0,
                        )
                    )
                )
            except:
                raise RuntimeError(f"Error in CpG bedmethyl loading for {source}:{start}-{end}")
            valid_mask = ~np.isnan(raw_values)
            normalized_mask = valid_mask.astype(int) / len(self.bedmethyl_files)       
            # Add the normalized mask to the aggregated_valid_cpgs
            aggregated_valid_cpgs += normalized_mask
            # set nan (not a CpG) to zero
            cpg_fractions_list.append(np.nan_to_num(raw_values,nan=0.0))
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(cpg_fractions_list, axis=0)
            aggregated_fractions = np.mean(stacked_values, axis=0)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        if self.binarize:
            return aggregated_fractions>self.threshold,aggregated_valid_cpgs
        else:
            return (aggregated_fractions,aggregated_valid_cpgs)      
   
    def load_cpg_batch(self,sample_list):
        """
        This cpg loader is actually for any mod type specifier by motif
        """
        cpgs = [self.load_cpg(**sample) for sample in sample_list]
        return tuple(map(list,zip(*cpgs))) # this converts the list of many tuples into a tuple of two lists

class MultiFileCpGHandler(CpGHandler):
    """
    TODO: this class should likely replace all current CpGHandler implementations: filetype-specific implementation now lives in
    readers.py and outside that the rest of the logic is actually all the same.
    """
    def __init__(
            self,
            cpg_files: list,
            combine_operation='mean',
            binarize=False,
            threshold=0.5,
            extend_cpg_sites=False,
            cpg_values_rescale=1.0,
        ):  
        """
        This subclass handles CpG methylation data from one or more files, combining the files by the
        specified operation and binarizing by a threshold if binarize=True

        Parameters
        ----------
        cpg_files : list
            List of file paths containing CpG methylation data. An entry can also be a dict {'methyl': path,
            'cover': path} of per-strand bisulfite bigwigs, which are strand-merged on loading (see
            readers._load_bisulfite_track).
        combine_operation : str, optional
            Operation to combine data from multiple files. Default is 'mean', the mean over all files with
            the fraction of a file where it has no site counted as 0. 'valid_mean' is the mean over only
            the files that have a site, so that a site covered in some files is not diluted by the others.
        binarize : bool, optional
            Whether to binarize the methylation data. Default is False.
        threshold : float, optional
            Threshold for binarization if binarize is True. Default is 0.5.
        extend_cpg_sites : bool, optional
            Whether to extend CpG sites by one position downstream. Default is False.
        cpg_values_rescale : float, optional
            Factor to rescale CpG values. Default is 1.0.
        """  
        if not isinstance(cpg_files,list):
            raise ValueError("cpg_files input is not a list.")
        for cpg_file in cpg_files:
            for path in (cpg_file.values() if isinstance(cpg_file, dict) else [cpg_file]):
                if not os.path.isfile(path):
                    raise OSError(f"{path} does not exist.")
        self.cpg_files = cpg_files
        self.combine_operation = combine_operation
        self.binarize = binarize
        self.threshold = threshold
        self.extend_cpg_sites = extend_cpg_sites
        self.cpg_values_rescale = cpg_values_rescale

    def _check_cpg_valid(self, cpg_valid: np.ndarray) -> None:
        if not np.any(cpg_valid):
            return  # all false, nothing to check
        consecutive_pairs = cpg_valid[:-1] & cpg_valid[1:]
        if not np.any(consecutive_pairs):
            warnings.warn(
                "cpg_valid has non-false entries but no consecutive pairs — "
                "CpG dinucleotides may be incomplete. Check that your methylation "
                "file covers both C and G positions of each CpG site, or set extend_cpg_sites=True.",
                UserWarning,
                stacklevel=2,
            )
    def _check_cpg_ratio(self, cpg_ratio: np.ndarray) -> None:
        if np.any(cpg_ratio>1):
            raise ValueError(f"cpg_ratio values greater than 1 found, which is unexpected. Please check the input data and verify that cpg_values_rescale is set appropriately. Values: {cpg_ratio[cpg_ratio>1]}")

    def load_cpg(self,source,start,end,sequence=None):
        """sequence: the DNA sequence of the region, which is only used (and then required) for bisulfite pairs."""
        cpg_fractions_list = []
        valid_sites_list = []
        for cpg_file in self.cpg_files:
            raw_values, valid_mask = load_masked_track(
                file_path=cpg_file,
                contig=source,
                start=start,
                end=end,
                negative_to_value=0,
                nan_to_zero=True,
                file_type='bedmethyl' if not isinstance(cpg_file, dict) and Path(cpg_file).name.endswith(".bed.gz") else None,
                **({'sequence':sequence} if isinstance(cpg_file, dict) else {}),
            )
            raw_values *= self.cpg_values_rescale
            self._check_cpg_ratio(raw_values)
            if self.extend_cpg_sites:
                indices = np.where(valid_mask > 0)[0]
                indices = indices[indices < len(raw_values) - 1]  # Remove last index if present
                raw_values[indices + 1] = raw_values[indices]
                valid_mask[indices + 1] = 1
            self._check_cpg_valid(valid_mask)
            cpg_fractions_list.append(raw_values)
            valid_sites_list.append(valid_mask)
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(cpg_fractions_list, axis=0)
            aggregated_fractions = np.mean(stacked_values, axis=0)
            stacked_valids = np.stack(valid_sites_list, axis=0)
            aggregated_valids = np.mean(stacked_valids, axis=0)
        elif self.combine_operation=='valid_mean':
            stacked_values = np.stack(cpg_fractions_list, axis=0)
            stacked_valids = np.stack(valid_sites_list, axis=0)
            files_with_site = stacked_valids.sum(axis=0)
            aggregated_fractions = np.divide(
                (stacked_values * stacked_valids).sum(axis=0), files_with_site,
                out=np.zeros(stacked_values.shape[1]), where=files_with_site > 0,
            )
            aggregated_valids = stacked_valids.mean(axis=0)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        if self.binarize:
            return aggregated_fractions>self.threshold,aggregated_valids
        else:
            return (aggregated_fractions,aggregated_valids)
    def load_cpg_batch(self,sample_list,sequence_list=None):
        if sequence_list is None:
            sequence_list = [None]*len(sample_list)
        cpgs = [self.load_cpg(**sample,sequence=sequence) for sample,sequence in zip(sample_list,sequence_list)]
        return tuple(map(list,zip(*cpgs)))

@gin.register
@gin.configurable
class SyntheticCpGHandler(CpGHandler):
    """
    This subclass generates synthetic CpG methylation patterns based on provided DNA sequence information.
    """
    def __init__(self,landscape_specification_params=None):
        self.landscape_specification_params = landscape_specification_params
    def load_cpg(self,source,start,end,sequence):
        # find CGs
        # identify which to methylate
        return np.zeros(len(sequence)),np.zeros(len(sequence))
    def load_cpg_batch(self,sample_list,sequence_list):
        cpgs = [self.load_cpg(**sample,sequence=sequence) for sample,sequence in zip(
                    sample_list*(len(sequence_list)//len(sample_list)),
                    sequence_list
                    )
               ]
        return tuple(map(list,zip(*cpgs))) # this converts the list of many tuples into a tuple of two lists
    
################################################################################################################
####                                  LabelHandler implementations                                          ####
################################################################################################################

@gin.register
@gin.configurable
class MultiBigWigLabelHandler(LabelHandler):
    def __init__(
            self,
            bigwig_files: list,
            label_bin_size: int,
            trim_off_ends: int = 0,
            combine_operation='mean',
            normalize_counts_per=None,
            normalize_gc=False,
            binarize=False,
            threshold=5,
            scale=1,
            clip=1024,
            soft_clip=True,
            total_counts_cache_dir: str | None = None,
            ):
        """
        total_counts_cache_dir: with normalize_counts_per, the directory in which the total counts of each bigwig, a scan of the
        whole file, are cached (one small json per file, named by the file name, size and modification time), so that many
        jobs, or reruns, do not each read all the bigwigs again. None (default) scans the files every time.
        """
        if not isinstance(bigwig_files,list):
            raise ValueError("bigwig_files input is not a list.")
        self.bigwig_files = bigwig_files
        self.combine_operation = combine_operation
        self.normalize_gc = normalize_gc
        self.normalize_counts_per = normalize_counts_per
        self.binarize = binarize
        self.threshold = threshold     
        self.trim_off_ends = trim_off_ends
        self.label_bin_size = label_bin_size 
        self.counts_normalization = 0
        self.scale=scale
        self.clip=clip
        self.soft_clip=soft_clip
        if self.normalize_counts_per is not None:
            total_counts = 0
            for bigwig_file in bigwig_files:
                if total_counts_cache_dir is not None:
                    total_counts += self._cached_total_counts(bigwig_file, total_counts_cache_dir)
                    continue
                bw = pyBigWig.open(str(bigwig_file))
                # Sum across all chromosomes
                for chrom, length in bw.chroms().items():
                    stats = bw.stats(chrom, 0, length, type="sum", nBins=1,exact=True)
                    if stats[0] is not None:
                        total_counts += stats[0]
                bw.close()
            
            if self.combine_operation == 'mean':
                self.counts_normalization = (total_counts / len(bigwig_files)) / self.normalize_counts_per
            else:
                raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        else:
            self.counts_normalization = 1

    @staticmethod
    def _cached_total_counts(bigwig_file, cache_dir):
        """The total counts of a bigwig (its signal summed over all chromosomes), from a json cache in cache_dir or else scanned and cached."""
        stat = os.stat(bigwig_file)
        cache_file = os.path.join(cache_dir, f"{os.path.basename(bigwig_file)}.{stat.st_size}.{stat.st_mtime_ns}.total.json")
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                return json.load(f)['total_counts']
        total_counts = 0
        bw = pyBigWig.open(str(bigwig_file))
        for chrom, length in bw.chroms().items():
            stats = bw.stats(chrom, 0, length, type="sum", nBins=1,exact=True)
            if stats[0] is not None:
                total_counts += stats[0]
        bw.close()
        os.makedirs(cache_dir, exist_ok=True)
        tmp_file = f"{cache_file}.{os.getpid()}.tmp"
        with open(tmp_file, 'w') as f:
            json.dump({'file': str(bigwig_file), 'total_counts': total_counts}, f)
        os.replace(tmp_file, cache_file)
        return total_counts
 
    def _read_values(self,source,start,end,bws):
        """Per-base values for each bigwig over [start,end), zero-padded off contig ends and nan -> 0."""
        values_list = []
        if (end - start)%self.label_bin_size != 0: # - 2*self.trim_off_ends
            raise ValueError(f"Genomic region {source}:{start}-{end} cannot be evenly binned into bins of size {self.label_bin_size}.")
        for bw in bws:
            self.chroms = bw.chroms()
            start_pad = max(-(start+self.trim_off_ends),0)
            end_pad = max(end-self.trim_off_ends,self.chroms[source]) - self.chroms[source]
            try:
                raw_values = start_pad*[0] + bw.values(
                    source,
                    max(start+self.trim_off_ends,0),
                    min(end-self.trim_off_ends,self.chroms[source])
                    ) + end_pad*[0]
                # set nan to zero
                values_list.append(np.nan_to_num(raw_values,nan=0.0))
            except Exception as e:
                raise RuntimeError(f"Error in bigwig loading for {source}:{start}-{end}. contig length {self.chroms[source]}") from e
        return values_list

    def _apply_clipping(self,aggregated_values):
        if self.binarize:
            return aggregated_values>self.threshold
        else:
            if self.soft_clip:
                # sqrt over clip threshold
                aggregated_values = np.where(aggregated_values>self.clip,
                                             self.clip + np.sqrt(np.maximum(aggregated_values - self.clip, 0)),
                                             aggregated_values)
                return aggregated_values
            else:
                return np.clip(a=self.scale*aggregated_values, a_min=0, a_max=self.clip)

    def load_read_counts_batch(self,sample_list):
        """
        The raw signal of the bigwig files summed over each label bin (for a track of read counts per base, the
        number of reads in the bin), for each sample: a list of (number of bins,) arrays. It is the mean over the
        files, before any correction, normalization or clipping of the labels.
        """
        bws = [pyBigWig.open(str(bigwig_file)) for bigwig_file in self.bigwig_files]
        try:
            return [
                np.mean(np.stack(self._read_values(**sample,bws=bws), axis=0), axis=0).reshape(-1,self.label_bin_size).sum(axis=1)
                for sample in sample_list
            ]
        finally:
            for bw in bws:
                bw.close()

    def load_labels(self,source,start,end,bws,gc_content):
        values_list = self._read_values(source,start,end,bws)
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(values_list, axis=0)
            aggregated_values = np.mean(stacked_values, axis=0).reshape(-1,self.label_bin_size).mean(axis=1)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        if self.normalize_gc:
            # This may in future be replaced with a more sophisticated calculation
            aggregated_values = aggregated_values/(gc_content + 0.1)
        aggregated_values = aggregated_values/self.counts_normalization
        return self._apply_clipping(aggregated_values)

    def load_labels_batch(self,sample_list,gc_content_list=None):
        bws = [pyBigWig.open(str(bigwig_file)) for bigwig_file in self.bigwig_files]
        if self.normalize_gc:
            if gc_content_list is None:
                raise ValueError("Must provide a gc_content_list if MultiBigWigLabelHandler.normalize_gc = True")
            labels = [self.load_labels(**sample,bws=bws,gc_content=gc_content) for sample,gc_content in zip(sample_list,gc_content_list)]  
        else:
            labels = [self.load_labels(**sample,bws=bws,gc_content=None) for sample in sample_list]
        for bw in bws:
            bw.close()
        # for region,label in zip(regions_list,labels):
        #     print(f'summary for {region}: min=',np.min(label),'max=',np.max(label),'mean',np.mean(label))
        return labels

@gin.register
@gin.configurable
class DepthCorrectedBigWigLabelHandler(MultiBigWigLabelHandler):
    """
    Like MultiBigWigLabelHandler, but corrects each bin for local read depth: the bin-mean signal is
    divided by (bin-mean depth + depth_pseudocount), where depth is the per-base sum of the bigwigs listed
    in depth_bigwig_files. This is intended for e.g. Fiber-seq accessible counts (hapN.acc.bw), where the
    depth is acc + link + nuc (hapN.link.bw, hapN.nuc.bw).

    depth_bigwig_files has one entry per bigwig in bigwig_files, each a list of the files to sum.

    If normalize_counts_per is set, values are put in units of the uncorrected signal, so that the genome-wide
    mean is comparable (it is N / genome_length for N=normalize_counts_per, as in MultiBigWigLabelHandler):
        value = (signal / (depth + pseudocount)) * (N / genome_length) / p0,
    where p0 = genome-wide sum(signal) / sum(depth). The pseudocount (default 1) keeps low-depth bins from
    being inflated; zero-depth bins have zero signal and so remain zero.
    """
    def __init__(
            self,
            bigwig_files: list,
            depth_bigwig_files: list,
            label_bin_size: int,
            depth_pseudocount: float = 1.0,
            trim_off_ends: int = 0,
            combine_operation='mean',
            normalize_counts_per=None,
            normalize_gc=False,
            binarize=False,
            threshold=5,
            scale=1,
            clip=1024,
            soft_clip=True,
            ):
        if normalize_gc:
            raise NotImplementedError("normalize_gc is not supported with depth correction.")
        if combine_operation != 'mean':
            raise NotImplementedError(f"No implementation for {combine_operation}.")
        if not isinstance(depth_bigwig_files,list) or len(depth_bigwig_files)!=len(bigwig_files) \
                or not all(isinstance(group,(list,tuple)) and len(group)>0 for group in depth_bigwig_files):
            raise ValueError("depth_bigwig_files must be a list with one non-empty list of files per bigwig in bigwig_files.")
        super().__init__(
            bigwig_files=bigwig_files,
            label_bin_size=label_bin_size,
            trim_off_ends=trim_off_ends,
            combine_operation=combine_operation,
            normalize_counts_per=None, # the parent would normalize by the uncorrected signal total
            normalize_gc=normalize_gc,
            binarize=binarize,
            threshold=threshold,
            scale=scale,
            clip=clip,
            soft_clip=soft_clip,
        )
        self.normalize_counts_per = normalize_counts_per
        self.depth_bigwig_files = [[str(f) for f in group] for group in depth_bigwig_files]
        self.depth_pseudocount = depth_pseudocount
        if normalize_counts_per is not None:
            # bigwig header sumData is the sum of value*bases, the same total as the exact per-chromosome stats
            def total(bigwig_file):
                bw = pyBigWig.open(str(bigwig_file))
                header_sum = bw.header()['sumData']
                bw.close()
                return header_sum
            signal_total = sum(total(f) for f in bigwig_files)
            depth_total = sum(total(f) for group in self.depth_bigwig_files for f in group)
            bw = pyBigWig.open(str(bigwig_files[0]))
            genome_length = sum(bw.chroms().values())
            bw.close()
            signal_fraction = signal_total / depth_total # p0
            self.counts_normalization = signal_fraction * genome_length / normalize_counts_per

    def load_labels(self,source,start,end,bws,gc_content,depth_bws):
        signal = np.mean(self._read_values(source,start,end,bws),axis=0)
        depth = np.mean(
            [np.sum(self._read_values(source,start,end,group),axis=0) for group in depth_bws],
            axis=0,
        )
        signal = signal.reshape(-1,self.label_bin_size).mean(axis=1)
        depth = depth.reshape(-1,self.label_bin_size).mean(axis=1)
        denominator = depth + self.depth_pseudocount
        # zero-depth bins have no signal; keep them at zero even when depth_pseudocount=0
        aggregated_values = np.divide(signal, denominator, out=np.zeros_like(signal), where=denominator>0)/self.counts_normalization
        return self._apply_clipping(aggregated_values)

    def load_labels_batch(self,sample_list,gc_content_list=None):
        bws = [pyBigWig.open(str(bigwig_file)) for bigwig_file in self.bigwig_files]
        depth_bws = [[pyBigWig.open(f) for f in group] for group in self.depth_bigwig_files]
        try:
            labels = [self.load_labels(**sample,bws=bws,gc_content=None,depth_bws=depth_bws) for sample in sample_list]
        finally:
            for bw in bws + [bw for group in depth_bws for bw in group]:
                bw.close()
        return labels

@gin.register
@gin.configurable
class MultiBedGzLabelHandler(LabelHandler):
    """
    Loads per-position counts (e.g. CAGE or Iso-seq TSS counts) from tabix-indexed bed.gz files into binned label
    vectors. Per bin, in order: mean counts per base over the bin; optional GC normalization; optional copy-number
    (depth) correction; division by counts_normalization (library size, so that the total is normalize_counts_per);
    clipping.

    Copy-number (depth) correction. If depth_bigwig_files is given, each bin is divided by the local DNA depth
    ratio, so that the labels no longer carry the copy number of the sample (e.g. aneuploidy of a cell line):
        ratio = clip(bin mean of summed depth / genome-wide mean depth, depth_ratio_min, depth_ratio_max) ** depth_exponent
    depth_bigwig_files is one list of per-base depth bigwigs from the same cell line (their values are summed, e.g.
    the Fiber-seq acc, link and nuc tracks, which add up to the total coverage). The genome-wide mean depth comes from
    the bigwig headers, so it includes assembly gaps. There is deliberately no smoothing: long-read depth is smooth
    at the bin scale wherever the genome is mappable. The ratio is clamped only as a numerical guard, so these are
    limits on how far the counts of one bin can be rescaled, not statements about copy number: counts are divided by
    the ratio, so they are scaled up by at most 1/depth_ratio_min and down by at most 1/depth_ratio_max.
    depth_ratio_min (must be > 0, default 0.25) stops zero-depth assembly gaps and noisy low-depth bins from being
    amplified (at most 4x). It is the riskier side, as it amplifies noise, so it should not be lowered casually.
    depth_ratio_max (default 32) is deliberately high, so that real focal amplifications, which can reach tens of
    copies, are corrected and not clipped. depth_exponent=1 assumes expression scales linearly with copy number
    (given the epigenetic state); lower values correct less.
    Library-size normalization. Without depth correction counts_normalization is the library's total counts over
    normalize_counts_per, so that the track sums to normalize_counts_per. With depth correction the total is the
    depth-CORRECTED one, the sum over all rows of count / ratio, so that the corrected track again sums to
    normalize_counts_per (the correction would otherwise move the total of a line, by 10% or more for aneuploid lines, and
    with it the scale at which lines are compared). Rows on contigs the depth bigwigs do not have are not corrected. The
    ratio of a row is that of the genome-aligned bin of label_bin_size bases that contains it, whereas the labels are
    binned from the start of each sample, which averages out. The corrected total needs the depth of every bin with a row,
    which takes minutes per library, so it is cached in a small json file next to the bed (or in depth_total_cache_dir),
    keyed by everything it depends on: the bed and bigwig files (path, size, modification time), the bin size and the
    clamp and exponent. A second handler on the same inputs reads it at once, so compute it once ahead of parallel jobs.
    """
    def __init__(
            self,
            bedgz_files: list,
            label_bin_size: int,
            combine_operation='mean',
            normalize_counts_per=None,
            normalize_gc=False,
            binarize=False,
            threshold=5,
            scale=1,
            clip=1024,
            soft_clip=True,
            depth_bigwig_files: list | None = None,
            depth_ratio_min: float = 0.25,
            depth_ratio_max: float = 32.0,
            depth_exponent: float = 1.0,
            depth_total_cache_dir: str | None = None,
            ):    
        self.depth_bigwig_files = None
        self.depth_total_cache_dir = depth_total_cache_dir
        if depth_bigwig_files is not None:
            if not isinstance(depth_bigwig_files,(list,tuple)) or len(depth_bigwig_files)==0:
                raise ValueError("depth_bigwig_files must be a non-empty list of bigwig files whose depths are summed.")
            if not 0 < depth_ratio_min <= depth_ratio_max:
                raise ValueError(f"Need 0 < depth_ratio_min <= depth_ratio_max, got {depth_ratio_min} and {depth_ratio_max}.")
            self.depth_bigwig_files = [str(f) for f in depth_bigwig_files]
            self.depth_ratio_min = depth_ratio_min
            self.depth_ratio_max = depth_ratio_max
            self.depth_exponent = depth_exponent
            # bigwig header sumData is the sum of value*bases; the genome length is the contig lengths of the first file
            depth_total = 0
            for bigwig_file in self.depth_bigwig_files:
                bw = pyBigWig.open(bigwig_file)
                depth_total += bw.header()['sumData']
                if bigwig_file==self.depth_bigwig_files[0]:
                    genome_length = sum(bw.chroms().values())
                bw.close()
            self.depth_baseline = depth_total / genome_length
            if not self.depth_baseline > 0:
                raise ValueError(f"Mean depth of {self.depth_bigwig_files} is not positive.")
        self.bedgz_files = [str(bedgz_file) for bedgz_file in bedgz_files]
        self.label_bin_size = label_bin_size
        self.combine_operation = combine_operation
        self.normalize_counts_per = normalize_counts_per
        self.normalize_gc = normalize_gc
        self.binarize = binarize
        self.threshold = threshold
        self.scale=scale
        self.clip=clip
        self.soft_clip=soft_clip
        if self.normalize_counts_per is not None:
            total_counts = 0
            for bedgz_file in self.bedgz_files:
                if self.depth_bigwig_files is not None:
                    total_counts += self._depth_corrected_total(bedgz_file)
                    continue
                tbx = pysam.TabixFile(bedgz_file)
                for chrom in tbx.contigs:
                    for row in tbx.fetch(chrom):
                        tabix_fields = row.split("\t")
                        counts = int(tabix_fields[4])
                        total_counts += counts
            
            if self.combine_operation == 'mean':
                self.counts_normalization = (total_counts / len(self.bedgz_files)) / self.normalize_counts_per
            else:
                raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        else:
            self.counts_normalization = 1
                
    def _depth_corrected_total_cache_file(self,bedgz_file):
        """Path of the json cache of the depth-corrected total of this bed, which is specific to everything the total depends on."""
        def file_state(path):
            st = os.stat(path)
            return [os.path.abspath(path), st.st_size, st.st_mtime_ns]
        key = {
            'version': 1,
            'bed': file_state(bedgz_file),
            'depth': [file_state(path) for path in self.depth_bigwig_files],
            'bin_size': self.label_bin_size,
            'ratio_min': self.depth_ratio_min, 'ratio_max': self.depth_ratio_max, 'exponent': self.depth_exponent,
        }
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
        cache_dir = self.depth_total_cache_dir or os.path.dirname(os.path.abspath(bedgz_file))
        return os.path.join(cache_dir, f"{os.path.basename(bedgz_file)}.cn_total.{digest}.json")

    def _depth_corrected_total(self,bedgz_file):
        """The sum over the rows of the bed of count / depth ratio, cached (see the class docstring)."""
        cache_file = self._depth_corrected_total_cache_file(bedgz_file)
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                return json.load(f)['corrected_total']
        print(f"Computing the depth-corrected library size of {bedgz_file} (once; cached in {cache_file})",flush=True)
        corrected_total, raw_total, uncorrected_counts = self._compute_depth_corrected_total(bedgz_file)
        print(f"  raw total {raw_total:.0f}, corrected total {corrected_total:.0f} ({corrected_total/raw_total:.3f}x); "
              f"{uncorrected_counts/raw_total:.2%} of the counts are on contigs without depth and not corrected",flush=True)
        try:
            os.makedirs(os.path.dirname(cache_file),exist_ok=True)
            tmp_file = f"{cache_file}.{os.getpid()}.tmp"
            with open(tmp_file,'w') as f:
                json.dump({'corrected_total':corrected_total,'raw_total':raw_total,'uncorrected_counts':uncorrected_counts,
                           'bed':os.path.abspath(bedgz_file),'depth_bigwig_files':self.depth_bigwig_files},f)
            os.replace(tmp_file,cache_file) # atomic, so that parallel jobs never read a partial file
        except OSError as e:
            warnings.warn(f"Could not cache the depth-corrected library size in {cache_file}: {e}")
        return corrected_total

    def _compute_depth_corrected_total(self,bedgz_file,chunk_bins=32768):
        """
        Returns (sum of count / depth ratio over the rows, sum of the counts, counts on contigs without depth), with the depth
        ratio of a row that of the genome-aligned bin of label_bin_size bases containing it, as depth_ratio() computes it.
        The depth is read in chunks of chunk_bins bins, and only where there are rows.
        """
        bin_size = self.label_bin_size
        tbx = pysam.TabixFile(bedgz_file)
        bws = [pyBigWig.open(f) for f in self.depth_bigwig_files]
        contig_lengths = bws[0].chroms()
        corrected_total = raw_total = uncorrected_counts = 0.0
        for contig in tbx.contigs:
            positions, counts = [], []
            for row in tbx.fetch(contig):
                tabix_fields = row.split("\t")
                positions.append(int(tabix_fields[1])); counts.append(int(tabix_fields[4]))
            positions = np.array(positions,dtype=np.int64); counts = np.array(counts,dtype=np.float64)
            raw_total += counts.sum()
            if contig not in contig_lengths:
                corrected_total += counts.sum(); uncorrected_counts += counts.sum()
                continue
            contig_length = contig_lengths[contig]
            bins = positions // bin_size
            chunk_of_row = bins // chunk_bins
            for chunk in np.unique(chunk_of_row):
                start = int(chunk) * chunk_bins * bin_size
                end = min(start + chunk_bins * bin_size, contig_length)
                depth = np.zeros(chunk_bins * bin_size)
                if end > start:
                    for bw in bws:
                        depth[:end-start] += np.nan_to_num(bw.values(contig,start,end,numpy=True),nan=0.0) # as _read_values
                ratio = depth.reshape(-1,bin_size).mean(axis=1) / self.depth_baseline
                ratio = np.clip(ratio,self.depth_ratio_min,self.depth_ratio_max) ** self.depth_exponent
                in_chunk = chunk_of_row == chunk
                corrected_total += (counts[in_chunk] / ratio[bins[in_chunk] - int(chunk) * chunk_bins]).sum()
        for bw in bws:
            bw.close()
        return corrected_total, raw_total, uncorrected_counts

    def counts_vector_from_bedgz(self,bedgz_file,chrom,start,end):
        counts_vector = np.zeros(end-start)
        start_pad = 0 - min(start,0)
        for row in pysam.TabixFile(str(bedgz_file)).fetch(chrom,max(start,0),end):
            tabix_fields = row.split("\t")
            genomic_coord = int(tabix_fields[1])
            counts = int(tabix_fields[4])
            counts_vector[genomic_coord-start]+=counts
        return counts_vector
        
    def depth_ratio(self,source,start,end,depth_bws):
        """Per-bin ratio of the local summed depth to the genome-wide mean depth, clamped; see the class docstring."""
        depth = np.zeros(end-start)
        for bw in depth_bws:
            contig_length = bw.chroms()[source]
            lo, hi = max(start,0), min(end,contig_length) # zero depth off the contig ends
            if hi>lo:
                depth[lo-start:hi-start] += np.nan_to_num(np.array(bw.values(source,lo,hi),dtype=float),nan=0.0)
        ratio = depth.reshape(-1,self.label_bin_size).mean(axis=1) / self.depth_baseline
        return np.clip(ratio,self.depth_ratio_min,self.depth_ratio_max) ** self.depth_exponent

    def _binned_counts_per_base(self,source,start,end):
        """Mean over the bed files of the counts per base, averaged within each label bin: (number of bins,)."""
        values_list = []
        if (end - start)%self.label_bin_size != 0: # - 2*self.trim_off_ends
            raise ValueError(f"Genomic region {source}:{start}-{end} cannot be evenly binned into bins of size {self.label_bin_size}.") # after trimming {self.trim_off_ends} from the ends of the input
        for bedgz_file in self.bedgz_files:
            values_list.append(self.counts_vector_from_bedgz(bedgz_file,source,start,end))
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(values_list, axis=0)
            return np.mean(stacked_values, axis=0).reshape(-1,self.label_bin_size).mean(axis=1)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")

    def load_read_counts_batch(self,sample_list):
        """
        The raw number of reads in each label bin, for each sample: a list of (number of bins,) arrays. These are the
        counts of the bed files themselves, before any correction or normalization of the labels.
        """
        return [self._binned_counts_per_base(**sample)*self.label_bin_size for sample in sample_list]

    def load_labels(self,source,start,end,bedgz_files,gc_content,depth_bws=None):
        aggregated_values = self._binned_counts_per_base(source,start,end)
        if self.normalize_gc:
            # This may in future be replaced with a more sophisticated calculation
            aggregated_values = aggregated_values/(gc_content + 0.1)

        if self.depth_bigwig_files is not None:
            if depth_bws is None: # load_labels called directly rather than through load_labels_batch
                depth_bws = [pyBigWig.open(f) for f in self.depth_bigwig_files]
                try:
                    aggregated_values = aggregated_values/self.depth_ratio(source,start,end,depth_bws)
                finally:
                    for bw in depth_bws:
                        bw.close()
            else:
                aggregated_values = aggregated_values/self.depth_ratio(source,start,end,depth_bws)

        aggregated_values = aggregated_values/self.counts_normalization

        if self.binarize:
            return aggregated_values>self.threshold
        else:
            if self.soft_clip:
                # sqrt over clip threshold
                aggregated_values = np.where(aggregated_values>self.clip,
                                             self.clip + np.sqrt(np.maximum(aggregated_values - self.clip, 0)),
                                             aggregated_values)
                return aggregated_values
            else:
                return np.clip(a=self.scale*aggregated_values, a_min=0, a_max=self.clip)       
    def load_labels_batch(self,sample_list,gc_content_list=None):
        depth_bws = [pyBigWig.open(f) for f in self.depth_bigwig_files] if self.depth_bigwig_files is not None else None
        try:
            if self.normalize_gc:
                if gc_content_list is None:
                    raise ValueError("Must provide a gc_content_list if MultiBigWigLabelHandler.normalize_gc = True")
                labels = [self.load_labels(**sample,bedgz_files=self.bedgz_files,gc_content=gc_content,depth_bws=depth_bws) for sample,gc_content in zip(sample_list,gc_content_list)]  
            else:
                labels = [self.load_labels(**sample,bedgz_files=self.bedgz_files,gc_content=None,depth_bws=depth_bws) for sample in sample_list]
        finally:
            if depth_bws is not None:
                for bw in depth_bws:
                    bw.close()

        return labels

@gin.register
@gin.configurable
class MultiBigWigCpGLabelHandler(LabelHandler):
    """
    This LabelHandler uses the MultiBigWigCpGHandler to load appropriate CpG track information, then repurposes it
    to create label vectors for a sequence-to-methylation model. 
    """
    def __init__(
        self,
        bigwig_files: list,
        label_bin_size: int,
        combine_operation='mean',
        binarize=False,
        threshold=0.5,
        no_cpgs_value=0.7,
    ):
        self.label_bin_size = label_bin_size
        self.no_cpgs_value = no_cpgs_value
        self.binarize = binarize
        self.threshold = threshold
        self.cpg_handler = MultiBigWigCpGHandler(
            bigwig_files=bigwig_files,
            combine_operation=combine_operation,
            binarize=binarize,
            threshold=threshold,
        )
    def load_labels(self,source,start,end):
        if (end - start)%self.label_bin_size != 0:
            raise ValueError(f"Genomic region {source}:{start}-{end} cannot be evenly binned into bins of size {self.label_bin_size}.")
        bws = [pyBigWig.open(str(bigwig_file)) for bigwig_file in self.cpg_handler.bigwig_files]
        aggregated_fractions,aggregated_valid_cpgs = self.cpg_handler.load_cpg(source,start,end,bws=bws)
        for bw in bws:
            bw.close()

        # Reshape into bins and calculate mean for valid CpG sites
        fractions_reshaped = aggregated_fractions.reshape(-1, self.label_bin_size)
        valid_cpgs_reshaped = aggregated_valid_cpgs.reshape(-1, self.label_bin_size)

        valid_rows = valid_cpgs_reshaped.sum(axis=1) > 0  # Identify rows with valid CpG values
    
        bin_means = np.full(valid_cpgs_reshaped.shape[0], self.no_cpgs_value)  # Initialize with default value
        valid_sums = valid_cpgs_reshaped.sum(axis=1)
        bin_means = np.divide(
            fractions_reshaped.sum(axis=1),
            valid_sums,
            out=bin_means,
            where=valid_sums > 0
        )
        
        if self.binarize:
            return bin_means>self.threshold
        else:
            return bin_means

    def load_labels_batch(self,sample_list):
        return [self.load_labels(**sample) for sample in sample_list]
        
@gin.register
@gin.configurable
class MultiBedMethylLabelHandler(LabelHandler):
    """
    This LabelHandler uses the MultiBedMethylModHandler to load appropriate modification track information, then repurposes it
    to create label vectors for a sequence-to-mod-fraction model. 
    """
    def __init__(
        self,
        bedmethyl_files: list,
        label_bin_size: int,
        motif: str = 'A,0',
        combine_operation='mean',
        binarize=False,
        threshold=0.5,
        no_mods_value=0.0,
    ):
        self.label_bin_size = label_bin_size
        self.no_mods_value = no_mods_value
        self.binarize = binarize
        self.threshold = threshold
        self.methyl_handler = MultiBedMethylModHandler(
            bedmethyl_files=bedmethyl_files,
            motif=motif,
            combine_operation=combine_operation,
            binarize=binarize,
            threshold=threshold,
        )
    def load_labels(self,source,start,end):
        if (end - start)%self.label_bin_size != 0:
            raise ValueError(f"Genomic region {source}:{start}-{end} cannot be evenly binned into bins of size {self.label_bin_size}.")
        aggregated_fractions,aggregated_valid_mods = self.methyl_handler.load_cpg(source,start,end)

        # Reshape into bins and calculate mean for valid CpG sites
        fractions_reshaped = aggregated_fractions.reshape(-1, self.label_bin_size)
        valid_mods_reshaped = aggregated_valid_mods.reshape(-1, self.label_bin_size)
    
        bin_means = np.full(valid_mods_reshaped.shape[0], self.no_mods_value)  # Initialize with default value
        bin_means = np.divide(
            fractions_reshaped.sum(axis=1),
            valid_mods_reshaped.sum(axis=1),
            out=bin_means,
            where=valid_mods_reshaped.sum(axis=1) > 0,
        )
        
        if self.binarize:
            return bin_means>self.threshold
        else:
            return bin_means

    def load_labels_batch(self,sample_list):
        return [self.load_labels(**sample) for sample in sample_list]  

@gin.register
@gin.configurable
class BamCovLabelHandler(LabelHandler):
    """
    This LabelHandler pysam to load read coverage information, then repurposes it
    to create label vectors for a sequence-to-coverage model. 
    """
    def __init__(
            self,
            bam_files: list,
            label_bin_size: int,
            combine_operation='mean',
            normalize_counts_per=None,
            scale=1,
            clip=1024,
            soft_clip=True,
            ):
        self.bam_files = [str(bam_file) for bam_file in bam_files]
        self.label_bin_size = label_bin_size
        self.combine_operation = combine_operation
        self.normalize_counts_per = normalize_counts_per
        self.scale=scale
        self.clip=clip
        self.soft_clip=soft_clip
        total_reads = 0
        for bam_file in self.bam_files:   
            if os.path.isfile(bam_file):
                try:
                    bam = pysam.AlignmentFile(bam_file)
                    self.chroms = dict(zip(bam.references, bam.lengths))
                    total_reads += bam.mapped
                    bam.close()
                except:
                    raise ValueError(f"{bam_file} cannot be opened by pysam AlignmentFile.")
            else:
                raise OSError(f"{bam_file} does not exist.")
        if self.normalize_counts_per is not None and self.bam_files:
            self.read_depth_scaling = self.normalize_counts_per / (total_reads / len(self.bam_files))
        else:
            self.read_depth_scaling = 1
    def load_labels(self,source,start,end):
        if (end - start)%self.label_bin_size != 0:
            raise ValueError(f"Genomic region {source}:{start}-{end} cannot be evenly binned into bins of size {self.label_bin_size}.")
        values_list = []
        for bam_file in self.bam_files:
            bam = pysam.AlignmentFile(bam_file)
            start_pad = max(-start,0)
            end_pad = max(end,self.chroms[source]) - self.chroms[source]
            try:
                values = np.array(
                    start_pad*[0] + 
                    [
                        sum(x) for x in zip(
                            *(
                                bam.count_coverage(
                                    source,
                                    max(start,0),
                                    min(end,self.chroms[source])
                                )
                            )
                        )
                    ] + end_pad*[0])
                values_list.append(values)
            except Exception as e:
                raise RuntimeError(f"Error in coverage loading for {source}:{start}-{end} from {bam_file}. contig length {self.chroms[source]}") from e
        if self.combine_operation=='mean':
            # Stack the arrays along a new axis (0) and compute the mean along this axis
            stacked_values = np.stack(values_list, axis=0)
            aggregated_values = np.mean(stacked_values, axis=0).reshape(-1,self.label_bin_size).mean(axis=1)
        else:
            raise NotImplementedError(f"No implementation for {self.combine_operation}.")
        
        aggregated_values = self.read_depth_scaling * aggregated_values
        
        if self.soft_clip:
            # sqrt over clip threshold
            aggregated_values = np.where(aggregated_values>self.clip,
                                         self.clip + np.sqrt(np.maximum(aggregated_values - self.clip, 0)),
                                         aggregated_values)
            return aggregated_values
        else:
            return np.clip(a=self.scale*aggregated_values, a_min=0, a_max=self.clip)
    def load_labels_batch(self,sample_list):
        return [self.load_labels(**sample) for sample in sample_list]

################################################################################################################
####                           MultimethylMultitaskIOHandler implementations                                ####
################################################################################################################

@gin.register
@gin.configurable
class MultiMethylAtacCageAtlases(MultimethylMultitaskIOHandler):
    """
    Builds ATAC-seq and CAGE-seq label tracks for methylation atlas cell types, with the input and label files of
    each conditioning state listed explicitly in match_file, a tab-separated table with a header row and one row
    per conditioning state. Columns are looked up by header name, in any order, and extra columns (e.g. notes) are
    ignored. Blank lines and lines starting with '#' are skipped. The columns are:
        state_name       required, unique, human-readable full name of the conditioning state (e.g.
                         'Pancreatic alpha cell'). It is recorded in the 'state_name' column of the io_mappings
                         for every task of the row. It should be specific enough to describe the methylation input
                         and, where they differ, no more specific than the matched ATAC/CAGE labels actually are.
                         It is a label only: the integer 'cell_type' io_mappings column (the conditioning state
                         index, the order of the rows) is what determines how the data is arranged.
        methylation_files  required; one or more CpG methylation bigwigs, separated by ';'. Several files are
                         averaged into the one conditioning state. Per-strand bisulfite data is given as pairs
                         'methyl.bw|cover.bw' (a methylated-fraction and a coverage bigwig, see
                         readers._load_bisulfite_track), which are strand-merged on loading, and replicate pairs
                         are averaged over the replicates that cover a site. A row has either pairs or plain files.
        atac_files       ATAC-seq bigwigs, separated by ';'; empty or 'None' for no ATAC task.
        atac_scale, atac_clip   required if atac_files is given; the scale and clip of the ATAC labels.
        cage_files       CAGE-seq bed.gz files, separated by ';'; empty or 'None' for no CAGE task.
        cage_scale, cage_clip   required if cage_files is given; the scale and clip of the CAGE labels.
    Each row needs at least one ATAC or CAGE file. File names are separated by ';' rather than ',' because
    names can contain commas. A file name is resolved against the methylation_directory, atac_directory or
    cage_directory of its column if one is given, and an absolute path is used as it is whatever the directory, so
    the directories are optional shortcuts rather than constraints. Every file must exist.

    With merge_labels=True (default) the files of a modality in a row are combined into a single task; otherwise
    each file is its own task. The 'methylation_files' and 'label_files' io_mappings entries hold the names of the
    files (without directories) of the task.

    TODO: consider an option to preserve a fixed task structure rather than rebuilding each time
    """
    TSV_REQUIRED_COLUMNS = ['state_name','methylation_files','atac_files','atac_scale','atac_clip','cage_files','cage_scale','cage_clip']

    def __init__(
            self,
            ref_genome,
            match_file,
            label_bin_size,
            label_num_bins,
            methylation_directory=None,
            atac_directory=None,
            cage_directory=None,
            merge_labels: bool=True,
            max_chunks_in_mem: int=100,
            normalize_label_gc: bool=False,
            binarize_cpg: bool=False,
            binarize_labels: bool=False,
            threshold_cpg: float | None=None,
            threshold_labels: float | None=None,
    ):
        self.merge_labels = merge_labels
        self.max_chunks_in_mem = max_chunks_in_mem
        self.label_num_bins = label_num_bins
        self.label_bin_size = label_bin_size
        self.binarize_labels = binarize_labels

        self.labels_specifier_list = [
            # List of dicts defined as follows:
            #  'celltype_index':integer index of the conditioning state
            #  'indices':channel indices of the label tracks of the conditioning state
            #  'sequence_handler':SequenceHandler instance
            #  'cpg_handler':CpGHandler instance
            #  'label_handlers':LabelHandler instances, one per channel in 'indices'
        ]
        self.io_mappings_list = []
        label_channel_index = 0

        states = self._parse_match_file(match_file, methylation_directory, atac_directory, cage_directory)
        self.state_names = [state['state_name'] for state in states]
        for celltype_index,state in enumerate(tqdm(states,desc='Setting up input and label files')):
            sequence_handler = SingleFastaHandler(ref_genome=ref_genome)
            if isinstance(state['methylation_files'][0], dict): # per-strand bisulfite pairs
                cpg_handler = MultiFileCpGHandler(
                    cpg_files = state['methylation_files'],
                    combine_operation = 'valid_mean',
                    binarize = binarize_cpg,
                    threshold = threshold_cpg if threshold_cpg is not None else 0.5,
                )
            else:
                cpg_handler = MultiBigWigCpGHandler(
                    bigwig_files = state['methylation_files'],
                    binarize = binarize_cpg,
                    threshold = threshold_cpg,
                )
            methylation_names = tuple(
                (entry['methyl'] if isinstance(entry, dict) else entry).name for entry in state['methylation_files']
            )
            label_channel_indices = []
            label_handlers = []
            for data_type,handler_cls,files_argument,files_key in (
                ('ATAC-seq',MultiBigWigLabelHandler,'bigwig_files','atac'),
                ('CAGE-seq',MultiBedGzLabelHandler,'bedgz_files','cage'),
            ):
                files = state[f'{files_key}_files']
                # one task combining all the files of the modality, or one task per file
                task_files_list = [files] if self.merge_labels and files else [[file] for file in files]
                for task_files in task_files_list:
                    label_handlers.append(handler_cls(**{
                        files_argument: task_files,
                        'label_bin_size': label_bin_size,
                        'normalize_gc': normalize_label_gc,
                        'binarize': binarize_labels,
                        'threshold': threshold_labels,
                        'scale': state[f'{files_key}_scale'],
                        'clip': state[f'{files_key}_clip'],
                    }))
                    label_channel_indices.append(label_channel_index)
                    self.io_mappings_list.append({
                        'channel':label_channel_index,
                        'cell_type':celltype_index,
                        'state_name':state['state_name'],
                        'data_type':data_type,
                        'genome':sequence_handler.ref_genome,
                        'methylation_files':methylation_names,
                        'label_files':tuple(file.name for file in task_files),
                    })
                    label_channel_index+=1
            self.labels_specifier_list.append(
                {
                    'celltype_index':celltype_index,
                    'indices':label_channel_indices,
                    'sequence_handler':sequence_handler,
                    'cpg_handler':cpg_handler,
                    'label_handlers':label_handlers,
                }
            )
        self.num_tracks = label_channel_index
        self.cell_types = len(states)

    @classmethod
    def _parse_match_file(cls, match_file, methylation_directory=None, atac_directory=None, cage_directory=None):
        """Parse and validate the match file into a list of dicts (one per conditioning state) of resolved Paths."""
        with open(match_file) as f:
            lines = [line.rstrip('\n') for line in f if line.strip() and not line.startswith('#')]
        if not lines:
            raise ValueError(f"{match_file} is empty.")
        header = [column.strip() for column in lines[0].split('\t')]
        missing_columns = [column for column in cls.TSV_REQUIRED_COLUMNS if column not in header]
        if missing_columns:
            raise ValueError(f"{match_file} is missing columns {missing_columns}; found {header}.")
        directories = {
            'methylation_files':methylation_directory,
            'atac_files':atac_directory,
            'cage_files':cage_directory,
        }
        def resolve_file(name, column, state_name):
            name = name.strip()
            if directories[column] is None:
                if not Path(name).is_absolute():
                    raise ValueError(f"{match_file}, {state_name}: '{name}' in {column} is not an absolute path and no directory is configured for it.")
                path = Path(name)
            else:
                path = Path(directories[column]) / name # an absolute name replaces the directory when joined
            if not path.is_file():
                raise OSError(f"{match_file}, {state_name}: {path} ({column}) does not exist.")
            return path
        def resolve_files(value, column, state_name):
            value = value.strip()
            if value in ('','None'):
                return []
            paths = []
            for name in value.split(';'):
                if '|' in name:
                    parts = name.split('|')
                    if column != 'methylation_files' or len(parts) != 2:
                        raise ValueError(f"{match_file}, {state_name}: '{name}' in {column}: only methylation_files can have 'methyl.bw|cover.bw' pairs, with exactly one '|'.")
                    paths.append({'methyl': resolve_file(parts[0], column, state_name), 'cover': resolve_file(parts[1], column, state_name)})
                else:
                    paths.append(resolve_file(name, column, state_name))
            return paths
        states = []
        for line in lines[1:]:
            fields = line.split('\t')
            if len(fields) < len(header):
                fields += ['']*(len(header)-len(fields)) # trailing empty cells
            row = dict(zip(header, fields))
            state_name = row['state_name'].strip()
            if state_name in ('','None'):
                raise ValueError(f"{match_file}: state_name is required, but is empty in: {line}")
            state = {'state_name':state_name}
            for column in directories:
                state[column] = resolve_files(row[column], column, state_name)
            if not state['methylation_files']:
                raise ValueError(f"{match_file}, {state_name}: methylation_files is required.")
            if len({isinstance(entry, dict) for entry in state['methylation_files']}) > 1:
                raise ValueError(f"{match_file}, {state_name}: methylation_files mixes 'methyl|cover' pairs and plain files; use one kind per row.")
            if not state['atac_files'] and not state['cage_files']:
                raise ValueError(f"{match_file}, {state_name}: at least one of atac_files and cage_files is required.")
            for modality in ('atac','cage'):
                for parameter in ('scale','clip'):
                    column = f'{modality}_{parameter}'
                    if state[f'{modality}_files']:
                        try:
                            state[column] = float(row[column])
                        except ValueError:
                            raise ValueError(f"{match_file}, {state_name}: {column} must be a number when {modality}_files is given, got '{row[column]}'.") from None
                    else:
                        state[column] = None
            states.append(state)
        if not states:
            raise ValueError(f"{match_file} contains no conditioning states.")
        names = [state['state_name'] for state in states]
        if len(set(names)) != len(names):
            raise ValueError(f"{match_file} has duplicate state_name values: {sorted(name for name in set(names) if names.count(name)>1)}.")
        return states

    def process_batch(
        self,
        indices_list,
        sample_list,
        dataset_writer,
        lock,
    ):
        sample_specifier_list = [f"{sample['source']}:{sample['start']}-{sample['end']}|tasks{list(range(self.num_tracks))}" 
                                         for sample in sample_list]
        onehot_dna_list = [np.zeros((sample['end']-sample['start'],4)) for sample in sample_list]
        methylation_info_list = [np.zeros((sample['end']-sample['start'],3*self.cell_types)) for sample in sample_list]
        label_list = [np.zeros((self.label_num_bins,self.num_tracks),dtype=bool if self.binarize_labels else float) for _ in sample_list]
        mask_list = [np.full((self.label_num_bins,self.num_tracks),False) for _ in sample_list]
        
        for label_idx,label_specifier_dict in enumerate(self.labels_specifier_list):
            # Load and parse out sequences (returned as dict with sequences per sample)
            sequence_list = label_specifier_dict['sequence_handler'].load_sequence_batch(sample_list)
            gc_content_list = [self.seq_to_gc_content(sequence) for sequence in sequence_list]

            # We assume that all samples actually have the same DNA sequence for this IO handler
            if label_idx==0:
                dna_encodings_list = [one_hot_encode_dna(dna_strand=sequence) for sequence in sequence_list]
                for idx,sample_dna_encoding in enumerate(dna_encodings_list):
                    onehot_dna_list[idx] = sample_dna_encoding[:,0:4]
                    
            # Load and parse out cpgs (returned as dict with meth fraction,valid CG sites per sample)
            methylation_fractions_list,valid_cpgs_list = label_specifier_dict['cpg_handler'].load_cpg_batch(sample_list,sequence_list=sequence_list)
            for idx,sample_valid_cpg_encoding in enumerate(valid_cpgs_list):
                methylation_info_list[idx][:,3*label_specifier_dict['celltype_index']+2] = sample_valid_cpg_encoding

            cpg_encodings_list = [
                one_hot_encode_dna(dna_strand=sequence,cpg_methylation=cpg) 
                for sequence,cpg in zip(
                    sequence_list,
                    methylation_fractions_list
                )
            ]
            for idx,sample_cpg_encodings in enumerate(cpg_encodings_list):
                methylation_info_list[idx][:,3*label_specifier_dict['celltype_index']:3*(label_specifier_dict['celltype_index']+1)-1] = sample_cpg_encodings[:,4:6]

            for channel,label_handler in zip(
                label_specifier_dict['indices'],
                label_specifier_dict['label_handlers'],
            ):
                # load up the label columns for the specified channel
                label_columns_list = label_handler.load_labels_batch(
                    sample_list,
                    gc_content_list
                )
                # Process label arrays to account for the masked multitask structure
                for label_array,label_column in zip(label_list,label_columns_list):
                    label_array[:,channel]=label_column    
                # Generate corresponding masks
                for mask_array in mask_list:
                    mask_array[:,channel] = True

        # print([np.sum(onehot,axis=0) for onehot in onehot_dna_list])
        # print([np.sum(info,axis=0) for info in methylation_info_list])
        # print([np.sum(label,axis=00) for label in label_list])
        # print([np.sum(mask,axis=0) for mask in mask_list])
        
        with lock: # we need the lock so allow parallel threads to all write to the same output file
            dataset_writer.write_chunk(
                indices_list,
                sample_specifier_list,
                onehot_dna_list,
                methylation_info_list,
                label_list,
                mask_list,
            )

@gin.register
@gin.configurable
class PhasedFiberRNA(MultimethylMultitaskIOHandler):
    """
    This IOHandler maps from (optionally phased) CpG methylation to (optionally phased) Fiber-seq and
    RNA-seq tracks for one or more cell lines.

    Phasing is handled along the variants axis of the dataset, which is of shape
    (num_samples, num_variants, num_tracks, length) for label tracks and
    (num_samples, num_variants, num_cell_lines, 3, length) for methylation. Unphased data is
    num_phases = 1. The sequence is shared by all cell lines, so sequence_files_by_phase has one
    file per phase.

    Cell lines are defined in a tab-separated cell_lines_tsv with a header row and columns:
        state_name           human-readable name of the conditioning state (a cell line such as 'HepG2', a
                             primary cell type, or any other sample or condition); must be unique. It is
                             recorded in the 'state_name' column of the dataset's io_mappings so that tasks can
                             be identified by name, which the file names alone do not reliably do. It is a label
                             only, and unlike the integer 'cell_type' io_mappings column (the index of the
                             conditioning state) it has no effect on how the data is arranged.
        methylation_files    CpG methylation file per phase, phases separated by ';'
        fiberseq_files       Fiber-seq bigwig per phase, phases separated by ';'; None to omit the task
        fiberseq_depth_files with fiberseq_handler_cls=DepthCorrectedBigWigLabelHandler only: the depth
                             bigwigs per phase, phases separated by ';' and files within a phase by ','
        rna_files            RNA bedgz per phase, phases separated by ';'; None to omit the task
        rna_depth_files      with rna_depth_correction=True only: the DNA depth bigwigs used to correct the RNA of
                             each phase for copy number, in the same format as fiberseq_depth_files (phases
                             separated by ';' and files within a phase by ','); normally the same files as
                             fiberseq_depth_files. Like the Fiber-seq correction, it is per phase: phase i of the
                             RNA is corrected by phase i of the depth, so that copy number changes specific to a
                             haplotype are corrected too, and the RNA and depth files of a phase must be the same
                             haplotype. See MultiBedGzLabelHandler for the correction itself.
        unphased_rna_file    unphased RNA bedgz used for normalize_phased_to_unphased_counts; None if no RNA
        unphased_rna_depth_files
                             with rna_depth_correction=True and normalize_phased_to_unphased_counts=True only: the
                             depth bigwigs of all reads of the cell line (one group of files separated by ',',
                             no phases), which correct the unphased RNA that the phased RNA is rescaled to. Use
                             the depth of all reads, not the sum of the phased depths: the latter only counts the
                             reads that could be phased, which varies across the genome and is nearly none for a
                             haploid cell line.
        unphased_fiberseq_file
                             with min_phased_fraction only: the Fiber-seq signal (e.g. the all-reads accessible-read
                             counts bigwig) of all reads of the cell line, a single file without phases, which the
                             phased fraction of the Fiber-seq reads is relative to; None if no Fiber-seq.
        vcf_file             optional column, used only with apply_variants=True: the phased, tabix-indexed VCF of
                             the cell line, whose SNVs are applied to the reference sequence of each phase
        vcf_sample           optional column: the VCF sample to take genotypes from; the first sample if omitted
    The optional columns may be left out of the file or placed after the required ones, in either order.
    'None' or an empty cell means not provided. Blank lines and lines starting with '#' are skipped.
    Every cell line gets a methylation state, and a Fiber-seq and/or RNA track unless omitted; an omitted
    task has no track at all (rather than a masked one). Tracks are ordered by cell line, Fiber-seq then RNA.

    rna_depth_correction (default False) corrects the RNA for copy number, so that the copy number of a cell line
    (including aneuploidy, and changes specific to one haplotype) is not carried in its RNA labels. Unlike the
    Fiber-seq depth correction it is selected by this flag, not by a handler class, and it requires
    MultiBedGzLabelHandler as the rna_handler_cls. The RNA of each phase is corrected by the depth of that phase
    (rna_depth_files). With normalize_phased_to_unphased_counts=True, the phased RNA is then rescaled bin by bin so
    that the phases average to the unphased RNA, which is corrected by the depth of all reads
    (unphased_rna_depth_files): the label of a phase is the unphased RNA times that phase's share of the phases'
    counts, times the number of phases. So the level comes from the depth of all reads, and the split between the
    phases from the per-phase corrected counts. A factor common to all phases, such as the fraction of reads that
    could be phased, cancels in the split. With the flag off, the depth files are ignored.

    Scale of the phased RNA labels: with normalize_phased_to_unphased_counts=True each phase's RNA is on the scale
    of the unphased RNA (counts per billion of the library, as if every copy behaved like that phase), not a share
    of it. For two phases that behave alike the labels of both equal the unphased label; where one phase has all
    the reads its label is twice the unphased label. A phase's track therefore sums to about the same library size
    as the unphased track, and one task can be trained on phased and unphased data of the same cells. Fiber-seq
    labels, which are per-molecule rates, are on this scale without any rescaling. A cell line given as
    unphased//unphased (a haploid line) has labels equal to its unphased labels.

    Selecting cell lines: state_names (default None, all rows) keeps only the rows with those state_names, in the
    order of the file, so that one TSV serves the whole set of lines and any subset of it. A name not in the file is
    an error.

    Variant sequences (inference only): the sequence is shared by all cell lines, which is right for training on the
    reference genome. With apply_variants=True each phase's sequence is instead the reference with the SNVs of the
    selected cell line's vcf_file applied, phase i taking haplotype i+1 (see readers._load_vcf_fasta_sequence), with
    no haplotype fasta on disk. The labels are unchanged, and the methylation channels still come from the methylation
    files (the sequence only gates them by base). Since the sequence of a dataset is shared by its cell lines, this
    requires exactly one selected cell line and two phases.

    Masking poorly phased loci: with min_phased_fraction (default None, no masking) the bins where fewer than that
    fraction of the reads could be phased are masked, separately for each task (the Fiber-seq of a cell line, its
    RNA), in every phase, so the loss and the validation metrics leave them out. Where reads cannot be phased they
    are missing from the phased tracks but not from the unphased ones, so the phased labels of such a bin are too low
    (zero where no read at all could be phased). The fraction phased of a bin is the reads of all phases together
    over the reads of the unphased file, capped at 1: for the RNA the raw counts of the bed files
    (rna_files, unphased_rna_file), for the Fiber-seq the signal of the label bigwigs (fiberseq_files,
    unphased_fiberseq_file), each bin by itself. The depth files of the copy number correction play no part. A bin
    with no reads in the unphased file is not masked, and neither is any bin of a cell line whose phases are its
    unphased file (a haploid line). The labels at masked bins are kept as computed.

    Masking thinly covered loci: with min_phase_depth (default None, no masking) a bin is masked where the depth of
    any phase is below it, since a depth-corrected value from very few reads is mostly noise, and can be large (one
    accessible read out of one). The depth of a phase is the mean over the bin of the per-base sum of the depth files
    listed for that phase: fiberseq_depth_files for the Fiber-seq (which go with DepthCorrectedBigWigLabelHandler),
    rna_depth_files for the RNA (needed here whether or not rna_depth_correction is set). Like the phasing mask it applies to every phase, for its
    task only, and the labels are kept as computed. With a single (unphased) phase it is a minimum on the depth of all
    reads. A bin without any depth, or off the end of a contig, is masked. The two masks add up.
    """
    TSV_COLUMNS = ['state_name','methylation_files','fiberseq_files','fiberseq_depth_files','rna_files','rna_depth_files','unphased_rna_file','unphased_rna_depth_files','unphased_fiberseq_file']
    OPTIONAL_TSV_COLUMNS = ['vcf_file','vcf_sample']

    def __init__(
            self,
            sequence_files_by_phase,
            cell_lines_tsv,
            label_bin_size,
            label_num_bins,
            rna_handler_cls = BamCovLabelHandler,
            kwargs_by_data_type: dict = {
                'methylation': {'binarize':False,'threshold':None, 'extend_cpg_sites':True,'cpg_values_rescale':0.01},
                'fiberseq': {'normalize_counts_per':1e9,'scale':2, 'clip':32},
                'rna': {'normalize_counts_per':1e9,'scale':128, 'clip':384},
            },
            max_chunks_in_mem: int=1000,
            normalize_phased_to_unphased_counts: bool=False,
            phase_normalization_pseudocount: float=0.1,
            normalize_label_counts: bool=False,
            fiberseq_handler_cls = MultiBigWigLabelHandler,
            rna_depth_correction: bool=False,
            min_phased_fraction: float=None,
            state_names: list=None,
            apply_variants: bool=False,
            min_phase_depth: float=None,
    ):
        if min_phase_depth is not None and not min_phase_depth > 0:
            raise ValueError(f"min_phase_depth must be positive or None, got {min_phase_depth}.")
        self.min_phase_depth = min_phase_depth
        if min_phased_fraction is not None and not 0 < min_phased_fraction <= 1:
            raise ValueError(f"min_phased_fraction must be in (0, 1] or None, got {min_phased_fraction}.")
        self.min_phased_fraction = min_phased_fraction
        self.max_chunks_in_mem = max_chunks_in_mem
        self.label_num_bins = label_num_bins
        self.label_bin_size = label_bin_size
        self.normalize_phased_to_unphased_counts = normalize_phased_to_unphased_counts
        self.phase_normalization_pseudocount = phase_normalization_pseudocount

        self.num_phases = len(sequence_files_by_phase)
        cell_lines = self._parse_cell_lines_tsv(cell_lines_tsv, self.num_phases)
        if state_names is not None:
            state_names = [state_names] if isinstance(state_names, str) else list(state_names)
            unknown = sorted(set(state_names) - {cell_line['state_name'] for cell_line in cell_lines})
            if unknown:
                raise ValueError(f"state_names {unknown} not in {cell_lines_tsv}, which has {[cell_line['state_name'] for cell_line in cell_lines]}.")
            cell_lines = [cell_line for cell_line in cell_lines if cell_line['state_name'] in state_names]
        self.state_names = [cell_line['state_name'] for cell_line in cell_lines]

        if self.normalize_phased_to_unphased_counts:
            phased_rna_kwargs = kwargs_by_data_type['rna'].copy()
            phased_rna_kwargs['normalize_counts_per'] = None
        else:
            phased_rna_kwargs = kwargs_by_data_type['rna']
        if apply_variants:
            if len(cell_lines) != 1:
                raise ValueError(f"apply_variants requires exactly one selected cell line (set state_names), since the sequence is shared by the cell lines of a dataset; got {self.state_names}.")
            if self.num_phases != 2:
                raise ValueError(f"apply_variants requires two phases (haplotypes 1 and 2), got {self.num_phases}.")
            vcf_file = cell_lines[0]['vcf_file']
            if vcf_file is None:
                raise ValueError(f"Cell line {self.state_names[0]}: apply_variants requires vcf_file in {cell_lines_tsv}.")
            sequence_specs = [
                {'fasta':sequence_file, 'vcf':vcf_file, 'haplotype':phase + 1,
                 **({'sample':cell_lines[0]['vcf_sample']} if cell_lines[0]['vcf_sample'] is not None else {})}
                for phase, sequence_file in enumerate(sequence_files_by_phase)
            ]
            genome_names = ','.join([f"{Path(fasta).name}+{Path(vcf_file).name}:hap{phase + 1}" for phase, fasta in enumerate(sequence_files_by_phase)])
        else:
            sequence_specs = list(sequence_files_by_phase)
            genome_names = ','.join([Path(fasta).name for fasta in sequence_files_by_phase])

        self.sequence_handlers = [
            SingleFastaHandler(ref_genome=sequence_spec)
            for sequence_spec in sequence_specs
        ]
        # Per cell line, per phase handlers. Tracks (Fiber-seq, RNA) are None if omitted for a cell line.
        self.cpg_handlers = []
        self.fiber_label_handlers = []
        self.rna_label_handlers = []
        self.unphased_rna_loaders = []
        self.unphased_fiberseq_loaders = []
        self.fiber_depth_loaders = []
        self.rna_depth_loaders = []
        self.io_mappings_list = []
        channel = 0
        for cell_type, cell_line in enumerate(cell_lines):
            methylation_files = cell_line['methylation_files']
            self.cpg_handlers.append([
                MultiFileCpGHandler(cpg_files = [cpg_file], **kwargs_by_data_type['methylation'])
                for cpg_file in methylation_files
            ])
            methylation_names = tuple(Path(methylation_file).name for methylation_file in methylation_files)

            fiberseq_files = cell_line['fiberseq_files']
            self.fiber_depth_loaders.append(
                self._phase_depth_loaders(cell_line, 'fiberseq', label_bin_size, cell_lines_tsv))
            self.rna_depth_loaders.append(
                self._phase_depth_loaders(cell_line, 'rna', label_bin_size, cell_lines_tsv))
            if fiberseq_files is not None:
                if cell_line['fiberseq_depth_files'] is None and issubclass(fiberseq_handler_cls, DepthCorrectedBigWigLabelHandler):
                    raise ValueError(f"Cell line {self.state_names[cell_type]}: {fiberseq_handler_cls.__name__} requires fiberseq_depth_files in {cell_lines_tsv}.")
                if cell_line['fiberseq_depth_files'] is not None:
                    # one depth group (e.g. acc, link, nuc files) per phase-specific fiber-seq bigwig
                    fiberseq_depth_kwargs = [{'depth_bigwig_files':[depth_files]} for depth_files in cell_line['fiberseq_depth_files']]
                else:
                    fiberseq_depth_kwargs = [{} for _ in fiberseq_files]
                self.fiber_label_handlers.append([
                    fiberseq_handler_cls(
                        bigwig_files = [bigwig_file],
                        label_bin_size=label_bin_size,
                        normalize_gc=False,
                        binarize=False,
                        threshold=None,
                        **depth_kwargs,
                        **kwargs_by_data_type['fiberseq'],
                    )
                    for bigwig_file,depth_kwargs in zip(fiberseq_files,fiberseq_depth_kwargs)
                ])
                if self.min_phased_fraction is not None and cell_line['unphased_fiberseq_file'] is None:
                    raise ValueError(f"Cell line {self.state_names[cell_type]}: min_phased_fraction requires unphased_fiberseq_file in {cell_lines_tsv}.")
                # only the read counts of this file are used, to find the fraction of the reads that are phased
                self.unphased_fiberseq_loaders.append(
                    MultiBigWigLabelHandler(bigwig_files=[cell_line['unphased_fiberseq_file']], label_bin_size=label_bin_size)
                    if self.min_phased_fraction is not None else None
                )
                self.io_mappings_list.append({
                    'channel':channel,
                    'cell_type':cell_type,
                    'state_name':self.state_names[cell_type],
                    'data_type':'Fiber-seq',
                    'genome':genome_names,
                    'methylation_files':methylation_names,
                    'label_files':tuple(Path(fiberseq_file).name for fiberseq_file in fiberseq_files),
                })
                channel += 1
            else:
                self.fiber_label_handlers.append(None)
                self.unphased_fiberseq_loaders.append(None)

            rna_files = cell_line['rna_files']
            if rna_files is not None:
                phased_depth_kwargs = [{} for _ in rna_files]
                unphased_depth_kwargs = {}
                if rna_depth_correction:
                    if cell_line['rna_depth_files'] is None:
                        raise ValueError(f"Cell line {self.state_names[cell_type]}: rna_depth_correction requires rna_depth_files in {cell_lines_tsv}.")
                    if not issubclass(rna_handler_cls, MultiBedGzLabelHandler):
                        raise ValueError(f"rna_depth_correction is only supported by MultiBedGzLabelHandler, not {rna_handler_cls.__name__}.")
                    # each phase is corrected by its own depth, like the Fiber-seq
                    phased_depth_kwargs = [{'depth_bigwig_files':phase_files} for phase_files in cell_line['rna_depth_files']]
                    if self.normalize_phased_to_unphased_counts:
                        # the phased RNA is rescaled to add up to the unphased RNA, so that must be corrected too, using the depth of all reads
                        if cell_line['unphased_rna_depth_files'] is None:
                            raise ValueError(f"Cell line {self.state_names[cell_type]}: rna_depth_correction with normalize_phased_to_unphased_counts requires unphased_rna_depth_files in {cell_lines_tsv}.")
                        unphased_depth_kwargs = {'depth_bigwig_files':cell_line['unphased_rna_depth_files']}
                self.rna_label_handlers.append([
                    rna_handler_cls(
                        [rna_file],
                        label_bin_size = label_bin_size,
                        **phased_rna_kwargs,
                        **depth_kwargs,
                    )
                    for rna_file,depth_kwargs in zip(rna_files,phased_depth_kwargs)
                ])
                if self.min_phased_fraction is not None and cell_line['unphased_rna_file'] is None:
                    raise ValueError(f"Cell line {self.state_names[cell_type]}: min_phased_fraction requires unphased_rna_file in {cell_lines_tsv}.")
                # the unphased RNA is the target that the phased RNA is rescaled to, and/or the reads that the phased fraction is relative to
                unphased_rna_kwargs = kwargs_by_data_type['rna'] if self.normalize_phased_to_unphased_counts else {**kwargs_by_data_type['rna'], 'normalize_counts_per':None}
                self.unphased_rna_loaders.append(
                    rna_handler_cls(
                        [cell_line['unphased_rna_file']],
                        label_bin_size = label_bin_size,
                        **unphased_rna_kwargs,
                        **unphased_depth_kwargs,
                    ) if (self.normalize_phased_to_unphased_counts or self.min_phased_fraction is not None) else None
                )
                self.io_mappings_list.append({
                    'channel':channel,
                    'cell_type':cell_type,
                    'state_name':self.state_names[cell_type],
                    'data_type':'RNA-seq',
                    'genome':genome_names,
                    'methylation_files':methylation_names,
                    'label_files':tuple(Path(rna_file).name for rna_file in rna_files),
                })
                channel += 1
            else:
                self.rna_label_handlers.append(None)
                self.unphased_rna_loaders.append(None)
        self.num_cell_lines = len(cell_lines)
        self.num_tracks = channel
        if self.num_tracks == 0:
            raise ValueError(f"{cell_lines_tsv} defines no Fiber-seq or RNA tasks.")

    def _phase_depth_loaders(self, cell_line, data_type, label_bin_size, cell_lines_tsv):
        """
        For min_phase_depth, one loader per phase of the depth files of a cell line's track, or None if there is no
        such track or no masking.
        """
        if self.min_phase_depth is None or cell_line[f'{data_type}_files'] is None:
            return None
        depth_files = cell_line[f'{data_type}_depth_files']
        if depth_files is None:
            raise ValueError(f"Cell line {cell_line['state_name']}: min_phase_depth requires {data_type}_depth_files in {cell_lines_tsv}.")
        return [MultiBigWigLabelHandler(bigwig_files=phase_files, label_bin_size=label_bin_size) for phase_files in depth_files]

    @classmethod
    def _parse_cell_lines_tsv(cls, cell_lines_tsv, num_phases):
        """Parse and validate the cell lines TSV into a list of dicts of per-phase file lists (or None)."""
        def split_field(value, cell_line, column, per_phase_sep=';'):
            value = value.strip()
            if value in ('','None'):
                return None
            return [phase_value.strip() for phase_value in value.split(per_phase_sep)]
        cell_lines = []
        with open(cell_lines_tsv) as f:
            lines = [line.rstrip('\n') for line in f if line.strip() and not line.startswith('#')]
        header = lines[0].split('\t')
        optional_header = header[len(cls.TSV_COLUMNS):]
        if header[:len(cls.TSV_COLUMNS)] != cls.TSV_COLUMNS or len(set(optional_header)) != len(optional_header) or not set(optional_header) <= set(cls.OPTIONAL_TSV_COLUMNS):
            raise ValueError(f"{cell_lines_tsv} header must be {cls.TSV_COLUMNS}, optionally followed by {cls.OPTIONAL_TSV_COLUMNS}, got {header}.")
        for line in lines[1:]:
            fields = line.split('\t')
            if len(fields) != len(header):
                raise ValueError(f"{cell_lines_tsv}: expected {len(header)} tab-separated fields, got {len(fields)} in: {line}")
            row = dict(zip(header, fields))
            name = row['state_name'].strip()
            if name in ('','None'):
                raise ValueError(f"{cell_lines_tsv}: state_name is required, but is empty in: {line}")
            cell_line = {'state_name':name}
            for column in cls.OPTIONAL_TSV_COLUMNS:
                value = row.get(column, 'None').strip()
                cell_line[column] = None if value in ('','None') else value
            for column in ('methylation_files','fiberseq_files','rna_files'):
                cell_line[column] = split_field(row[column], name, column)
            depth_files = split_field(row['fiberseq_depth_files'], name, 'fiberseq_depth_files')
            cell_line['fiberseq_depth_files'] = None if depth_files is None else [
                [depth_file.strip() for depth_file in phase_files.split(',')] for phase_files in depth_files
            ]
            rna_depth_files = split_field(row['rna_depth_files'], name, 'rna_depth_files')
            cell_line['rna_depth_files'] = None if rna_depth_files is None else [
                [depth_file.strip() for depth_file in phase_files.split(',')] for phase_files in rna_depth_files
            ]
            unphased = row['unphased_rna_file'].strip()
            cell_line['unphased_rna_file'] = None if unphased in ('','None') else unphased
            unphased_depth = row['unphased_rna_depth_files'].strip()
            if ';' in unphased_depth:
                raise ValueError(f"Cell line {name}: unphased_rna_depth_files is a single group of files separated by ',', without phases, but contains ';'.")
            cell_line['unphased_rna_depth_files'] = None if unphased_depth in ('','None') else [depth_file.strip() for depth_file in unphased_depth.split(',')]

            unphased_fiberseq = row['unphased_fiberseq_file'].strip()
            if ';' in unphased_fiberseq or ',' in unphased_fiberseq:
                raise ValueError(f"Cell line {name}: unphased_fiberseq_file is a single file, without phases, but contains ';' or ','.")
            cell_line['unphased_fiberseq_file'] = None if unphased_fiberseq in ('','None') else unphased_fiberseq

            if cell_line['methylation_files'] is None:
                raise ValueError(f"Cell line {name}: methylation_files is required.")
            for column in ('methylation_files','fiberseq_files','fiberseq_depth_files','rna_files','rna_depth_files'):
                if cell_line[column] is not None and len(cell_line[column]) != num_phases:
                    raise ValueError(
                        f"Cell line {name}: {column} has {len(cell_line[column])} phase(s) but "
                        f"sequence_files_by_phase has {num_phases}. Provide one entry per phase, separated by ';'."
                    )
            if cell_line['fiberseq_depth_files'] is not None and cell_line['fiberseq_files'] is None:
                raise ValueError(f"Cell line {name}: fiberseq_depth_files provided without fiberseq_files.")
            if cell_line['rna_depth_files'] is not None and cell_line['rna_files'] is None:
                raise ValueError(f"Cell line {name}: rna_depth_files provided without rna_files.")
            if cell_line['fiberseq_files'] is None and cell_line['unphased_fiberseq_file'] is not None:
                raise ValueError(f"Cell line {name}: unphased_fiberseq_file provided without fiberseq_files.")
            if cell_line['rna_files'] is None and cell_line['unphased_rna_file'] is not None:
                raise ValueError(f"Cell line {name}: unphased_rna_file provided without rna_files.")
            if cell_line['unphased_rna_depth_files'] is not None and cell_line['unphased_rna_file'] is None:
                raise ValueError(f"Cell line {name}: unphased_rna_depth_files provided without unphased_rna_file.")
            cell_lines.append(cell_line)
        if not cell_lines:
            raise ValueError(f"{cell_lines_tsv} contains no cell lines.")
        names = [cell_line['state_name'] for cell_line in cell_lines]
        if len(set(names)) != len(names):
            raise ValueError(f"{cell_lines_tsv} has duplicate state_name values.")
        return cell_lines

    def _poorly_phased_bins(self, phase_handlers, unphased_handler, sample_list):
        """
        For one task, the bins where too few of the reads are phased: a (number of samples, label_num_bins) boolean
        array, or None if min_phased_fraction is None.

        The fraction phased of a bin is the reads of all the phases together over the reads of the unphased file, both
        raw read counts of the bin itself, capped at 1 (a cell line whose phases are its unphased file, a haploid
        line, has all of its reads phased). A bin is poorly phased if that is below min_phased_fraction. A bin with no
        reads at all is not: there is nothing to be wrongly attributed.
        """
        if self.min_phased_fraction is None:
            return None
        phased_reads = sum(np.array(handler.load_read_counts_batch(sample_list)) for handler in phase_handlers)
        all_reads = np.array(unphased_handler.load_read_counts_batch(sample_list))
        return (all_reads > 0) & (np.minimum(phased_reads, all_reads) < self.min_phased_fraction * all_reads)

    def _thin_bins(self, depth_loaders, sample_list):
        """
        For one task, the bins where the depth of any phase is below min_phase_depth: a (number of samples,
        label_num_bins) boolean array, or None if there is no masking.
        """
        if depth_loaders is None:
            return None
        # the loader gives the mean over its files of the sum over the bin; the depth is the sum of the files, per base
        depths = [
            np.array(loader.load_read_counts_batch(sample_list)) * len(loader.bigwig_files) / loader.label_bin_size
            for loader in depth_loaders
        ]
        return np.min(depths, axis=0) < self.min_phase_depth

    def process_batch(
        self,
        indices_list,
        sample_list,
        dataset_writer,
        lock,
    ):
        num_samples = len(sample_list)
        # methylation_phases_list[phase][cell_line][sample] -> (length, 3)
        onehot_dna_phases_list = []
        methylation_phases_list = []
        for phase in range(self.num_phases):
            sequence_list = self.sequence_handlers[phase].load_sequence_batch(sample_list)
            onehot_dna_phases_list.append([one_hot_encode_dna(dna_strand=sequence)[:,0:4] for sequence in sequence_list])
            methylation_cell_lines_list = []
            for cell_line_idx in range(self.num_cell_lines):
                methylation_fractions_list,valid_cpgs_list = self.cpg_handlers[cell_line_idx][phase].load_cpg_batch(sample_list)
                methylation_cell_lines_list.append([
                    one_hot_encode_dna(
                        dna_strand=sequence,
                        cpg_methylation=cpg,
                        valid_cpgs=valid_cpgs)[:,4:]
                    for sequence,cpg,valid_cpgs in zip(sequence_list,methylation_fractions_list,valid_cpgs_list)
                ])
            methylation_phases_list.append(methylation_cell_lines_list)

        sample_specifier_list = [
            f"{sample['source']}:{sample['start']}-{sample['end']}|all_tasks" 
            for sample in sample_list 
        ]

        onehot_dna_list = [
            np.stack([onehot_dna_phases_list[phase][sample_idx] for phase in range(self.num_phases)])
            for sample_idx in range(num_samples)
        ]
        # (num_phases, length, num_cell_lines, 3)
        methylation_info_list = [
            np.stack([
                np.stack([methylation_phases_list[phase][cell_line_idx][sample_idx] for cell_line_idx in range(self.num_cell_lines)], axis=1)
                for phase in range(self.num_phases)
            ])
            for sample_idx in range(num_samples)
        ]

        # tracks_list[track] -> list over samples of (num_phases, label_num_bins), in channel order
        tracks_list = []
        # masked_bins_list: (track, (num_samples, label_num_bins) boolean array of bins to mask for that track, or None)
        masked_bins_list = []
        for cell_line_idx in range(self.num_cell_lines):
            if self.fiber_label_handlers[cell_line_idx] is not None:
                fiber_phases_list = [handler.load_labels_batch(sample_list) for handler in self.fiber_label_handlers[cell_line_idx]]
                tracks_list.append([
                    np.stack([fiber_phases_list[phase][sample_idx] for phase in range(self.num_phases)])
                    for sample_idx in range(num_samples)
                ])
                track = len(tracks_list) - 1
                masked_bins_list.append((track, self._poorly_phased_bins(
                    self.fiber_label_handlers[cell_line_idx], self.unphased_fiberseq_loaders[cell_line_idx], sample_list)))
                masked_bins_list.append((track, self._thin_bins(self.fiber_depth_loaders[cell_line_idx], sample_list)))
            if self.rna_label_handlers[cell_line_idx] is not None:
                rna_phases_list = [handler.load_labels_batch(sample_list) for handler in self.rna_label_handlers[cell_line_idx]]
                rna_list = [
                    np.stack([rna_phases_list[phase][sample_idx] for phase in range(self.num_phases)])
                    for sample_idx in range(num_samples)
                ]
                if self.normalize_phased_to_unphased_counts:
                    unphased_rna_counts = np.array(self.unphased_rna_loaders[cell_line_idx].load_labels_batch(sample_list))
                    phased_counts = np.array(rna_list)
                    phased_sum = phased_counts.sum(axis=1)
                    # the phases average to the unphased counts, so each phase is on the scale of the unphased counts
                    scaling_factor = unphased_rna_counts * self.num_phases / (phased_sum + self.phase_normalization_pseudocount)
                    normalized_phased_counts = phased_counts * scaling_factor[:, np.newaxis, :]
                    rna_list = [normalized_phased_counts[i] for i in range(num_samples)]
                tracks_list.append(rna_list)
                track = len(tracks_list) - 1
                masked_bins_list.append((track, self._poorly_phased_bins(
                    self.rna_label_handlers[cell_line_idx], self.unphased_rna_loaders[cell_line_idx], sample_list)))
                masked_bins_list.append((track, self._thin_bins(self.rna_depth_loaders[cell_line_idx], sample_list)))

        label_list = [
            np.stack([track[sample_idx] for track in tracks_list], axis=-1)
            for sample_idx in range(num_samples)
        ]
        # masks are (num_phases, label_num_bins, num_tracks); a poorly phased or thin bin is masked in every phase, for its task only
        mask_list = [np.ones_like(labels,dtype=bool) for labels in label_list]
        for track, masked_bins in masked_bins_list:
            if masked_bins is not None:
                for sample_idx in range(num_samples):
                    mask_list[sample_idx][:, masked_bins[sample_idx], track] = False

        with lock: # we need the lock so allow parallel threads to all write to the same output file
            dataset_writer.write_chunk(
                indices_list,
                sample_specifier_list,
                onehot_dna_list,
                methylation_info_list,
                label_list,
                mask_list,
            )   

@gin.register
@gin.configurable
class MultiFastaSequenceOnly(MultimethylMultitaskIOHandler):
    def __init__(self,num_tracks=1):
        self.num_tracks = num_tracks
        self.multi_fasta_handler = MultiFastaHandler()
        self.io_mappings_list = []
    def process_batch(
        self,
        indices_list,
        sample_list,
        dataset_writer,
        lock,
    ):    
        sequence_list = self.multi_fasta_handler.load_sequence_batch(sample_list)

        onehot_dna_list = [one_hot_encode_dna(dna_strand=sequence)[:,0:4] for sequence in sequence_list]

        sample_specifier_list = [
            f"{sample['source']}:{sample['start']}-{sample['end']}" 
            for sample in sample_list 
        ]

        with lock:
            dataset_writer.write_chunk(
                indices_list,
                sample_specifier_list,
                onehot_dna_list,
            )