from pathlib import Path
import warnings
import os

import numpy as np

def load_total_counts(
    file_path: str | Path | dict[str, str | Path],
    file_type: str | None = None,
):
    total_counts = 0
    if (isinstance(file_path, str) or isinstance(file_path, Path)):
        if (Path(file_path).suffix in [".bw",".bigwig"] or file_type == "bigwig"):
            import pyBigWig
            bw = pyBigWig.open(str(file_path))
            # Sum across all chromosomes
            for chrom, length in bw.chroms().items():
                stats = bw.stats(chrom, 0, length, type="sum", nBins=1,exact=True)
                if stats[0] is not None:
                    total_counts += stats[0]
            bw.close()
            return total_counts
        elif (Path(file_path).suffix in [".bam"] or file_type == "bam_coverage"):
            import pysam
            bam = pysam.AlignmentFile(str(file_path), "rb")
            self.chroms = dict(zip(bam.references, bam.lengths))
            total_reads += bam.mapped
            bam.close()
        elif file_type == "bedmethyl":
            raise ValueError("Total counts loading not supported for bedmethyl files, as the concept of total counts is not well-defined for methylation ratio tracks.")
        elif file_type == "bedcounts" or Path(file_path).name.endswith(".bed.gz"):
            import pysam
            tbx = pysam.TabixFile(str(file_path))
            for chrom in tbx.contigs:
                for row in tbx.fetch(chrom):
                    tabix_fields = row.split("\t")
                    counts = int(tabix_fields[4])
                    total_counts += counts
        else:
            raise NotImplementedError(f"File type for {file_path} not supported.")
    else:
        raise NotImplementedError(f"File type for {file_path} not supported.")    
    return total_counts

def load_sequence(
    file_path: str | Path | dict[str, str | Path],
    contig: str,
    start: int | None = None,
    end: int | None = None,
    file_type: str | None = None,
) -> str:
    if (isinstance(file_path, str) or isinstance(file_path, Path)):
        try:
            if (Path(file_path).suffix in [".fa", ".fasta", ".fna"] or file_type == "fasta"):
                return _load_fasta_sequence(file_path, contig, start, end)
            else:
                raise NotImplementedError(f"File type for {file_path} not supported.")
        except Exception as e:
            raise RuntimeError(f"Error in sequence loading for {contig}:{start}-{end} from {file_path}.") from e
    else:
        if ("fasta" in file_path and "vcf" in file_path) or file_type == "vcf_fasta":
            return _load_vcf_fasta_sequence(contig=contig, start=start, end=end, **file_path)
        elif ("fasta" in file_path and "chain" in file_path) or file_type == "chain_fasta":
            raise NotImplementedError("Chain + FASTA assembly liftover loading not implemented yet.")
        raise NotImplementedError(f"File type for {file_path} not supported.")

def load_track(
    file_path: str | Path | dict[str, str | Path],
    contig: str,
    start: int | None = None,
    end: int | None = None,
    file_type: str | None = None,
    negative_to_value: float | None = None,
    nan_to_zero: bool = False,
    bin_size: int = 1,
    **kwargs,
) -> np.ndarray:
    if isinstance(file_path, dict):
        if set(file_path) == {"methyl", "cover"}:
            return _load_bisulfite_track(file_path["methyl"], file_path["cover"], contig, start, end, negative_to_value, nan_to_zero, bin_size, sequence=kwargs.get("sequence"))
        raise NotImplementedError(f"A dict file_path must have exactly the keys 'methyl' and 'cover' (per-strand bisulfite bigwigs), got {sorted(file_path)}.")
    if (isinstance(file_path, str) or isinstance(file_path, Path)):
        if (Path(file_path).suffix in [".bw",".bigwig"] or file_type == "bigwig"):
            return _load_bigwig_track(file_path, contig, start, end, negative_to_value, nan_to_zero, bin_size)
        elif (Path(file_path).suffix in [".bam"] or file_type == "bam_coverage"):
            return _load_bam_coverage_track(file_path, contig, start, end, negative_to_value, nan_to_zero, bin_size)
        elif file_type == "bedcounts":
            return _load_bedcounts_track(file_path, contig, start, end, negative_to_value, nan_to_zero, bin_size)
        elif file_type == "bedmethyl":
            return _load_bedmethyl_track(file_path, contig, start, end, negative_to_value, nan_to_zero, bin_size, **kwargs)
        elif Path(file_path).name.endswith(".bed.gz"):
            return _load_bedcounts_track(file_path, contig, start, end, negative_to_value, nan_to_zero, bin_size)
        else:
            raise NotImplementedError(f"File type for {file_path} not supported.")
    else:
        raise NotImplementedError(f"File type for {file_path} not supported.")

def load_masked_track(
    file_path: str | Path | dict[str, str | Path],
    contig: str,
    start: int | None = None,
    end: int | None = None,
    file_type: str | None = None,
    negative_to_value: float | None = None,
    nan_to_zero: bool = False,
    bin_size: int = 1,
    **kwargs,
) -> np.ndarray:
    track = load_track(
        file_path=file_path, 
        contig=contig,
        start=start,
        end=end,
        file_type=file_type,
        negative_to_value=None,
        nan_to_zero=False,
        bin_size=bin_size,
        **kwargs,
    )
    valid_mask = ~np.isnan(track)
    if negative_to_value is not None:
        track[track < 0] = negative_to_value
    if nan_to_zero:
        track[np.isnan(track)] = 0
    return track, valid_mask

def _load_vcf_fasta_sequence(
    contig: str,
    start: int | None = None,
    end: int | None = None,
    *,
    fasta: str | Path,
    vcf: str | Path,
    haplotype: int,
    sample: str | None = None,
    pass_only: bool = True,
) -> str:
    """
    Reference sequence with one haplotype's single-nucleotide variants applied, built live from a FASTA and a VCF.

    Only SNVs are applied, so coordinates are identical to the reference and per-base labels stay aligned. This matches
    `bcftools consensus -H <haplotype> -i 'TYPE="snp"'` for phased genotypes, with these differences:
      * records whose FILTER is not PASS are ignored when pass_only (bcftools applies them unless filtered with -i)
      * heterozygous unphased genotypes are not applied, since their haplotype is unknown; homozygous alt is applied
      * at a multi-allelic site mixing SNP and indel alleles, the SNP is applied if the haplotype carries it
        (bcftools -i 'TYPE="snp"' leaves such a site as reference)
      * the sequence is returned upper-case
    Indels, SVs and symbolic alleles are never applied. Alleles whose REF disagrees with the FASTA are skipped.

    Args:
        fasta: indexed reference FASTA.
        vcf: tabix-indexed VCF (the index is looked up next to the file).
        haplotype: 1 or 2; takes GT[haplotype-1] of the sample.
        sample: sample to read genotypes from; the first sample in the VCF if None.
        pass_only: ignore records whose FILTER is not PASS.
    """
    import pysam
    if haplotype not in (1, 2):
        raise ValueError(f"haplotype must be 1 or 2, got {haplotype}.")
    reference = pysam.FastaFile(str(fasta))
    variants = pysam.VariantFile(str(vcf))
    try:
        if sample is None:
            sample = next(iter(variants.header.samples), None)
            if sample is None:
                raise ValueError(f"{vcf} has no samples to take genotypes from.")
        elif sample not in variants.header.samples:
            raise ValueError(f"Sample {sample} not in {vcf}.")
        if start is None or end is None:
            start, end = 0, reference.get_reference_length(contig)
        chrom_length = reference.get_reference_length(contig)
        start_pad = 0 - min(start, 0)
        end_pad = max(end, chrom_length) - chrom_length
        lo, hi = max(start, 0), min(end, chrom_length)
        bases = list(reference.fetch(contig, lo, hi).upper())
        for record in (variants.fetch(contig, lo, hi) if lo < hi else []):
            if pass_only and list(record.filter.keys()) != ["PASS"]:
                continue
            call = record.samples[sample]
            genotype = call["GT"]
            if genotype is None or len(genotype) != 2 or None in genotype:
                continue
            allele_index = genotype[haplotype - 1]
            if allele_index == 0:
                continue
            if genotype[0] != genotype[1] and not call.phased:
                continue
            alt = record.alleles[allele_index]
            if len(record.ref) != 1 or len(alt) != 1 or not alt.isalpha():
                continue
            position = record.start - lo
            if not 0 <= position < len(bases) or bases[position] != record.ref.upper():
                continue
            bases[position] = alt.upper()
    finally:
        reference.close()
        variants.close()
    return start_pad * "N" + "".join(bases) + end_pad * "N"

def _load_fasta_sequence(
    file_path: str | Path,
    contig: str,
    start: int | None = None,
    end: int | None = None,
) -> str:
    import pysam
    fasta = pysam.FastaFile(file_path)
    try:
        if start is not None and end is not None:
            start_pad = 0 - min(start,0)
            chrom_length = fasta.get_reference_length(contig)
            end_pad = max(end,chrom_length) - chrom_length
            sequence = start_pad*"N" + fasta.fetch(contig,max(start,0),min(end,chrom_length)) + end_pad*"N"
        else:
            sequence = fasta.fetch(contig)
    except Exception as e:
        raise RuntimeError(f"Error in fasta loading for {contig}:{start}-{end} from {file_path}.") from e
    finally:
        fasta.close()
    return sequence

def _load_bigwig_track(
    file_path: str | Path,
    contig: str,
    start: int | None,
    end: int | None,
    negative_to_value: float | None,
    nan_to_zero: bool,
    bin_size: int,
) -> np.ndarray:
    import pyBigWig
    bw = pyBigWig.open(str(file_path))
    contigs = bw.chroms()
    if start is not None and end is not None:
        start_pad = max(-start,0)
        end_pad = max(end,contigs[contig]) - contigs[contig]
    else:
        start = 0
        end = contigs[contig]
        start_pad = 0
        end_pad = 0
    try:
        track = np.array(
            start_pad*[np.nan]
            + bw.values(contig, max(start,0), min(end,contigs[contig]))
            + end_pad*[np.nan]
            )
    except Exception as e:
        raise RuntimeError(f"Error in bigwig loading for {contig}:{start}-{end} from {file_path}. Tried to load {max(start,0)}-{min(end,contigs[contig])} due to length of contig.") from e
    finally:
        bw.close()
    if negative_to_value is not None:
        track[track < 0] = negative_to_value
    if nan_to_zero:
        track[np.isnan(track)] = 0
    if bin_size > 1:
        return track.reshape(-1, bin_size).mean(axis=1)
    else:
        return track

def _load_bisulfite_track(
    methyl_path: str | Path,
    cover_path: str | Path,
    contig: str,
    start: int | None,
    end: int | None,
    negative_to_value: float | None,
    nan_to_zero: bool,
    bin_size: int,
    sequence: str | None = None,
) -> np.ndarray:
    """
    Strand-merged CpG methylation fraction (0-1, NaN where there is no coverage) from a pair of per-strand
    bisulfite bigwigs, e.g. the ChIP-Atlas bs/{methyl,cover} files, given the DNA sequence of the region.

    The pair has one 1 bp entry per covered strand of a CpG: the C (+ strand) and the G (- strand). 'cover' is the
    read coverage and 'methyl' the methylated fraction of it, with 0% methylation absent from 'methyl' (a
    position in 'cover' but not in 'methyl' is unmethylated). The two strands of each CpG in the sequence are
    merged by summing methylated reads and coverage, and the merged fraction is placed on both of its bases, as
    in strand-merged files. A CpG covered on one strand only gets that strand's fraction on both bases too, so
    every covered CpG is complete. Covered positions that are not on a CpG of the sequence are dropped, with a
    warning if there are many, since that points to a different genome than the one the files are aligned to.
    A CpG cut by the edge of the region is not completed.

    sequence : DNA string of exactly the region (start to end, N where it is off the contig).
    """
    if bin_size != 1:
        raise NotImplementedError("Bisulfite pair loading supports bin_size=1 only.")
    if sequence is None:
        raise ValueError("Per-strand bisulfite pairs need the DNA sequence of the region (sequence=...) to find their CpGs.")
    cover = _load_bigwig_track(cover_path, contig, start, end, None, False, 1)
    if len(sequence) != len(cover):
        raise ValueError(f"The sequence has length {len(sequence)} but the region {contig}:{start}-{end} has {len(cover)} bases.")
    fraction = _load_bigwig_track(methyl_path, contig, start, end, None, False, 1)
    covered = ~np.isnan(cover) & (cover > 0)
    reads = np.where(covered, cover, 0.0)
    methylated = np.where(covered, np.nan_to_num(fraction, nan=0.0) * reads, 0.0)  # in cover but not in methyl: 0%
    bases = np.frombuffer(sequence.upper().encode("ascii"), dtype="S1")
    c_of_cpg = np.flatnonzero((bases[:-1] == b"C") & (bases[1:] == b"G"))  # the C of each CpG; its G is the next base
    total_reads = reads[c_of_cpg] + reads[c_of_cpg + 1]
    total_methylated = methylated[c_of_cpg] + methylated[c_of_cpg + 1]
    covered_cpgs = total_reads > 0
    sites = c_of_cpg[covered_cpgs]
    track = np.full(len(cover), np.nan)
    track[sites] = track[sites + 1] = np.minimum(total_methylated[covered_cpgs] / total_reads[covered_cpgs], 1.0)
    dropped = int(covered.sum() - covered[c_of_cpg].sum() - covered[c_of_cpg + 1].sum())
    if dropped > 0.01 * covered.sum():
        warnings.warn(
            f"{dropped} of {int(covered.sum())} covered positions of {cover_path} in {contig}:{start}-{end} are not on a CpG of the "
            f"sequence. Are the files aligned to the same genome as the sequence?", UserWarning, stacklevel=2,
        )
    if negative_to_value is not None:
        track[track < 0] = negative_to_value
    if nan_to_zero:
        track[np.isnan(track)] = 0
    return track

def _load_bedcounts_track(
    file_path: str | Path,
    contig: str,
    start: int | None,
    end: int | None,
    negative_to_value: float | None,
    nan_to_zero: bool,
    bin_size: int,
) -> np.ndarray:
    import pysam
    if start is None or end is None:
        raise ValueError("Start and end must be provided for bedcounts track loading.")
    counts_vector = np.zeros(end-start)
    start_pad = 0 - min(start,0)
    tabix = pysam.TabixFile(str(file_path))
    try:
        for row in tabix.fetch(contig,max(start,0),end):
            tabix_fields = row.split("\t")
            genomic_coord = int(tabix_fields[1])
            counts = int(tabix_fields[4])
            counts_vector[genomic_coord-start]+=counts
    except Exception as e:
        raise RuntimeError(f"Error in bedcounts loading for {contig}:{start}-{end} from {file_path}.") from e
    finally:
        tabix.close()
    if negative_to_value is not None:
        # we should never hit this branch: no valid counts bed file should have negative counts
        counts_vector[counts_vector < 0] = negative_to_value
    if bin_size > 1:
        return counts_vector.reshape(-1, bin_size).mean(axis=1)
    else:
        return counts_vector

def _load_bedmethyl_track(
    file_path: str | Path,
    contig: str,
    start: int | None,
    end: int | None,
    negative_to_value: float | None,
    nan_to_zero: bool,
    bin_size: int,
    motif: str = "CG,0",
) -> np.ndarray:
    from dimelo import load_processed
    if start is None or end is None:
        raise ValueError("Start and end must be provided for bedmethyl track loading.")
    start_pad = 0 - min(start,0)
    try:
        modified_base_counts,valid_base_counts = load_processed.pileup_vectors_from_bedmethyl(
            bedmethyl_file=file_path,
            motif=motif,
            regions=f'{contig}:{max(start,0)}-{end}',
            cores=1,
            quiet=True,
        )
    except Exception as e:
        raise RuntimeError(f"Error in bedmethyl loading for {contig}:{start}-{end} from {file_path}.") from e
    modified_base_counts_binned = modified_base_counts.reshape(-1,bin_size).sum(axis=1)
    valid_base_counts_binned = valid_base_counts.reshape(-1,bin_size).sum(axis=1)

    nans_everywhere = np.full_like(
        modified_base_counts_binned, np.nan, dtype=float
    )
    mod_ratios = np.array(
        start_pad*[np.nan] + list(
            np.divide(
                modified_base_counts_binned,
                valid_base_counts_binned,
                out=nans_everywhere,
                where=valid_base_counts_binned != 0,
            )
        )
    )
    # Mod ratios are always [0,1] or NaN, so negative_to_value is not applicable
    if nan_to_zero:
        mod_ratios[np.isnan(mod_ratios)] = 0
    return mod_ratios

def _load_bam_coverage_track(
    file_path: str | Path,
    contig: str,
    start: int | None,
    end: int | None,
    negative_to_value: float | None,
    nan_to_zero: bool,
    bin_size: int,   
) -> np.ndarray:
    import pysam
    bam = pysam.AlignmentFile(file_path, "rb")
    contig_length = bam.get_reference_length(contig)
    if start is None:
        start = 0
    if end is None:
        end = contig_length
    start_pad = max(-start,0)
    end_pad = max(end,contig_length) - contig_length
    try:
        coverage_vector = np.array(
            start_pad*[0]
            + [sum(x) for x in zip(*(bam.count_coverage(contig,max(start,0),min(end,contig_length))))]
            + end_pad*[0]
        )
    except Exception as e:
        raise RuntimeError(f"Error in coverage loading for {contig}:{start}-{end} from {file_path}. contig length {contig_length}") from e
    finally:
        bam.close()
    # Coverage is always >=0, so negative_to_value and nan_to_zero are not applicable. No .bam file that pysam can open could give such values.
    if bin_size > 1:
        coverage_vector = coverage_vector.reshape(-1, bin_size).mean(axis=1)
    return coverage_vector

