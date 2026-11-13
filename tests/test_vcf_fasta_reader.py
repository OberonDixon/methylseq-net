import os
import shutil
import subprocess
from pathlib import Path

import pysam
import pytest

from methylseqnet.builders import SingleFastaHandler
from methylseqnet.readers import load_sequence

REF_GENOME = '/clusterfs/nilah/oberon/genomes/hg38.fa'
NA12878_DIR = Path('/clusterfs/nilah/oberon/datasets/na12878')
CONTIG = 'chr1'
CONTIG_LENGTH = 60
REFERENCE = 'ACGT' * 15  # 60 bp; position i is 'ACGT'[i % 4]

HEADER = """##fileformat=VCFv4.2
##FILTER=<ID=PASS,Description="All filters passed">
##FILTER=<ID=RefCall,Description="Reference call">
##contig=<ID=chr1,length=60>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
"""

# (1-based pos, ref, alt, filter, S1 genotype, S2 genotype). Reference base at 1-based pos p is REFERENCE[p-1].
RECORDS = [
    (2, 'C', 'T', 'PASS', '1|0', '0|1'),        # phased het, alt on hap1 of S1 / hap2 of S2
    (4, 'T', 'A', 'PASS', '0|1', '0|0'),        # phased het, alt on hap2 of S1
    (6, 'C', 'G', 'PASS', '1/1', '0|0'),        # homozygous alt, unphased: both haplotypes
    (8, 'T', 'C', 'PASS', '0/1', '0|0'),        # unphased het: not applied
    (10, 'C', 'A', 'RefCall', '1|1', '0|0'),    # not PASS: ignored by default
    (12, 'T', 'TGG', 'PASS', '1|1', '0|0'),     # insertion: never applied
    (14, 'C', 'CA,G', 'PASS', '2|0', '0|0'),    # multi-allelic mixing indel and SNP: the SNP is applied on hap1
    (16, 'T', 'A', 'PASS', '1|1', '0|0'),       # REF consistent
    (18, 'G', 'T', 'PASS', '1|1', '0|0'),       # REF does not match the fasta base (C): skipped
    (20, 'T', 'C', 'PASS', '.|.', '0|0'),       # missing genotype: skipped
]
EXPECTED_S1_HAP1 = {1: 'T', 5: 'G', 13: 'G', 15: 'A'}  # 0-based positions -> applied alt
EXPECTED_S1_HAP2 = {3: 'A', 5: 'G', 15: 'A'}
EXPECTED_S1_HAP1_NOPASS = {**EXPECTED_S1_HAP1, 9: 'A'}


def apply(positions_to_alt, length=CONTIG_LENGTH):
    bases = list(REFERENCE)
    for position, alt in positions_to_alt.items():
        bases[position] = alt
    return ''.join(bases[:length])


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp('vcf_fasta')
    fasta = directory / 'ref.fa'
    fasta.write_text(f'>{CONTIG}\n{REFERENCE}\n')
    pysam.faidx(str(fasta))
    vcf = directory / 'calls.vcf'
    lines = [HEADER] + [f'{CONTIG}\t{pos}\t.\t{ref}\t{alt}\t.\t{filt}\t.\tGT\t{s1}\t{s2}\n' for pos, ref, alt, filt, s1, s2 in RECORDS]
    vcf.write_text(''.join(lines))
    pysam.tabix_index(str(vcf), preset='vcf', force=True)
    return {'fasta': str(fasta), 'vcf': str(vcf) + '.gz', 'directory': directory}


def spec(inputs, haplotype, **extra):
    return {'fasta': inputs['fasta'], 'vcf': inputs['vcf'], 'haplotype': haplotype, **extra}


def test_haplotypes_get_their_own_alleles(inputs):
    assert load_sequence(spec(inputs, 1), CONTIG, 0, CONTIG_LENGTH) == apply(EXPECTED_S1_HAP1)
    assert load_sequence(spec(inputs, 2), CONTIG, 0, CONTIG_LENGTH) == apply(EXPECTED_S1_HAP2)


def test_unphased_het_indel_mismatch_and_missing_are_not_applied(inputs):
    for haplotype in (1, 2):
        sequence = load_sequence(spec(inputs, haplotype), CONTIG, 0, CONTIG_LENGTH)
        assert len(sequence) == CONTIG_LENGTH
        for position in (7, 11, 17, 19):  # unphased het, insertion, REF mismatch, missing genotype
            assert sequence[position] == REFERENCE[position]


def test_pass_only_can_be_disabled(inputs):
    assert load_sequence(spec(inputs, 1, pass_only=False), CONTIG, 0, CONTIG_LENGTH) == apply(EXPECTED_S1_HAP1_NOPASS)


def test_sample_selection(inputs):
    # S2 carries 0|1 at position 2 (alt on hap2) and nothing else
    assert load_sequence(spec(inputs, 1, sample='S2'), CONTIG, 0, CONTIG_LENGTH) == REFERENCE
    assert load_sequence(spec(inputs, 2, sample='S2'), CONTIG, 0, CONTIG_LENGTH) == apply({1: 'T'})
    with pytest.raises(ValueError):
        load_sequence(spec(inputs, 1, sample='nobody'), CONTIG, 0, CONTIG_LENGTH)


def test_windows_and_padding(inputs):
    full = apply(EXPECTED_S1_HAP1)
    assert load_sequence(spec(inputs, 1), CONTIG, 3, 20) == full[3:20]
    # variants outside the window are not applied, one on the window's first base is
    hap2 = apply(EXPECTED_S1_HAP2)
    assert load_sequence(spec(inputs, 2), CONTIG, 3, 4) == hap2[3:4] == 'A'
    assert load_sequence(spec(inputs, 2), CONTIG, 4, 8) == REFERENCE[4:8].replace('C', 'G', 1)
    padded = load_sequence(spec(inputs, 1), CONTIG, -5, CONTIG_LENGTH + 4)
    assert padded == 'N' * 5 + full + 'N' * 4
    assert load_sequence(spec(inputs, 1), CONTIG, None, None) == full


def test_no_variants_in_window_matches_plain_fasta(inputs):
    assert load_sequence(spec(inputs, 1), CONTIG, 40, 60) == load_sequence(inputs['fasta'], CONTIG, 40, 60, file_type='fasta')


def test_invalid_haplotype(inputs):
    with pytest.raises(ValueError):
        load_sequence(spec(inputs, 3), CONTIG, 0, 10)


@pytest.mark.skipif(shutil.which('bcftools') is None, reason='bcftools not available')
def test_matches_bcftools_consensus_for_phased_snvs(inputs):
    """Drop the records where this implementation deliberately differs, then compare to bcftools consensus."""
    directory = inputs['directory']
    kept = directory / 'phased_snv.vcf'
    keep_positions = {2, 4, 16}
    lines = [HEADER] + [f'{CONTIG}\t{pos}\t.\t{ref}\t{alt}\t.\t{filt}\t.\tGT\t{s1}\t{s2}\n'
                        for pos, ref, alt, filt, s1, s2 in RECORDS if pos in keep_positions]
    kept.write_text(''.join(lines))
    pysam.tabix_index(str(kept), preset='vcf', force=True)
    for haplotype in (1, 2):
        consensus = subprocess.run(
            ['bcftools', 'consensus', '-H', str(haplotype), '-i', 'TYPE="snp"', '-s', 'S1', '-f', inputs['fasta'], str(kept) + '.gz'],
            check=True, capture_output=True, text=True).stdout
        expected = ''.join(consensus.split('\n')[1:]).upper()
        ours = load_sequence({'fasta': inputs['fasta'], 'vcf': str(kept) + '.gz', 'haplotype': haplotype}, CONTIG, 0, CONTIG_LENGTH)
        assert ours == expected


def test_single_fasta_handler_with_variant_spec(inputs):
    handler = SingleFastaHandler(ref_genome=spec(inputs, 1))
    assert handler.chrom_lengths_dict == {CONTIG: CONTIG_LENGTH}
    sample = {'source': CONTIG, 'start': 0, 'end': CONTIG_LENGTH}
    assert handler.load_sequence_batch([sample]) == [apply(EXPECTED_S1_HAP1)]
    plain = SingleFastaHandler(ref_genome=inputs['fasta'])
    assert plain.load_sequence_batch([sample]) == [REFERENCE]


def test_single_fasta_handler_rejects_bad_specs(inputs):
    with pytest.raises(ValueError):
        SingleFastaHandler(ref_genome={'fasta': inputs['fasta'], 'vcf': inputs['vcf']})
    with pytest.raises(OSError):
        SingleFastaHandler(ref_genome=spec(inputs, 1) | {'vcf': str(inputs['directory'] / 'missing.vcf.gz')})


@pytest.mark.skipif(not (NA12878_DIR / 'NA12878.hg38.hp1.fa').exists(), reason='NA12878 haplotype fastas not available')
@pytest.mark.parametrize('haplotype', [1, 2])
def test_matches_existing_na12878_haplotype_fastas(haplotype):
    """The live path agrees with the bcftools-consensus fastas used for GM12878 except at mixed SNP/indel multi-allelic sites."""
    old = pysam.FastaFile(str(NA12878_DIR / f'NA12878.hg38.hp{haplotype}.fa'))
    spec_ = {'fasta': REF_GENOME, 'vcf': str(NA12878_DIR / 'NA12878.vcf.gz'), 'haplotype': haplotype}
    start, end = 10_000_000, 10_200_000
    ours = load_sequence(spec_, 'chr1', start, end)
    theirs = old.fetch('chr1', start, end).upper()
    assert len(ours) == len(theirs)
    differences = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
    assert len(differences) <= 0.001 * len(ours)
