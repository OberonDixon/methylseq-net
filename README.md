# methylseq-net

MethylSeqNet is a method for conditioning genomic regulatory activity predictons on epigenetic state, currently in the form of CpG methylation landscape. 

## Reproduce published results

To reproduce results presented in Dixon-Luinenburg et al, 2026, reference reproducibility code in https://github.com/OberonDixon/methylseq-net-reproducibility. This contains examples for key use cases and configurations.

## Running MethylSeqNet

To run the model, you can run `pip install git+https://github.com/OberonDixon/methylseq-net` and use the command line entry points or the exposed submodules. 

### Entry points
#### Predictions with a trained checkpoint

Trained checkpoints can either be stored locally, as for newly trained models or models downloaded per the reproducibility instructions, or loaded automatically from [huggingface](https://huggingface.co/OberonDixon/methylseqnet).

The `predict::Predictor` class implements both `from_release(**kwargs)` and `from_local(run_id,checkpoints_dir,**kwargs)` constructors to create `predictor` objects from huggingface or local models respectively. These can then be used to run inference on individual loci, as with `predict_locus`, or on whole datasets, as with `predict_dataset`. The latter can be run from CLI:

```
usage: methylseqnet-predict [-h] --dataset-keys DATASET_KEYS [DATASET_KEYS ...] --dataset-files DATASET_FILES [DATASET_FILES ...] [--model-source {local,huggingface}] [--model-identifier MODEL_IDENTIFIER] [--checkpoints-dir CHECKPOINTS_DIR] [--hf-base HF_BASE] [--hf-version HF_VERSION] [--hf-repo HF_REPO]
                            [--true-conditioning-state-weight TRUE_CONDITIONING_STATE_WEIGHT] [--no-targets] [--supplemental-outputs [SUPPLEMENTAL_OUTPUTS ...]] [--synthetic-cpg] [--variable-input-length] [--crop-off-output CROP_OFF_OUTPUT] [--crop-off-conditioning-input CROP_OFF_CONDITIONING_INPUT] [--center-methyl-frac CENTER_METHYL_FRAC] [--gpus GPUS] [--num-workers NUM_WORKERS]

Run predictions with a specified model.

options:
  -h, --help            show this help message and exit
  --dataset-keys DATASET_KEYS [DATASET_KEYS ...]
                        Dataset keys (e.g., atlas, longread) corresponding to the datasets being predicted on (must match length of --dataset-files)
  --dataset-files DATASET_FILES [DATASET_FILES ...]
                        Paths to dataset H5 files (must match length of --dataset-keys)
  --model-source {local,huggingface}
                        Source from which to load model checkpoint.
  --model-identifier MODEL_IDENTIFIER
                        e.g. slurm24807693task2; will reference checkpoints dir
  --checkpoints-dir CHECKPOINTS_DIR
                        Directory to load trained checkpoints.
  --hf-base HF_BASE     [hf] model base, e.g. borzoi-rep0
  --hf-version HF_VERSION
                        [hf] release tag, e.g. v1.0
  --hf-repo HF_REPO     [hf] repo id
  --true-conditioning-state-weight TRUE_CONDITIONING_STATE_WEIGHT
                        If set, override the model's true_conditioning_state_weight with this value for prediction.
  --no-targets          If set, do not include target tracks in the output H5 files.
  --supplemental-outputs [SUPPLEMENTAL_OUTPUTS ...]
                        Supplemental outputs to include in predictions. Default: ['conditional_seq_rep', 'unconditional_seq_rep', 'true_conditioning_state_rep', 'imputed_conditioning_state_rep', 'cpg_density']
  --synthetic-cpg       If set, add synthetic CpG data.
  --variable-input-length
                        If set, sequence length can be any integer multiple of 128 that is >=16384. Use one input length per process (see README).
  --crop-off-output CROP_OFF_OUTPUT
                        If set, override the model's crop_off_output for prediction: output bins removed from each side. Cannot be combined with --variable-input-length.
  --crop-off-conditioning-input CROP_OFF_CONDITIONING_INPUT
                        If set, override the model's crop_off_conditioning_input for prediction: bp removed from each side of the conditioning input. Cannot be combined with --variable-input-length.
  --center-methyl-frac CENTER_METHYL_FRAC
                        Fraction of CpGs methylated in the center window.
  --gpus GPUS           Number of GPUs to use
  --num-workers NUM_WORKERS
                        Number of data loader workers
```
**Variable input length (Borzoi models).** Needs `borzoi-pytorch>=0.5.1`: 0.4.1 used wrong attention positions for any input shorter than 524,288 bp. In 0.5.1 a model's attention positions are fixed by the length of the first sequence it sees, so keep one input length per loaded model (one `methylseqnet-predict` run, or one `Predictor`); load the model again to switch lengths.

#### Preprocess data
Preprocessing scripts take in standard bioinformatic files aligned to a reference. Preprocessing is configured using gin config files.
```
usage: methylseqnet-preprocess [-h] --config CONFIG [--subset SUBSET] [--sequential] [--workers WORKERS]

Run PreprocessingPipeline

options:
  -h, --help         show this help message and exit
  --config CONFIG    Path to the gin config file. No default.
  --subset SUBSET    Subset to process (e.g., train, test, validation, or all). Defaults to all.
  --sequential       Run in sequential mode instead of parallel.
  --workers WORKERS  max_workers across which to parallelize. Defaults to all.
```
#### Training a new model
```
usage: methylseqnet-train [-h] --config CONFIG [--unique-identifier UNIQUE_IDENTIFIER] [--checkpoints-dir CHECKPOINTS_DIR] [--gpus GPUS]
                          [--batch-size BATCH_SIZE] [--max-epochs MAX_EPOCHS] [--samples-per-step SAMPLES_PER_STEP]
                          [--start-from-checkpoint START_FROM_CHECKPOINT] [--wandb-run-id WANDB_RUN_ID] [--no-wandb] [--no-checkpoints]
                          [--haplotype-metrics]
                          [--track-gradients-for-modules TRACK_GRADIENTS_FOR_MODULES [TRACK_GRADIENTS_FOR_MODULES ...]]
                          [--checkpoint-monitor {val/loss,val/mean_pearson}] [--patience-steps PATIENCE_STEPS]
                          [--patience-min-delta PATIENCE_MIN_DELTA] [--deterministic {off,strict,warn}] [--seed SEED]
                          [--logging-level {CRITICAL,ERROR,WARNING,INFO,DEBUG,NOTSET}]

Train a ConditionedSeqNN model.

options:
  -h, --help            show this help message and exit
  --config CONFIG       Path to the gin config file.
  --unique-identifier UNIQUE_IDENTIFIER
                        Unique identifier for run.
  --checkpoints-dir CHECKPOINTS_DIR
                        Directory to store output trained checkpoints.
  --gpus GPUS           GPU count for parallelization.
  --batch-size BATCH_SIZE
                        Batch size for dataloader.
  --max-epochs MAX_EPOCHS
                        Maximum number of epochs to train; this is overridden if training stages are defined in the gin config file.
  --samples-per-step SAMPLES_PER_STEP
                        How many samples to process per optimizer step; this is used to calculation gradient accumulation steps
                        internally. If -1, no gradient accumulation is used.
  --start-from-checkpoint START_FROM_CHECKPOINT
                        Unique identifier for a checkpoint from which to restart. Hyperparameter mistmatch may cause errors.
  --wandb-run-id WANDB_RUN_ID
                        WandB run ID to resume. Use to continue curves from a previous run when starting from its checkpoint.
  --no-wandb            Do not save WandB logs.
  --no-checkpoints      Do not save model checkpoints.
  --haplotype-metrics   Also log predictions, metrics and plots for two GM12878 chrX regions at the end of each validation epoch
                        (HaplotypedPredLogger; needs methylseqnet_repro data paths). Separate from the haplo/ metrics on the phased
                        validation data, which are always logged.
  --track-gradients-for-modules TRACK_GRADIENTS_FOR_MODULES [TRACK_GRADIENTS_FOR_MODULES ...]
                        Log gradient norms for the parameters whose names start with each given module name (off by default).
  --checkpoint-monitor {val/loss,val/mean_pearson}
                        Validation metric whose best value picks the best checkpoint: val/mean_pearson (mean of the finite across-dataset
                        Pearson metrics, higher is better) or val/loss. Falls back to val/loss if the model has no such Pearson metrics.
                        Resuming a run with a different monitor than it was trained with starts with an empty best tracker.
  --patience-steps PATIENCE_STEPS
                        Stop training once the --checkpoint-monitor metric has not improved for this many optimizer steps. Counted in
                        optimizer steps, not validation epochs, so the same value means the same amount of training whatever a config's
                        epoch_size is; the window restarts for each training stage. 0 (the default) disables early stopping, leaving
                        --max-epochs or the stage's 'epochs' as the only stop. Recent runs of this model peak at 4500-7000 steps with a
                        plateau no deeper than the check-to-check noise, so 2500 is a reasonable value.
  --patience-min-delta PATIENCE_MIN_DELTA
                        How much better than the best score so far a score must be to count as an improvement for --patience-steps. The
                        default of 0 counts any improvement; values above the check-to-check noise of the monitored metric cut training
                        short.
  --deterministic {off,strict,warn}
                        Use deterministic torch algorithms (cuDNN deterministic, no benchmark, fixed cuBLAS workspace): 'strict' raises on
                        operations without a deterministic implementation, 'warn' only warns about them, 'off' (default) leaves them
                        nondeterministic. Slower. Needs --seed to be meaningful.
  --seed SEED           Random seed for reproducibility.
  --logging-level {CRITICAL,ERROR,WARNING,INFO,DEBUG,NOTSET}
                        Set the logging level
```

#### Create peak files from preprocessed data
```
usage: methylseqnet-peaks [-h] --dataset-paths DATASET_PATHS [DATASET_PATHS ...] --output-directory OUTPUT_DIRECTORY --label-substrings
                          LABEL_SUBSTRINGS [LABEL_SUBSTRINGS ...] [--data-type DATA_TYPE] [--peak-threshold PEAK_THRESHOLD] [--num-peaks NUM_PEAKS]
                          [--min-peak-distance MIN_PEAK_DISTANCE] [--target-bin-size TARGET_BIN_SIZE]
                          [--cpg-density-range CPG_DENSITY_RANGE CPG_DENSITY_RANGE] [--cpg-density-window CPG_DENSITY_WINDOW]
                          [--random-seeds RANDOM_SEEDS [RANDOM_SEEDS ...]]

Generate peaks bed files from a preprocessed dataset object with io_mappings

options:
  -h, --help            show this help message and exit
  --dataset-paths DATASET_PATHS [DATASET_PATHS ...]
                        Path to the preprocessed dataset object (HDF5 file)
  --output-directory OUTPUT_DIRECTORY
                        Path to save the output BED file
  --label-substrings LABEL_SUBSTRINGS [LABEL_SUBSTRINGS ...]
                        List of substrings to identify label channel from io mappings
  --data-type DATA_TYPE
                        Type of data to process (e.g., 'ATAC-seq', 'ChIP-seq')
  --peak-threshold PEAK_THRESHOLD
                        Threshold to define peaks in preprocessed dataset. If 0, random sites are selected.
  --num-peaks NUM_PEAKS
                        Number of peaks to extract per cell type
  --min-peak-distance MIN_PEAK_DISTANCE
                        Minimum distance between peaks
  --target-bin-size TARGET_BIN_SIZE
                        Size of target bins in the preprocessed dataset
  --cpg-density-range CPG_DENSITY_RANGE CPG_DENSITY_RANGE
                        Optional min and max CpG density range to filter peaks
  --cpg-density-window CPG_DENSITY_WINDOW
                        Window size around peak to compute CpG density
  --random-seeds RANDOM_SEEDS [RANDOM_SEEDS ...]
                        Random seeds per label substring for reproducibility
```
#### Insert motifs into shuffled peaks
```
Usage: methylseqnet-insert-motifs [options] <PWMS_TOP_DIR> <PEAKS_TOP_DIR> <PEAKS_OUTPUT_DIR>

Options:
  -h, --help            show this help message and exit
  --input-len=INPUT_LEN
                        Sequence input length [Default: 524288]
  --shuffle-len=SHUFFLE_LEN
                        Shuffling length around peak center [Default: 128]
  --n=N                 Number of trials for each motif insertion [Default: 5]
  --reference-genome=REFERENCE_GENOME
                        Reference genome fasta path [Default: ]
  --tfs-file=TFS_FILE   Path to text file with TF names (one per line)
                        [Default: transcription_factors.txt]
  --overwrite           Overwrite existing files if present [Default: False]
```