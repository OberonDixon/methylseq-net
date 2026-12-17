import os
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, precision_recall_curve, auc, f1_score
import numpy as np
import json
import gin
from datetime import datetime as dt
import time
from pathlib import Path
import argparse
from methylseqnet.dataset import MultiMethylDataset, CompositeDataset
from methylseqnet.callbacks import CHECKPOINT_MODES, DEFAULT_CHECKPOINT_MONITOR, MEAN_PEARSON_KEY, expected_pearson_log_keys
from methylseqnet.callbacks import ConditionalBestScoreReset, GPUMemoryLogger, CPUMemoryLogger, HaplotypedPredLogger, ValidationMetricsLogger, RepresentationVarianceExplainedByCpGLogger, HaplotypeDifferentialMetricsLogger, SubmodulesGradientNormLogger, StepPatienceEarlyStopping
from methylseqnet.model import ConditionedSeqNN
from methylseqnet.datamodule import MethylSeqDataModule
from methylseqnet.reproducibility import EpochReseed
from collections import defaultdict
import pynvml
from lightning import Trainer
from lightning.pytorch.strategies import DDPStrategy
from datetime import timedelta
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch import Trainer, seed_everything
import signal
import pprint
import logging
import warnings
import functools

# How long a rank waits for the others in a collective operation before the run is aborted. The default of 30 minutes would kill a multi-GPU run
# whose data loading stalls on an unavailable filesystem, which the dataset classes retry for 24 hours (see MAX_READ_RETRIES in dataset.py).
DDP_TIMEOUT = timedelta(hours=24)

os.environ["SLURM_JOB_NAME"] = "interactive"

# --deterministic choices, as the value of the Lightning Trainer's deterministic argument; None leaves torch's algorithm settings untouched
DETERMINISTIC_MODES = {'off': None, 'warn': 'warn', 'strict': True}

def get_current_epoch(ckpt_path):
    if ckpt_path and os.path.isfile(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        return checkpoint.get('epoch', 0)
    return 0

def main(
    config,
    output_dir,
    unique_identifier,
    gpus,
    batch_size,
    max_epochs,
    random_seed = 42,
    samples_per_step = -1,
    samples_per_log = 64,
    start_from_checkpoint = None,
    wandb_run_id = None,
    no_wandb = False,
    no_checkpoints = False,
    haplotype_metrics = False,
    track_gradients_for_modules = [],
    checkpoint_monitor = DEFAULT_CHECKPOINT_MONITOR,
    deterministic = 'off',
    patience_steps = 0,
    patience_min_delta = 0.0,
):
    """
    Train a ConditionedSeqNN model based on a training gin config file that specifies both architecture and training plan

    Args:
        config: the path to a gin config files
        output_dir: where outputs are getting stored, i.e. best and temp checkpoints
        unique_identifier: the unique name for the folder in which the model's checkpoints will live
        gpus: how many gpus lightning gets to use, 'auto' will use all available
        batch_size: override the batch size that is in the gin config file; useful for e.g. running a config on different hardware without changing it
        max_epochs: maximum number of epochs to train; this is overridden if training stages are defined in the gin config file
        samples_per_step: how many samples to process per optimizer step; this is used to calculation gradient accumulation steps internally
        start_from_checkpoint: the unique identifier for a model that you want to start from. This is assumed to be in the same output_dir. 
            best-checkpoint will be used; this can't be overridden right now.
        no_wandb: if True, do not save WandB logs
        no_checkpoints: if True, do not save model checkpoints
        haplotype_metrics: if True, also log HaplotypedPredLogger predictions, metrics and plots for two GM12878 chrX regions; off by default. The haplo/ validation metrics (HaplotypeDifferentialMetricsLogger) are always logged
        checkpoint_monitor: the validation metric whose best value picks the best checkpoint: 'val/mean_pearson' (default; mean of the finite
            across-dataset Pearson metrics, higher is better) or 'val/loss' (lower is better). Falls back to 'val/loss' with a warning if the model
            has no across-dataset Pearson metrics. A run resumed from a checkpoint trained with the other monitor starts with an empty best tracker.
        random_seed: seed of the run. The random state of every training epoch (augmentation, sampling, dropout) is derived from (random_seed, epoch),
            so a run resumed from a checkpoint draws what an uninterrupted run would. Same seed, same hardware and software, and same number of GPUs are
            needed for runs to match, and without `deterministic` the match is only approximate (nondeterministic CUDA kernels).
        deterministic: 'off' (default), 'warn' or 'strict'. Passed to the Lightning Trainer as deterministic=False/'warn'/True, which makes torch use
            deterministic algorithms (and cuDNN deterministic, no benchmark, fixed cuBLAS workspace). 'strict' raises on operations that have no
            deterministic implementation; 'warn' only warns, so use it to find them. Deterministic algorithms can be slower.
        patience_steps: if positive, stop training once checkpoint_monitor has not improved for this many optimizer steps. Counted in optimizer steps
            rather than validation epochs so that the same value means the same amount of training in configs with different epoch_size. The patience
            window is per training stage. 0 (the default) disables early stopping, leaving max_epochs or the stage's 'epochs' as the only stop.
        patience_min_delta: how much better than the best score so far a score must be to count as an improvement for early stopping.

    TODO: refactor logic for resume from requeue vs starting from a possibly-differently-configured checkpoint to increase clarity and who handles what
    """
    if deterministic not in DETERMINISTIC_MODES:
        raise ValueError(f"deterministic must be one of {sorted(DETERMINISTIC_MODES)}, got {deterministic!r}.")
    seed_everything(random_seed, workers=True)

    gin.parse_config_file(config)
    
    model = ConditionedSeqNN()

    if len(model.train_stages)>0:
        total_stage_epochs = sum([stage_dict['epochs'] for stage_name,stage_dict in model.train_stages.items()])
        if total_stage_epochs != max_epochs:
            warnings.warn(f"Training stages detected in gin config; max_epochs={max_epochs} will be ignored in favor of total stage epochs {total_stage_epochs}.")
    
    from methylseqnet.train import MethylSeqDataModule
    if batch_size>0:
        # if the script was provided with a batch_size
        data_module = MethylSeqDataModule(batch_size=batch_size)
    else:
        data_module = MethylSeqDataModule()
        batch_size = data_module.batch_size
    data_module.random_seed = random_seed
    
    # determine accumulate_grad_batches based on samples_per_step
    batch_by_gpus = batch_size * (torch.cuda.device_count() if gpus=='auto' else int(gpus))
    if samples_per_step > 0:
        if batch_by_gpus > 0:
            if samples_per_step % batch_by_gpus != 0:
                raise ValueError(f"samples_per_step ({samples_per_step}) must be a multiple of batch_size * num_gpus ({batch_by_gpus}).")
            accumulate_grad_batches = samples_per_step // batch_by_gpus
        else:
            if samples_per_step % batch_size != 0:
                raise ValueError(f"samples_per_step ({samples_per_step}) must be a multiple of batch_size ({batch_size}).")
            accumulate_grad_batches = samples_per_step // batch_size
    else:
        accumulate_grad_batches = 1

    # Try to retrieve the io_mappings string from the train dataset
    # The value here lies in the fact that the task structure is dynamically created from the
    # preprocess matches file, so having a record of what the mappings is for a given model
    # may be useful when trying different datasets, etc
    data_module.setup(stage='fit')
    model.set_io_mappings(data_module.get_io_mappings_str())
    # the across-dataset Pearson metrics the validation logger will compute, which val/mean_pearson averages
    pearson_keys = expected_pearson_log_keys(model.get_io_mappings_df(), data_types_subset=model.data_types_subset)
    checkpoint_monitor = resolve_checkpoint_monitor(checkpoint_monitor, pearson_keys)

    model_dir = Path(output_dir)/unique_identifier
    temp_checkpoint_path = model_dir/'checkpoints'/'temp-checkpoint.ckpt'

    if start_from_checkpoint:
        base_ckpt_dir = Path(output_dir)/start_from_checkpoint/'checkpoints'
        generic_ckpt = base_ckpt_dir/'best-checkpoint.ckpt'
        if generic_ckpt.exists():
            start_checkpoint_path = generic_ckpt
        else:
            # Runs with named training stages save best-checkpoint-{stage_name}.ckpt instead
            stage_ckpts = sorted(base_ckpt_dir.glob('best-checkpoint-*.ckpt'), key=lambda p: p.stat().st_mtime)
            if stage_ckpts:
                start_checkpoint_path = stage_ckpts[-1]
                print(f"No best-checkpoint.ckpt found; using most recent stage checkpoint: {start_checkpoint_path}")
            else:
                start_checkpoint_path = generic_ckpt  # will raise a clear error below
    else:
        start_checkpoint_path = None

    start_checkpoint_epoch = 0
    starting_from_best = False
    # if the temp checkpoint exists, model training has been restarted
    if os.path.isfile(temp_checkpoint_path):
        checkpoint_to_use = temp_checkpoint_path
        print(f"Starting from temp checkpoint {checkpoint_to_use}.")
    # if start_from_checkpoint was specified and we aren't already mid-training, load state_dict
    elif start_from_checkpoint:
        checkpoint_to_use = None
        try:
            checkpoint = torch.load(start_checkpoint_path, map_location=model.device)
            model.load_state_dict(checkpoint["state_dict"],strict=False)
            start_checkpoint_epoch = checkpoint.get("epoch",0)
            print(f"Starting training from state_dict for {start_checkpoint_path}; epoch will be forced to {start_checkpoint_epoch} on fit start.")
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint {start_checkpoint_path}: {e}") from e
    # if there is no start point checkpoint nor temp checkpoint, we are starting from scratch
    else:
        print(f"Starting training from scratch.")
        checkpoint_to_use = None    
        
    if not no_wandb:
        effective_wandb_id = wandb_run_id if wandb_run_id else unique_identifier
        logger = WandbLogger(
            save_dir=model_dir,
            name=f"{Path(config).stem}_{unique_identifier}",
            version=effective_wandb_id,
            # A requeued job reuses this run id. Without resume, W&B restarts its step
            # counter at 0, so logs after the requeue can go missing or get merged into
            # earlier rows (bogus points). resume="allow" continues the existing run.
            resume="allow",
        )
        # so the run records which metric picked its best checkpoint (rank-zero only, handled by the logger)
        logger.log_hyperparams({"checkpoint_monitor": checkpoint_monitor})
    else:
        logger = None

    if model.train_stages:
        epochs_elapsed = 0
        for stage_name,stage_dict in model.train_stages.items():

            current_epoch = get_current_epoch(checkpoint_to_use) # if checkpoint to use is None, returned 0
            target_epoch = epochs_elapsed + stage_dict["epochs"]
            
            pp_stage_dict = pprint.pformat(stage_dict, indent=4, width=50)
            if current_epoch+start_checkpoint_epoch >= target_epoch:
                # if the checkpoint_to_use is already past the current stage, skip to the next stage
                print(f"""
####################################################################################################################################################
Skipping training stage {stage_name}; already complete due to start checkpoint or requeue.
Stage details: 
{pp_stage_dict}
Current epoch: {current_epoch+start_checkpoint_epoch}, target epoch: {target_epoch}
####################################################################################################################################################
                """)
            else:
                print(f"""
####################################################################################################################################################
Running training stage {stage_name}.
Stage details: 
{pp_stage_dict}
Current epoch: {current_epoch+start_checkpoint_epoch}, target epoch: {target_epoch}
####################################################################################################################################################
                """)
                # configure model for stage
                model.current_stage_name = stage_name
                model.apply_current_stage()
                if start_checkpoint_epoch > 0 and current_epoch == 0:
                    model.start_epoch = start_checkpoint_epoch
                
                trainer = Trainer(
                    callbacks = create_callbacks(
                        model_dir=model_dir,
                        no_checkpoints=no_checkpoints,
                        stage_name=stage_name,
                        haplotype_metrics=haplotype_metrics,
                        starting_from_best=starting_from_best,
                        track_gradients_for_modules=track_gradients_for_modules,
                        checkpoint_monitor=checkpoint_monitor,
                        random_seed=random_seed,
                        patience_steps=patience_steps,
                        patience_min_delta=patience_min_delta,
                    ),
                    default_root_dir=model_dir,
                    logger=logger,
                    accelerator='auto', 
                    deterministic=DETERMINISTIC_MODES[deterministic],
                    devices=gpus, 
                    max_epochs=target_epoch,
                    strategy=DDPStrategy(find_unused_parameters=True, timeout=DDP_TIMEOUT),
                    accumulate_grad_batches=accumulate_grad_batches,
                    log_every_n_steps=samples_per_log//accumulate_grad_batches,
                )  
                # Check if Lightning set any seed internally
                print(f"PyTorch seed after Trainer init: {torch.initial_seed()}")
                trainer.fit(
                    model,
                    datamodule=data_module,
                    ckpt_path=checkpoint_to_use
                )
                # once a training stage is complete, the next one should start from the best checkpoint from that stage
                best_checkpoint_path = model_dir/'checkpoints'/f'best-checkpoint-{stage_name}.ckpt'
                checkpoint_to_use = best_checkpoint_path
                starting_from_best = True
                
            epochs_elapsed+=stage_dict["epochs"]
    else:
        trainer = Trainer(
            callbacks = create_callbacks(
                model_dir=model_dir,
                no_checkpoints=no_checkpoints,
                stage_name=None,
                haplotype_metrics=haplotype_metrics,
                starting_from_best=starting_from_best,
                track_gradients_for_modules=track_gradients_for_modules,
                checkpoint_monitor=checkpoint_monitor,
                random_seed=random_seed,
                patience_steps=patience_steps,
                patience_min_delta=patience_min_delta,
            ),
            default_root_dir=model_dir,
            logger=logger,
            accelerator='auto', 
            deterministic=DETERMINISTIC_MODES[deterministic],
            devices=gpus, 
            max_epochs=max_epochs,
            strategy=DDPStrategy(find_unused_parameters=True, timeout=DDP_TIMEOUT),
            accumulate_grad_batches=accumulate_grad_batches,
            log_every_n_steps=samples_per_log//accumulate_grad_batches,
        )    
        trainer.fit(
            model,
            datamodule=data_module,
            ckpt_path=checkpoint_to_use
        )

    return trainer

def resolve_checkpoint_monitor(requested, pearson_keys):
    """
    The monitor of the best-checkpoint callback: requested, unless it is val/mean_pearson and the model has no across-dataset Pearson metrics
    (pearson_keys, from callbacks.expected_pearson_log_keys is empty), when it falls back to val/loss with a warning rather than failing at the
    first validation epoch for want of the monitored key.
    """
    if requested not in CHECKPOINT_MODES:
        raise ValueError(f"checkpoint_monitor must be one of {sorted(CHECKPOINT_MODES)}, got {requested!r}.")
    if requested == MEAN_PEARSON_KEY and len(pearson_keys) == 0:
        warnings.warn(f"checkpoint_monitor {MEAN_PEARSON_KEY} needs across-dataset Pearson validation metrics, which this model does not compute; monitoring val/loss instead.")
        return "val/loss"
    return requested

def create_callbacks(
    model_dir,
    no_checkpoints=False,
    stage_name=None,
    haplotype_metrics=False,
    starting_from_best=False,
    track_gradients_for_modules=[],
    checkpoint_monitor=DEFAULT_CHECKPOINT_MONITOR,
    random_seed=None,
    patience_steps=0,
    patience_min_delta=0.0,
) -> list:
    """
    Create a list of callbacks for the Trainer, including checkpointing and logging.
    Args:
        model_dir: directory where model checkpoints will be saved
        no_checkpoints: if True, do not create checkpoint callbacks
        stage_name: if provided, used to suffix the best-checkpoint filename
        haplotype_metrics: if True, also log HaplotypedPredLogger predictions, metrics and plots for two GM12878 chrX regions; off by default. The haplo/ validation metrics (HaplotypeDifferentialMetricsLogger) are always logged
        starting_from_best: if True, reset best score tracking in ConditionalBestScoreReset callback
        track_gradients_for_modules: list of module names for which to log gradient norms
        checkpoint_monitor: validation metric whose best value picks the best checkpoint, a key of CHECKPOINT_MODES (resolve it with resolve_checkpoint_monitor first)
        random_seed: if not None, reseed the main-process random state at the start of every training epoch from (random_seed, epoch)
        patience_steps: if positive, stop training once checkpoint_monitor has not improved for this many optimizer steps (StepPatienceEarlyStopping); 0 disables early stopping
        patience_min_delta: how much better than the best score so far a score must be to count as an improvement for early stopping
    """
    callbacks = [GPUMemoryLogger(),ValidationMetricsLogger(),RepresentationVarianceExplainedByCpGLogger(),HaplotypeDifferentialMetricsLogger(),CPUMemoryLogger()]
    if random_seed is not None:
        callbacks.append(EpochReseed(random_seed))
    if not no_checkpoints:
        suffix = f"-{stage_name}" if stage_name is not None else ""
        # Temporary checkpoint written every epoch
        temp_checkpoint = ModelCheckpoint(
            dirpath=model_dir/'checkpoints',
            filename='temp-checkpoint',           # Fixed name for overwriting
            save_top_k=1,                         # Keep only the latest checkpoint
            save_on_train_epoch_end=True, 
        )   
        # Best validation checkpoint, tracked separately
        print(f"Best-checkpoint monitor: {checkpoint_monitor} (mode {CHECKPOINT_MODES[checkpoint_monitor]}).")
        best_val_checkpoint = ModelCheckpoint(
            dirpath=model_dir/'checkpoints',
            monitor=checkpoint_monitor,           # Metric to track for "best" checkpoint: val/loss (min) or val/mean_pearson (max)
            mode=CHECKPOINT_MODES[checkpoint_monitor],
            save_top_k=1,                         # Save the best checkpoint only
            filename='best-checkpoint'+suffix,           # Name for the best checkpoint
            save_last=False                       # Don't save a 'last' checkpoint
        )
        # Reset best score if continuing from previous stage
        reset_best_score = ConditionalBestScoreReset(
            best_val_checkpoint,
            reset_on_train_start=starting_from_best, # only reset if starting from a best checkpoint -> then we want the callback state reset
            )
        # best before temp: temp-checkpoint, which continues resume from, must record the best score including this epoch
        callbacks.extend([best_val_checkpoint,temp_checkpoint,reset_best_score])
    if patience_steps:
        # monitors the metric that picks the best checkpoint, so training stops when the checkpoint being kept has stopped changing
        print(f"Early stopping: stop when {checkpoint_monitor} has not improved by more than {patience_min_delta} for {patience_steps} optimizer steps.")
        callbacks.append(StepPatienceEarlyStopping(
            monitor=checkpoint_monitor,
            mode=CHECKPOINT_MODES[checkpoint_monitor],
            patience_steps=patience_steps,
            min_delta=patience_min_delta,
            reset_on_train_start=starting_from_best,   # a new stage starts its own patience window, as the best-score tracker does
        ))
    if haplotype_metrics:
        try:
            from methylseqnet_repro.paths import genomes, pacbio_5mC_tracks, fiberseq_tracks, rna_tracks
            haplotyped_pred_logger_fiber = HaplotypedPredLogger(
                hp1_cpg_file = pacbio_5mC_tracks / "GM12878_WGS-pb-5mC.hap2.bw",
                hp2_cpg_file = pacbio_5mC_tracks / "GM12878_WGS-pb-5mC.hap1.bw",
                hp1_accessibility_file = fiberseq_tracks / "GM12878_trackHub/bw/hap2.acc.bw",
                hp2_accessibility_file = fiberseq_tracks / "GM12878_trackHub/bw/hap1.acc.bw",
                hp1_rna_file = rna_tracks / "GM12878.kinnex.HP1.tss.counts.bed.gz",
                hp2_rna_file = rna_tracks / "GM12878.kinnex.HP2.tss.counts.bed.gz",
                ref_genome_fasta = genomes / "hg38.fa",
                regions = [('chrX',131789298-262_144,131789298+262_144),('chrX',149575782-262_144,149575782+262_144)],
                log_stats = True,
                upload_plots = True,    
                plot_methylation = True,   
                plot_rna = True,
            )
            callbacks.extend([haplotyped_pred_logger_fiber])
        except Exception as e:
            print(f"Failed to initialize HaplotypedPredLogger: {e}. Continuing without haplotype-specific logging.")
    if track_gradients_for_modules:
        callbacks.append(SubmodulesGradientNormLogger(track_gradients_for_modules))

    return callbacks

def cli():
    parser = argparse.ArgumentParser(description='Train a ConditionedSeqNN model.')
    parser.add_argument('--config', type=str, required=True, help='Path to the gin config file.')
    parser.add_argument('--unique-identifier', type=str, required=False, default=dt.now().strftime('%Y-%m-%d_%H-%M-%S'), help='Unique identifier for run.')
    parser.add_argument('--checkpoints-dir', type=str, required=False, default='', help='Directory to store output trained checkpoints.')
    parser.add_argument('--gpus', type=str, required=False, default='auto', help='GPU count for parallelization.')
    parser.add_argument('--batch-size', type=int, required=False, default=-1, help='Batch size for dataloader.')
    parser.add_argument('--max-epochs', type=int, required=False, default=100, help='Maximum number of epochs to train; this is overridden if training stages are defined in the gin config file.')
    parser.add_argument('--samples-per-step', type=int, required=False, default=32, help='How many samples to process per optimizer step; this is used to calculation gradient accumulation steps internally. If -1, no gradient accumulation is used.')
    parser.add_argument('--start-from-checkpoint', type=str, required=False, default=None, help='Unique identifier for a checkpoint from which to restart. Hyperparameter mistmatch may cause errors.')
    parser.add_argument('--wandb-run-id', type=str, required=False, default=None, help='WandB run ID to resume. Use to continue curves from a previous run when starting from its checkpoint.')
    parser.add_argument('--no-wandb', action='store_true', help='Do not save WandB logs.')
    parser.add_argument('--no-checkpoints', action='store_true', help='Do not save model checkpoints.')
    parser.add_argument('--haplotype-metrics', action='store_true', help='Also log predictions, metrics and plots for two GM12878 chrX regions at the end of each validation epoch (HaplotypedPredLogger; needs methylseqnet_repro data paths). Separate from the haplo/ metrics on the phased validation data, which are always logged.')
    parser.add_argument('--track-gradients-for-modules', nargs='+', type=str, required=False, default=[], help='Log gradient norms for the parameters whose names start with each given module name (off by default).')
    parser.add_argument('--checkpoint-monitor', type=str, required=False, default=DEFAULT_CHECKPOINT_MONITOR, choices=sorted(CHECKPOINT_MODES), help='Validation metric whose best value picks the best checkpoint: val/mean_pearson (mean of the finite across-dataset Pearson metrics, higher is better) or val/loss. Falls back to val/loss if the model has no such Pearson metrics. Resuming a run with a different monitor than it was trained with starts with an empty best tracker.')
    parser.add_argument('--patience-steps', type=int, required=False, default=0, help="Stop training once the --checkpoint-monitor metric has not improved for this many optimizer steps. Counted in optimizer steps, not validation epochs, so the same value means the same amount of training whatever a config's epoch_size is; the window restarts for each training stage. 0 (the default) disables early stopping, leaving --max-epochs or the stage's 'epochs' as the only stop. Recent runs of this model peak at 4500-7000 steps with a plateau no deeper than the check-to-check noise, so 2500 is a reasonable value.")
    parser.add_argument('--patience-min-delta', type=float, required=False, default=0.0, help='How much better than the best score so far a score must be to count as an improvement for --patience-steps. The default of 0 counts any improvement; values above the check-to-check noise of the monitored metric cut training short.')
    parser.add_argument('--deterministic', type=str, required=False, default='off', choices=sorted(DETERMINISTIC_MODES), help="Use deterministic torch algorithms (cuDNN deterministic, no benchmark, fixed cuBLAS workspace): 'strict' raises on operations without a deterministic implementation, 'warn' only warns about them, 'off' (default) leaves them nondeterministic. Slower. Needs --seed to be meaningful.")
    parser.add_argument('--seed', type=int, required=False, default=(int(time.time() * 1_000_000) + os.getpid()) % (2**32), help='Random seed for reproducibility.')
    parser.add_argument(
        "--logging-level",
        type=str,
        default="INFO",
        choices=["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"],
        help="Set the logging level"
    )
    args = parser.parse_args()
    if args.checkpoints_dir == '':
        try:
            from methylseqnet_repro.paths import model_checkpoints
        except Exception as e:
            print(f"Failed to import model_checkpoints path from methylseqnet_repro.paths: {e}. Using hardcoded UC Berkeley HPC directory instead.")
            model_checkpoints = '/clusterfs/nilah/oberon/lightning/'
        args.checkpoints_dir = model_checkpoints

    level = getattr(logging, args.logging_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    main(
        config=args.config,
        output_dir=args.checkpoints_dir,
        unique_identifier=args.unique_identifier,
        gpus=args.gpus,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        samples_per_step=args.samples_per_step,
        samples_per_log=64,
        random_seed=args.seed,
        start_from_checkpoint=args.start_from_checkpoint,
        wandb_run_id=args.wandb_run_id,
        no_wandb=args.no_wandb,
        no_checkpoints=args.no_checkpoints,
        haplotype_metrics=args.haplotype_metrics,
        track_gradients_for_modules=args.track_gradients_for_modules,
        checkpoint_monitor=args.checkpoint_monitor,
        deterministic=args.deterministic,
        patience_steps=args.patience_steps,
        patience_min_delta=args.patience_min_delta,
    )

if __name__ == '__main__':
    cli()