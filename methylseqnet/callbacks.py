import h5py
import os
import tempfile
import warnings
from collections import defaultdict
from io import StringIO
import psutil

import numpy as np
import matplotlib.pyplot as plt
import pysam
from lightning.pytorch.callbacks import Callback
from scipy.stats import pearsonr, spearmanr
import torch
import torch.distributed as dist
from torch import nn
import wandb
import pandas as pd
import pyBigWig
import gin

from methylseqnet import encoding
from methylseqnet.metrics import GenomicTensorMetric, PearsonAcrossPositions, PearsonAcrossTasks, HaplotypeDifferential, FeatureVarianceExplained
from methylseqnet.transforms import EncodingSelector
from methylseqnet.readers import load_sequence, load_track, load_masked_track
from methylseqnet.tensor_ops import gather_to_rank0, gather_across_ranks, cpg_density
from methylseqnet.writers import HDF5PredictionWriter
from methylseqnet.predict import Predictor

# The scalar the best-checkpoint callback can monitor instead of val/loss: the mean of the finite across-dataset Pearson
# validation metrics (ValidationMetricsLogger logs it together with the number of values averaged, MEAN_PEARSON_KEY + "_n").
MEAN_PEARSON_KEY = "val/mean_pearson"
PEARSON_CLASS_NAMES = (PearsonAcrossPositions.__name__, PearsonAcrossTasks.__name__)
# monitor key -> mode of the best-checkpoint callback
CHECKPOINT_MODES = {"val/loss": "min", MEAN_PEARSON_KEY: "max"}
DEFAULT_CHECKPOINT_MONITOR = MEAN_PEARSON_KEY


def expected_pearson_log_keys(io_mappings_df, data_types_subset=None, split_by_target_type=True, metrics_across_dataset=True,
                              metric_classes=(PearsonAcrossPositions, PearsonAcrossTasks)):
    """
    The metric keys ValidationMetricsLogger logs for the across-dataset Pearson metrics of a model with these io_mappings (what MEAN_PEARSON_KEY
    averages), mirroring which instances the logger creates. Empty if there are none, e.g. with metrics_across_dataset=False or no Pearson class.
    """
    keys = []
    if not metrics_across_dataset:
        return keys
    for cls in metric_classes:
        if cls.__name__ not in PEARSON_CLASS_NAMES:
            continue
        for dataset_key in io_mappings_df['dataset_key'].unique():
            if split_by_target_type:
                for data_type in io_mappings_df[io_mappings_df['dataset_key'] == dataset_key]['data_type'].unique():
                    if data_types_subset is None or data_type in data_types_subset:
                        keys.append(f"val/{cls.__name__}_across_dataset_{dataset_key}_{data_type}")
            else:
                keys.append(f"val/{cls.__name__}_across_dataset_{dataset_key}_all")
    return keys


class ConditionalBestScoreReset(Callback):
    def __init__(self, checkpoint_callback, reset_on_train_start):
        self.checkpoint_callback = checkpoint_callback
        self.reset_on_train_start = reset_on_train_start
    
    def on_train_start(self, train, pl_module):
        if self.reset_on_train_start:
            # resets the callback as if it were freshly initialized
            self.checkpoint_callback.best_model_score = None
            self.checkpoint_callback.best_model_path = ""
            self.checkpoint_callback.current_score = None
            self.checkpoint_callback.best_k_models = {}
            self.checkpoint_callback.kth_best_model_path = ""

class StepPatienceEarlyStopping(Callback):
    """
    Stop training once the monitored validation metric has not improved for patience_steps optimizer steps.

    Patience is counted in optimizer steps, not in validation checks, so that it means the same amount of training
    whatever a config's epoch_size and validation cadence are: a config that validates every 79 steps and one that
    validates every 313 steps both stop patience_steps after their last improvement, instead of the first one
    stopping four times sooner. Lightning's own EarlyStopping counts checks, which is why this exists.

    The monitored metric must be identical on every rank for the ranks to agree on when to stop. Both monitors are:
    val/loss is logged with sync_dist=True, and MEAN_PEARSON_KEY is computed from statistics pooled across ranks.
    The decision is still reduced across ranks (as any, like Lightning's EarlyStopping) so that a divergence stops
    every rank rather than deadlocking the ones that stopped against the ones that did not.

    Args:
        monitor: the validation metric to watch, a key of CHECKPOINT_MODES; normally the same one the best-checkpoint
            callback uses, so that training stops when the checkpoint being kept has stopped changing
        mode: 'max' if a higher value of monitor is better, 'min' if lower is
        patience_steps: stop when this many optimizer steps have passed since the last improvement
        min_delta: how much better than the best score so far a score has to be to count as an improvement. 0 (the
            default) counts any improvement, which is what the validation curves of this model want: its check-to-check
            noise (about 0.004 in mean Pearson) is as large as the whole plateau it is being asked to detect, so a
            min_delta big enough to ignore the noise also ignores the signal.
        reset_on_train_start: forget the stored best score at the start of training, for the same reason
            ConditionalBestScoreReset does it: a later training stage resumes from the best checkpoint of the previous
            one and must not inherit its patience window.
    """

    def __init__(self, monitor, mode, patience_steps, min_delta=0.0, reset_on_train_start=False):
        if mode not in ('min', 'max'):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        if patience_steps <= 0:
            raise ValueError(f"patience_steps must be positive, got {patience_steps!r}; leave the callback out to disable early stopping")
        if min_delta < 0:
            raise ValueError(f"min_delta must not be negative, got {min_delta!r}")
        self.monitor = monitor
        self.mode = mode
        self.patience_steps = patience_steps
        self.min_delta = min_delta
        self.reset_on_train_start = reset_on_train_start
        # the best score seen so far and the optimizer step at which it was seen; the patience window runs from best_step
        self.best_score = None
        self.best_step = None

    def _is_improvement(self, score):
        if self.best_score is None:
            return True
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta

    def state_dict(self):
        # monitor and mode are stored so that a resume cannot silently compare scores of two different metrics
        return {
            'best_score': self.best_score,
            'best_step': self.best_step,
            'monitor': self.monitor,
            'mode': self.mode,
        }

    def load_state_dict(self, state_dict):
        if state_dict.get('monitor') != self.monitor or state_dict.get('mode') != self.mode:
            warnings.warn(
                f"Early stopping resumed with monitor {self.monitor} (mode {self.mode}) but the checkpoint tracked "
                f"{state_dict.get('monitor')} (mode {state_dict.get('mode')}); its scores are not comparable, so the "
                "patience window starts empty."
            )
            return
        self.best_score = state_dict.get('best_score')
        self.best_step = state_dict.get('best_step')

    def on_train_start(self, trainer, pl_module):
        if self.reset_on_train_start:
            self.best_score = None
            self.best_step = None

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        score = trainer.callback_metrics.get(self.monitor)
        if score is None:
            warnings.warn(
                f"Early stopping monitors {self.monitor}, which was not logged this validation epoch "
                f"(logged: {sorted(trainer.callback_metrics)}); the patience window did not advance."
            )
            return
        score = float(score)
        step = trainer.global_step
        # a NaN score is not an improvement and does not reset the window: a run whose metric has gone NaN should stop
        if not np.isnan(score) and self._is_improvement(score):
            self.best_score, self.best_step = score, step
        if self.best_step is None:
            # nothing comparable has been seen yet (the first score was NaN); start the window here
            self.best_step = step
        steps_since_improvement = step - self.best_step
        should_stop = steps_since_improvement >= self.patience_steps
        should_stop = trainer.strategy.reduce_boolean_decision(should_stop, all=False)
        if should_stop and not trainer.should_stop:
            print(
                f"Early stopping at optimizer step {step}: {self.monitor} has not improved for "
                f"{steps_since_improvement} steps (patience {self.patience_steps}); best {self.best_score} at step {self.best_step}."
            )
        trainer.should_stop = trainer.should_stop or should_stop


class ValidationMetricsLogger(Callback):
    def __init__(
        self,
        split_by_target_type=True,
        metric_classes=[PearsonAcrossPositions, PearsonAcrossTasks],
        metrics_per_sample=False,
        metrics_across_dataset=True,
    ):
        Callback.__init__(self)
        self.split_by_target_type = split_by_target_type
        self.metric_classes = metric_classes
        self.metrics_per_sample = metrics_per_sample
        self.metrics_across_dataset = metrics_across_dataset

        self.metric_values_dict = defaultdict(dict)

        # metric_instances[(metric_name, dataset_key, data_type)] -> GenomicTensorMetric
        # one independent instance per (metric, dataset_key, data_type) combination
        # so that accumulation is never mixed across keys
        self.metric_instances: dict[tuple, GenomicTensorMetric] = {}
        self._last_mean_pearson_n = None

    def _get_channels_dict(self, pl_module, dataset_key):
        """
        {data_type: channels} for the tasks of one dataset. The channels are positions in the tensors of that
        dataset's batches (the 'channel' column of its io_mappings rows), so only the rows of dataset_key are used.
        """
        channels_dict = {}
        io_mappings_df = pl_module.get_io_mappings_df()
        dataset_df = io_mappings_df[io_mappings_df['dataset_key']==dataset_key]
        for data_type in dataset_df['data_type'].unique():
            channels_dict[data_type] = dataset_df[dataset_df['data_type']==data_type]['channel'].tolist()
        if len(channels_dict) == 0 and self.split_by_target_type:
            raise ValueError("split_by_target_type is True but no data types found in io_mappings.")
        return channels_dict

    def _get_or_create_instance(self, cls, dataset_key, data_type=None) -> GenomicTensorMetric:
        key = (cls.__name__, dataset_key, data_type)
        if key not in self.metric_instances:
            self.metric_instances[key] = cls()  # gin injects parameters at construction time
        return self.metric_instances[key]

    def on_validation_epoch_start(self, train, pl_module):
        for instance in self.metric_instances.values():
            instance.reset()
        io_mappings_df = pl_module.get_io_mappings_df()
        for dataset_key in io_mappings_df['dataset_key'].unique():
            if self.split_by_target_type:
                for data_type in io_mappings_df[io_mappings_df['dataset_key']==dataset_key]['data_type'].unique():
                    for cls in self.metric_classes:
                        metric_name = cls.__name__
                        self.metric_values_dict[metric_name][f"{dataset_key}_{data_type}"] = [float('nan')]  # initialize with nan in case no samples this epoch
                        # Pre-create the metric_instances entry (rather than lazily in on_validation_batch_end)
                        # so every rank has an identical set of keys to gather in on_validation_epoch_end's
                        # all_gather_object calls, even if this rank's shard of validation data happens not
                        # to contain dataset_key this epoch (all_gather_object is a collective and must be
                        # called the same number of times, in the same order, by every rank).
                        if self.metrics_across_dataset and (pl_module.data_types_subset is None or data_type in pl_module.data_types_subset):
                            self._get_or_create_instance(cls, dataset_key, data_type)
            else:
                for cls in self.metric_classes:
                    metric_name = cls.__name__
                    self.metric_values_dict[metric_name][dataset_key] = [float('nan')]
                    if self.metrics_across_dataset:
                        self._get_or_create_instance(cls, dataset_key)
    
    def on_validation_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        targets = pl_module.targets_from_batch(batch)
        targets = targets.detach().cpu()
        # the mask the loss uses: masked entries take no part in any metric
        mask = pl_module.mask_from_batch(batch).detach().cpu()
        dataset_key = batch['dataset_key'][0]
        predictions = outputs["predictions"].detach().cpu()
        batch_size = predictions.shape[0]
        if self.metrics_per_sample:
            for i in range(batch_size):
                if self.split_by_target_type:
                    for data_type, dataset_channels in self._get_channels_dict(pl_module, dataset_key).items():
                        if pl_module.data_types_subset is None or data_type in pl_module.data_types_subset:
                            sample_predictions = predictions[i,:,dataset_channels,:]
                            sample_targets = targets[i,:,dataset_channels,:]
                            sample_mask = mask[i,:,dataset_channels,:]
                            for cls in self.metric_classes:
                                metric_name = cls.__name__
                                metric_value = cls()(sample_targets, sample_predictions, sample_mask)
                                self.metric_values_dict[metric_name][f"{dataset_key}_{data_type}"].append(metric_value.item())
                else:
                    sample_predictions = predictions[i]
                    sample_targets = targets[i]
                    sample_mask = mask[i]
                    for cls in self.metric_classes:
                        metric_name = cls.__name__
                        metric_value = cls()(sample_targets, sample_predictions, sample_mask)
                        self.metric_values_dict[metric_name][dataset_key].append(metric_value.item())
        if self.metrics_across_dataset:
            if self.split_by_target_type:
                for data_type, channels in self._get_channels_dict(pl_module, dataset_key).items():
                    if pl_module.data_types_subset is not None and data_type not in pl_module.data_types_subset:
                        continue
                    t = targets[..., channels, :]
                    p = predictions[..., channels, :]
                    m = mask[..., channels, :]
                    for cls in self.metric_classes:
                        self._get_or_create_instance(cls, dataset_key, data_type).update(t, p, m)
            else:
                for cls in self.metric_classes:
                    self._get_or_create_instance(cls, dataset_key).update(targets, predictions, mask)

    def _log_mean_pearson(self, pl_module, pearson_values):
        """
        Logs MEAN_PEARSON_KEY, the mean of the finite across-dataset Pearson values of this epoch (NaN, e.g. from an empty mask or no variance,
        are left out), and MEAN_PEARSON_KEY_n, how many values it averages. Every rank has the same pooled values, so logs the same number.
        Warns if there are no finite values (the mean is then NaN) or if the count changes from the previous epoch, since the mean is then of a different set.
        """
        values = np.asarray(pearson_values, dtype=float)
        finite = values[np.isfinite(values)]
        n = len(finite)
        mean = float(finite.mean()) if n > 0 else float('nan')
        pl_module.log(MEAN_PEARSON_KEY, mean, prog_bar=False, sync_dist=False)
        pl_module.log(MEAN_PEARSON_KEY + "_n", float(n), prog_bar=False, sync_dist=False)
        if n == 0:
            warnings.warn(f"{MEAN_PEARSON_KEY} has no finite Pearson values this epoch ({len(values)} metrics, all NaN or none); it is NaN.")
        elif self._last_mean_pearson_n is not None and n != self._last_mean_pearson_n:
            warnings.warn(f"{MEAN_PEARSON_KEY} averages {n} values this epoch but {self._last_mean_pearson_n} in the previous one; its scale is not comparable between the two.")
        self._last_mean_pearson_n = n

    def on_validation_epoch_end(self, train, pl_module):
        if self.metrics_per_sample:
            for cls in self.metric_classes:
                metric_name = cls.__name__
                for data_description, metric_values in self.metric_values_dict[metric_name].items():
                    # log the mean
                    if len(metric_values) > 0:
                        # Pool every rank's raw per-sample values before averaging, rather than
                        # averaging each rank's own nanmean, so the logged value is the true mean
                        # over every sample seen this epoch (across all ranks), not a mean-of-means
                        # that implicitly weights ranks equally regardless of how much data each saw.
                        pooled_values = [v for rank_values in gather_across_ranks(metric_values) for v in rank_values]
                        mean_metric_value = float(np.nanmean(pooled_values))
                        # valid_values = [v for v in metric_values if not np.isnan(v)]
                        # if len(valid_values) == 0:
                        #     print(f"[Rank {train.global_rank}] WARNING: {metric_name} for {data_type} has all NaN values (n={len(metric_values)})")
                        pl_module.log(f"val/{metric_name}_mean_per_sample_{data_description}", mean_metric_value, prog_bar=True, sync_dist=False)
        if self.metrics_across_dataset:
            pearson_values = []
            for (metric_name, dataset_key, data_type), instance in self.metric_instances.items():
                # Pool every rank's accumulated sufficient statistics into one, then compute the
                # metric once over the true combined-epoch data, instead of averaging each rank's
                # independently-computed local result (not the same statistic when ranks see
                # unequal data, e.g. a dataset_key some ranks' shard doesn't contain this epoch).
                pooled = type(instance)()
                for rank_instance in gather_across_ranks(instance):
                    pooled.merge(rank_instance)
                result = pooled.compute().item()
                if data_type is not None:
                    log_key = f"val/{metric_name}_across_dataset_{dataset_key}_{data_type}"
                else:
                    log_key = f"val/{metric_name}_across_dataset_{dataset_key}_all"
                pl_module.log(log_key, result, prog_bar=True, sync_dist=False)
                if metric_name in PEARSON_CLASS_NAMES:
                    pearson_values.append(result)
            self._log_mean_pearson(pl_module, pearson_values)

        # clear per-sample accumulation for next epoch; metric_instances are reset
        # at epoch_start rather than here so state is inspectable after training ends
        self.metric_values_dict = defaultdict(dict)

@gin.configurable
class RepresentationVarianceExplainedByCpGLogger(Callback):
    """
    Logs how much of the variance of each sequence representation CpG density explains, at the active sites of the
    validation data.

    The model has two sequence representations that depend on the sequence alone: the conditional one, which is
    modulated by the conditioning state, and the unconditional one, which is not. For each of them this logs the
    fraction of the total variance of its features across the active sites that is explained by CpG density (see
    FeatureVarianceExplained): sum_h(r_h**2 * v_h) / sum_h(v_h), with r_h the correlation of feature h with CpG
    density and v_h its variance. Both are statistics over all validation positions pooled, which are accumulated
    in running sums, so no representation is stored.

    Active sites are the bins where the largest unmasked label of the `active_data_type` tasks of a batch's dataset
    is above `active_site_threshold`. Batches of datasets without tasks of that data type take no part. CpG
    density is that of the model's input sequence in bins of the model's total_stride.

    Logged at the end of each validation epoch (NaN where a value does not exist):
        rep/cond_rep_variance_explained_by_cpg: for the conditional representation.
        rep/uncond_rep_variance_explained_by_cpg: for the unconditional representation.
        rep/rep_variance_explained_by_cpg_ratio: the conditional value divided by the unconditional one.
        rep/cpg_active_bins: the number of active-site bins the values are computed from.
    A representation is NaN if the model has no layers for it (the representation would just be the sequence
    embedding), if its length does not match the labels' bins, or if no active site was seen.
    """

    REPRESENTATIONS = {
        'cond': ('conditional', 'capture_conditional_seq_rep', 'embeddings_to_conditional_seq_rep'),
        'uncond': ('unconditional', 'capture_unconditional_seq_rep', 'embeddings_to_unconditional_seq_rep'),
    }

    def __init__(self, active_data_type='ATAC-seq', active_site_threshold=15):
        super().__init__()
        self.active_data_type = active_data_type
        self.active_site_threshold = active_site_threshold
        self.statistics = {name: FeatureVarianceExplained() for name in self.REPRESENTATIONS}
        self._captured = {name: [] for name in self.REPRESENTATIONS}
        self._hook_handles = []
        self._unusable = set()

    def _representation_exists(self, pl_module, name):
        """Whether the model has layers for the representation (without them it is just the sequence embedding)."""
        return len(getattr(pl_module, self.REPRESENTATIONS[name][2])) > 0

    def _active_channels(self, pl_module, dataset_key):
        io_mappings_df = pl_module.get_io_mappings_df()
        dataset_df = io_mappings_df[(io_mappings_df['dataset_key'] == dataset_key) & (io_mappings_df['data_type'] == self.active_data_type)]
        return dataset_df['channel'].tolist()

    def on_validation_epoch_start(self, train, pl_module):
        for statistic in self.statistics.values():
            statistic.reset()
        # the model computes the representations in its forward pass; keep a reference to each variant's
        for name, (_, capture_attribute, _) in self.REPRESENTATIONS.items():
            if self._representation_exists(pl_module, name):
                capture_module = getattr(pl_module, capture_attribute)
                self._hook_handles.append(
                    capture_module.register_forward_hook(lambda module, inputs, output, name=name: self._captured[name].append(output.detach()))
                )

    def on_validation_batch_start(self, train, pl_module, batch, batch_idx, dataloader_idx=0):
        for captured in self._captured.values():
            captured.clear()

    def on_validation_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        captured = {name: reps for name, reps in self._captured.items() if len(reps) > 0}
        self._captured = {name: [] for name in self.REPRESENTATIONS}
        active_channels = self._active_channels(pl_module, batch['dataset_key'][0])
        if len(active_channels) == 0 or len(captured) == 0:
            return
        sequence = batch['sequence']
        targets = pl_module.targets_from_batch(batch)[:, :, active_channels, :]
        mask = pl_module.mask_from_batch(batch)[:, :, active_channels, :]
        for variant_idx in range(sequence.shape[1]):
            densities = pl_module.crop_targets(cpg_density(sequence[:, variant_idx], pl_module.total_stride))  # (N, bins)
            masked_targets = torch.where(mask[:, variant_idx], targets[:, variant_idx], torch.full_like(targets[:, variant_idx], float('-inf')))
            active = masked_targets.amax(dim=1) > self.active_site_threshold  # (N, bins)
            for name, reps in captured.items():
                if name in self._unusable or variant_idx >= len(reps):
                    continue
                rep = pl_module.crop_outputs(reps[variant_idx])  # (N, features, bins)
                if rep.shape[-1] != active.shape[-1]:
                    warnings.warn(
                        f"RepresentationVarianceExplainedByCpGLogger: the {self.REPRESENTATIONS[name][0]} representation has {rep.shape[-1]} bins but the labels "
                        f"have {active.shape[-1]}; its variance explained by CpG density is not computed."
                    )
                    self._unusable.add(name)
                    continue
                self.statistics[name].update(rep.permute(1, 0, 2)[:, active], densities[active])

    def on_validation_epoch_end(self, train, pl_module):
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []
        # pool the sums of every rank (each rank's shard of the validation data) before computing the values
        values = {}
        active_bins = 0
        for name in self.REPRESENTATIONS:
            pooled = FeatureVarianceExplained()
            for rank_statistic in gather_across_ranks(self.statistics[name].cpu()):
                pooled.merge(rank_statistic)
            exists = self._representation_exists(pl_module, name) and name not in self._unusable
            values[name] = pooled.variance_explained_by_variable if exists else float('nan')
            if exists:
                active_bins = max(active_bins, pooled.n)
        cond, uncond = values['cond'], values['uncond']
        ratio = cond / uncond if uncond == uncond and uncond != 0 else float('nan')  # NaN if either is NaN or uncond is 0
        pl_module.log("rep/cond_rep_variance_explained_by_cpg", cond, sync_dist=False)
        pl_module.log("rep/uncond_rep_variance_explained_by_cpg", uncond, sync_dist=False)
        pl_module.log("rep/rep_variance_explained_by_cpg_ratio", ratio, sync_dist=False)
        pl_module.log("rep/cpg_active_bins", float(active_bins), sync_dist=False)



@gin.configurable
class HaplotypeDifferentialMetricsLogger(Callback):
    """
    Logs how well the difference between the two haplotypes is predicted, for each validation dataset whose batches
    have two haplotypes (two variants), separately for each data type. The tasks of a data type are combined as
    described in HaplotypeDifferential, whose `min_counts` and `imbalance_threshold` are the parameters here;
    `min_counts_by_data_type` gives a different `min_counts` for some data types. The default threshold for RNA-seq is 32
    because its labels are counts per billion averaged over the 128 bp bin: one read adds only 0.6 to 5 (by library depth), so with
    5 the strong bins of the shallower libraries rest on one or two reads, whose haplotype is a coin flip. Batches
    with other numbers of variants take no part, so datasets without haplotypes log nothing. Masked positions take no
    part in any statistic. The values come from the predictions the validation step already makes, accumulated in
    running sums over all validation batches (pooled across ranks), so nothing is stored.

    Logged at the end of each validation epoch, for each such dataset_key and data_type, in the haplo group of the logger
    (not in val, which these would crowd):
        haplo/DifferentialPearson_across_dataset_<dataset_key>_<data_type>: the Pearson correlation between
            the true and the predicted differential (haplotype 1 minus haplotype 2), averaged over tasks.
        haplo/StrongDifferentialSignAccuracy_across_dataset_<dataset_key>_<data_type>: for the positions
            with strong allelic imbalance, the fraction with the predicted differential of the right sign.
        haplo/StrongDifferentialBins_across_dataset_<dataset_key>_<data_type>: the number of such positions.
    """

    def __init__(self, min_counts=5, imbalance_threshold=0.5, min_counts_by_data_type={'RNA-seq': 32}):
        super().__init__()
        self.min_counts = min_counts
        self.imbalance_threshold = imbalance_threshold
        self.min_counts_by_data_type = dict(min_counts_by_data_type)
        self.metrics = {}  # (dataset_key, data_type) -> HaplotypeDifferential

    def _new_metric(self, data_type):
        min_counts = self.min_counts_by_data_type.get(data_type, self.min_counts)
        return HaplotypeDifferential(min_counts=min_counts, imbalance_threshold=self.imbalance_threshold)

    def on_validation_epoch_start(self, train, pl_module):
        self.metrics = {}

    def on_validation_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        predictions = outputs["predictions"].detach()
        if predictions.shape[1] != 2:
            return
        dataset_key = batch['dataset_key'][0]
        targets = pl_module.targets_from_batch(batch)
        mask = pl_module.mask_from_batch(batch)
        io_mappings_df = pl_module.get_io_mappings_df()
        dataset_df = io_mappings_df[io_mappings_df['dataset_key'] == dataset_key]
        for data_type in dataset_df['data_type'].unique():
            if pl_module.data_types_subset is not None and data_type not in pl_module.data_types_subset:
                continue
            channels = dataset_df[dataset_df['data_type'] == data_type]['channel'].tolist()
            metric = self.metrics.setdefault((dataset_key, data_type), self._new_metric(data_type))
            metric.update(targets[..., channels, :], predictions[..., channels, :], mask[..., channels, :])

    def on_validation_epoch_end(self, train, pl_module):
        # pool the statistics of every rank (each rank's shard of the validation data) before computing the values
        pooled = {}
        for rank_metrics in gather_across_ranks({key: metric.cpu() for key, metric in self.metrics.items()}):
            for key, metric in rank_metrics.items():
                pooled.setdefault(key, self._new_metric(key[1])).merge(metric)
        for (dataset_key, data_type), metric in sorted(pooled.items()):
            description = f"across_dataset_{dataset_key}_{data_type}"
            pl_module.log(f"haplo/DifferentialPearson_{description}", metric.compute().item(), sync_dist=False)
            pl_module.log(f"haplo/StrongDifferentialSignAccuracy_{description}", metric.strong_sign_accuracy, sync_dist=False)
            pl_module.log(f"haplo/StrongDifferentialBins_{description}", float(metric.num_strong_bins), sync_dist=False)


class GPUMemoryLogger(Callback):
    def __init__(self, log_interval=10):
        super().__init__()
        self.log_interval = log_interval
    def on_train_batch_start(self, train, pl_module, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, train, pl_module, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() / 1e6  # MB
            if batch_idx % self.log_interval == 0:
                pl_module.log("memory/train_gpu_peak_MB", peak_mem, prog_bar=False)

    def on_validation_batch_start(self, train, pl_module, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_validation_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() / 1e6
            if batch_idx % self.log_interval == 0:
                pl_module.log("memory/train_gpu_peak_MB", peak_mem, prog_bar=False)

    def on_test_batch_start(self, train, pl_module, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_test_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() / 1e6
            if batch_idx % self.log_interval == 0:
                pl_module.log("memory/train_gpu_peak_MB", peak_mem, prog_bar=False)

class CPUMemoryLogger(Callback):
    def __init__(self, log_interval=10):
        super().__init__()
        self.log_interval = log_interval
        
    def on_train_batch_end(self, train, pl_module, outputs, batch, batch_idx):
        if batch_idx % self.log_interval == 0:
            mem = psutil.virtual_memory()
            pl_module.log("memory/train_cpu_memory_percent", mem.percent, prog_bar=False, sync_dist=False)
    
    def on_validation_batch_end(self, train, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx % self.log_interval == 0:
            mem = psutil.virtual_memory()
            pl_module.log("memory/val_cpu_memory_percent", mem.percent, prog_bar=False, sync_dist=False)

class SubmodulesGradientNormLogger(Callback):
    def __init__(self, submodule_names: list[str]):
        super().__init__()
        self.submodule_names = submodule_names
    def on_after_backward(self, train, pl_module):
        grad_norms = {}
        for name, param in pl_module.named_parameters():
            for submodule_name in self.submodule_names:
                if name.startswith(submodule_name) and param.grad is not None:
                    if submodule_name not in grad_norms:
                        grad_norms[submodule_name] = 0.0
                    grad_norms[submodule_name] += param.grad.data.norm(2).item() ** 2
        for submodule_name, norm_sq in grad_norms.items():
            grad_norm = norm_sq ** 0.5
            pl_module.log(f"train/grad_norm_{submodule_name}", grad_norm, prog_bar=False)

@gin.register
@gin.configurable
class HaplotypedPredLogger(Callback):
    def __init__(
        self,
        hp1_cpg_file: str,
        hp2_cpg_file: str,
        hp1_accessibility_file: str,
        hp2_accessibility_file: str,
        ref_genome_fasta : str,
        regions: list[tuple[str, int, int]],
        hp1_rna_file: str = None,
        hp2_rna_file: str = None,
        hp1_genome_fasta: str | None = None,
        hp2_genome_fasta: str | None = None,
        accessibility_outputs_slice: slice | list = [0],
        rna_outputs_slice: slice | list = [-1],
        log_stats: bool = True,
        upload_plots: bool = False,
        plot_methylation: bool = False,
        plot_rna: bool = False,
        methylation_exaggeration: float = 1.0,
        crop_for_accessibility: int = 0, # dummy, to support older gin configs for now
        label_bin_size: int = 128, # dummy, to support older gin configs for now
        ):
        super().__init__()
        self.hp1_cpg_file = hp1_cpg_file
        self.hp2_cpg_file = hp2_cpg_file
        self.hp1_accessibility_file = hp1_accessibility_file
        self.hp2_accessibility_file = hp2_accessibility_file
        self.hp1_rna_file = hp1_rna_file
        self.hp2_rna_file = hp2_rna_file
        self.genome = ref_genome_fasta
        if hp1_genome_fasta and hp2_genome_fasta:
            self.hp1_genome = hp1_genome_fasta
            self.hp2_genome = hp2_genome_fasta
        else:
            self.hp1_genome = self.genome
            self.hp2_genome = self.genome
        self.regions = regions
        self.accessibility_outputs_slice = accessibility_outputs_slice
        self.rna_outputs_slice = rna_outputs_slice
        self.log_stats = log_stats
        self.upload_plots = upload_plots
        self.plot_methylation = plot_methylation
        self.plot_rna = plot_rna
        self.methylation_exaggeration = methylation_exaggeration
        if not (os.path.exists(hp1_cpg_file) and os.path.exists(hp2_cpg_file) and os.path.exists(ref_genome_fasta)):
            raise ValueError("One of the provided haplotype-specific cpg bed files or reference genome fasta does not exist.")
        if (hp1_accessibility_file is not None) != (hp2_accessibility_file is not None):
            raise ValueError("Either both or neither haplotype-specific accessibility bed files must be provided.")
        if (hp1_accessibility_file is not None) and (not (os.path.exists(hp1_accessibility_file) and os.path.exists(hp2_accessibility_file))):
            raise ValueError("One of the provided haplotype-specific accessibility bed files does not exist.")

        self.input_to_methylation = nn.Sequential(
            EncodingSelector(encoding_str='interp-methyl-only'),
            nn.AvgPool1d(kernel_size=128),
        )

    def on_validation_epoch_end(self, train, pl_module) -> None:
        self.total_stride = pl_module.total_stride
        if train.is_global_zero:
            try:
                self._log_haplotype_predictions(train, pl_module)
            except Exception as e:
                print(f"[HaplotypedPredLogger] Failed to compute/log haplotype predictions this epoch: {e}. Continuing training without haplotype-specific logging for this epoch.")

    def _log_haplotype_predictions(self, train, pl_module) -> None:
        # Get the wandb Run (works when WandbLogger is enabled)
        run = getattr(getattr(train, "logger", None), "experiment", None)
        epoch = getattr(train, "current_epoch", -1)
        if run is not None and hasattr(run, "log"):
            images, hp1_pearsons, hp2_pearsons, differential_pearsons = [], [], [], []
            for chromosome, start, end in self.regions:
                (
                    hp1_accessibility_target,
                    hp2_accessibility_target,
                    hp1_accessibility_pred,
                    hp2_accessibility_pred,
                    hp1_methylation,
                    hp2_methylation,
                    hp1_pred_methylation,
                    hp2_pred_methylation,
                    hp1_rna_target,
                    hp2_rna_target,
                    hp1_rna_pred,
                    hp2_rna_pred,
                ) = self._compute_haplo_pred_stats(pl_module,chromosome,start,end)
                if hp1_pred_methylation is not None and hp2_pred_methylation is not None:
                    assert len(hp1_methylation) == len(hp2_methylation), f"methylation lengths do not match for {chromosome}:{start}-{end}"
                    pred_len = len(hp1_accessibility_pred)
                    methyl_len = len(hp1_methylation)
                    if methyl_len > pred_len:
                        crop_off_each_end = (methyl_len - pred_len) // 2
                        hp1_methylation = hp1_methylation[crop_off_each_end:crop_off_each_end+pred_len]
                        hp2_methylation = hp2_methylation[crop_off_each_end:crop_off_each_end+pred_len]
                    if len(hp1_pred_methylation) > pred_len:
                        # cropped independently of the methyl_len/pred_len offset above, since
                        # hp1_pred_methylation's length need not match hp1_methylation's length
                        pred_methyl_crop_off_each_end = (len(hp1_pred_methylation) - pred_len) // 2
                        hp1_pred_methylation = hp1_pred_methylation[pred_methyl_crop_off_each_end:pred_methyl_crop_off_each_end+pred_len]
                        hp2_pred_methylation = hp2_pred_methylation[pred_methyl_crop_off_each_end:pred_methyl_crop_off_each_end+pred_len]
                if self.upload_plots:
                    region_str = f"{chromosome}:{start}-{end}"
                    center_coord = (start + end) // 2
                    num_bins = len(hp1_accessibility_pred)
                    start_pos = center_coord - (num_bins * pl_module.total_stride) // 2
                    positions = start_pos + np.arange(num_bins) * pl_module.total_stride

                    # signal_ys = [hp1_pred, -hp2_pred]
                    # signal_keys = ["Haplo 1 Prediction", "Haplo 2 Prediction"]
                    # if hp1_target is not None:
                    #     signal_ys.extend([hp1_target, -hp2_target])
                    #     signal_keys.extend(["Haplo 1 Target", "Haplo 2 Target"])

                    # run.log({
                    #     f"haplo_{region_str}/signals": wandb.plot.line_series(
                    #         xs=positions,
                    #         ys=signal_ys,
                    #         keys=signal_keys,
                    #         title=f"{region_str} - Signals",
                    #         xname="Position (binned)"
                    #     ),
                    #     "epoch": epoch
                    # })

                    # diff_ys = [hp1_pred - hp2_pred]
                    # diff_keys = ["Haplo 1 - Haplo 2 Prediction"]
                    # if hp1_target is not None:
                    #     diff_ys.append(hp1_target - hp2_target)
                    #     diff_keys.append("Haplo 1 - Haplo 2 Target")
                        
                    # run.log({
                    #     f"haplo_{region_str}/differentials": wandb.plot.line_series(
                    #         xs=positions,
                    #         ys=diff_ys,
                    #         keys=diff_keys,
                    #         title=f"{region_str} - Differentials",
                    #         xname="Position (binned)"
                    #     ),
                    #     "epoch": epoch
                    # })

                    # if self.plot_methylation:
                    #     methyl_ys = [hp1_methylation, -hp2_methylation]
                    #     methyl_keys = ["Haplo 1 Methylation", "Haplo 2 Methylation"]
                    #     if hp1_target is not None:
                    #         methyl_ys.extend([hp1_pred_methylation, -hp2_pred_methylation])
                    #         methyl_keys.extend(["Haplo 1 Imputed Methylation", "Haplo 2 Imputed Methylation"])
                            
                    #     run.log({
                    #         f"haplo_{region_str}/methylation": wandb.plot.line_series(
                    #             xs=positions,
                    #             ys=methyl_ys,
                    #             keys=methyl_keys,
                    #             title=f"{region_str} - Methylation",
                    #             xname="Position (binned)"
                    #         ),
                    #         "epoch": epoch
                    #     })
                        
                    fig, axes = plt.subplots(4, 2, figsize=(30, 15), sharex=True)
                    fig.suptitle(f"{region_str}, epoch={epoch}")
                        
                    # Row 0: Accessibility
                    if hp1_accessibility_target is not None:
                        axes[0, 0].plot(positions, hp1_accessibility_target, label="Haplo 1 Target", color='blue', alpha=0.5)
                        axes[0, 0].plot(positions, -hp2_accessibility_target, label="Haplo 2 Target", color='orange', alpha=0.5)
                        axes[0, 0].set_ylabel("hp1,2\ntarget")
                    axes[0, 0].set_title(r'$\mathbf{GROUND\ TRUTH}$' + '\n\nTrue Accessibility')
                        
                    axes[0, 1].plot(positions, hp1_accessibility_pred, label="Haplo 1 Prediction", color='blue', alpha=0.5)
                    axes[0, 1].plot(positions, -hp2_accessibility_pred, label="Haplo 2 Prediction", color='orange', alpha=0.5)
                    axes[0, 1].set_ylabel("hp1,2\npred")
                    axes[0, 1].set_title(r'$\mathbf{PREDICTIONS}$' + '\n\nPredicted Accessibility')
                        
                    # Row 1: Differential Accessibility
                    if hp1_accessibility_target is not None:
                        axes[1, 0].plot(positions, hp1_accessibility_target - hp2_accessibility_target, label="Haplo 1 - Haplo 2 Target", color='green', alpha=0.5)
                        axes[1, 0].set_ylabel("hp1-hp2\ntarget")
                        axes[1, 0].set_title("True Differential Accessibility")
                        
                    axes[1, 1].plot(positions, hp1_accessibility_pred - hp2_accessibility_pred, label="Haplo 1 - Haplo 2 Prediction", color='green', alpha=0.5)
                    axes[1, 1].set_ylabel("hp1-2\npred")
                    axes[1, 1].set_title("Predicted Differential Accessibility")
                        
                    # Row 2: Methylation (only if plot_methylation is True)
                    if self.plot_methylation:
                        axes[2, 0].plot(positions, hp1_methylation, label="Haplo 1 Methylation", color='blue', alpha=0.5)
                        axes[2, 0].plot(positions, -hp2_methylation, label="Haplo 2 Methylation", color='orange', alpha=0.5)
                        axes[2, 0].set_ylabel("hp1,2\ntru methyl")
                        axes[2, 0].set_title("True Methylation")
                            
                        axes[2, 1].plot(positions, hp1_pred_methylation, label="Haplo 1 Imputed Methylation", color='blue', alpha=0.5)
                        axes[2, 1].plot(positions, -hp2_pred_methylation, label="Haplo 2 Imputed Methylation", color='orange', alpha=0.5)
                        axes[2, 1].set_ylabel("hp1/2\nimp methyl")
                        axes[2, 1].set_title("Imputed Methylation")

                    if self.plot_rna:
                        # Row 3: RNA
                        if hp1_rna_target is not None:
                            axes[3, 0].plot(positions, hp1_rna_target, label="Haplo 1 RNA Target", color='blue', alpha=0.5)
                            axes[3, 0].plot(positions, -hp2_rna_target, label="Haplo 2 RNA Target", color='orange', alpha=0.5)
                            axes[3, 0].set_ylabel("hp1,2\nRNA target")
                            axes[3, 0].set_title("True RNA Expression")
                            
                        if hp1_rna_pred is not None:
                            axes[3, 1].plot(positions, hp1_rna_pred, label="Haplo 1 RNA Prediction", color='blue', alpha=0.5)
                            axes[3, 1].plot(positions, -hp2_rna_pred, label="Haplo 2 RNA Prediction", color='orange', alpha=0.5)
                            axes[3, 1].set_ylabel("hp1,2\nRNA pred")
                            axes[3, 1].set_title("Predicted RNA Expression")
                        
                    # Set x-label only on bottom row
                    axes[-1, 0].set_xlabel("Position (binned)")
                    axes[-1, 1].set_xlabel("Position (binned)")
                        
                    fig.canvas.draw()  # guarantee the figure is rendered NOW
                    w, h = fig.canvas.get_width_height()
                    run.log({f"haplo/phased_plots_{region_str}": wandb.Image(fig, caption=f"epoch={epoch}"), "epoch": epoch})
                    plt.close(fig)
                if self.log_stats and (hp1_accessibility_target is not None):
                    # run.log({
                    #     f"haplo_{region_str}_haplo1_pearson": pearsonr(hp1_target, hp1_pred)[0],
                    #     f"haplo_{region_str}_haplo2_pearson": pearsonr(hp2_target, hp2_pred)[0],
                    #     f"haplo_{region_str}_haplo_differential_pearson": pearsonr(hp1_target - hp2_target, hp1_pred - hp2_pred)[0],
                    #     "epoch": epoch,
                    # })
                    hp1_pearsons.append(pearsonr(hp1_accessibility_target, hp1_accessibility_pred)[0])
                    hp2_pearsons.append(pearsonr(hp2_accessibility_target, hp2_accessibility_pred)[0])
                    differential_pearsons.append(pearsonr(hp1_accessibility_target - hp2_accessibility_target, hp1_accessibility_pred - hp2_accessibility_pred)[0])
            if self.log_stats and (hp1_accessibility_target is not None):
                run.log({
                    "haplo/haplo1_pearson": np.mean(hp1_pearsons),
                    "haplo/haplo2_pearson": np.mean(hp2_pearsons),
                    "haplo/haplo_differential_pearson": np.mean(differential_pearsons),
                    "epoch": epoch,
                })
        else:
            print("Wandb run not found, cannot upload.")

    def _compute_haplo_pred_stats(
        self,
        pl_module,
        chromosome: str,
        start: int,
        end: int,
    ):
        device = pl_module.device
        hp1_accessibility_target = pl_module.crop_targets(
                self._construct_target_tensor(
                genome_track_file=self.hp1_accessibility_file,
                chromosome=chromosome,
                start=start,
                end=end,
                device=device,
            )
        ).squeeze().cpu().numpy() if self.hp1_accessibility_file is not None else None
        hp2_accessibility_target = pl_module.crop_targets(
                self._construct_target_tensor(
                genome_track_file=self.hp2_accessibility_file,
                chromosome=chromosome,
                start=start,
                end=end,
                device=device,
            )
        ).squeeze().cpu().numpy() if self.hp2_accessibility_file is not None else None
        hp1_rna_target = pl_module.crop_targets(
                self._construct_target_tensor(
                genome_track_file=self.hp1_rna_file,
                chromosome=chromosome,
                start=start,
                end=end,
                device=device,
            )
        ).squeeze().cpu().numpy() if self.hp1_rna_file is not None else None
        hp2_rna_target = pl_module.crop_targets(
                self._construct_target_tensor(
                genome_track_file=self.hp2_rna_file,
                chromosome=chromosome,
                start=start,
                end=end,
                device=device,
            )
        ).squeeze().cpu().numpy() if self.hp2_rna_file is not None else None
        with Predictor(pl_module,supplemental_outputs = {"imputed_conditioning_state_rep","true_conditioning_state_rep"}) as predictor:
            hp1_output = predictor.predict_locus(
                chromosome,
                start,
                end,
                sequence_path=self.hp1_genome,
                methylation_paths=self.hp1_cpg_file,
                channel_subset = None,
                methylation_load_kwargs = {
                    'extend_cpg_sites':True,
                    'cpg_values_rescale':0.01,
                },
            )
            hp1_accessibility_pred = hp1_output["predictions"][:, self.accessibility_outputs_slice, :].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            hp1_rna_pred = hp1_output["predictions"][:, self.rna_outputs_slice, :].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            hp1_pred_methylation = hp1_output["imputed_conditioning_state_rep"].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            if hp1_pred_methylation.shape!=hp1_accessibility_pred.shape:
                hp1_pred_methylation = np.ones_like(hp1_accessibility_pred)
            hp1_methylation = hp1_output["true_conditioning_state_rep"].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            if hp1_methylation.shape!=hp1_accessibility_pred.shape:
                hp1_methylation = np.ones_like(hp1_accessibility_pred)
            hp2_output = predictor.predict_locus(
                chromosome,
                start,
                end,
                sequence_path=self.hp2_genome,
                methylation_paths=self.hp2_cpg_file,
                channel_subset = None,
                methylation_load_kwargs = {
                    'extend_cpg_sites':True,
                    'cpg_values_rescale':0.01,
                },
            )
            hp2_accessibility_pred = hp2_output["predictions"][:, self.accessibility_outputs_slice, :].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            hp2_rna_pred = hp2_output["predictions"][:, self.rna_outputs_slice, :].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            hp2_pred_methylation = hp2_output["imputed_conditioning_state_rep"].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            if hp2_pred_methylation.shape!=hp2_accessibility_pred.shape:
                hp2_pred_methylation = np.ones_like(hp2_accessibility_pred)
            hp2_methylation = hp2_output["true_conditioning_state_rep"].mean(dim=1, keepdim=True).squeeze().cpu().numpy()
            if hp2_methylation.shape!=hp2_accessibility_pred.shape:
                hp2_methylation = np.ones_like(hp2_accessibility_pred)
        if hp1_methylation is not None and hp2_methylation is not None and hp1_methylation.ndim>1 and hp2_methylation.ndim>1:
            hp1_methylation = hp1_methylation.mean(axis=0)
            hp2_methylation = hp2_methylation.mean(axis=0)
        if hp1_pred_methylation is not None and hp2_pred_methylation is not None and hp1_pred_methylation.ndim>1 and hp2_pred_methylation.ndim>1:
            hp1_pred_methylation = hp1_pred_methylation.mean(axis=0)
            hp2_pred_methylation = hp2_pred_methylation.mean(axis=0)
        return (
            hp1_accessibility_target,
            hp2_accessibility_target,
            hp1_accessibility_pred,
            hp2_accessibility_pred,
            hp1_methylation,
            hp2_methylation,
            hp1_pred_methylation,
            hp2_pred_methylation,
            hp1_rna_target,
            hp2_rna_target,
            hp1_rna_pred,
            hp2_rna_pred,
        )

    def _construct_target_tensor(
        self,
        genome_track_file,
        chromosome,
        start,
        end,
        device,
    ) -> torch.Tensor:
        accessibility_ratio, _ = self._load_track_from_file(
            genome_track_file=genome_track_file,
            motif="A,0",
            chromosome=chromosome,
            start=start,
            end=end,
            bin_size=self.total_stride,
        )
        return torch.tensor(
            accessibility_ratio,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0).unsqueeze(0)

    def _load_track_from_file(
        self,
        genome_track_file,
        motif,
        chromosome,
        start,
        end,
        bin_size=1,
        crop=0,
    ) -> np.ndarray:
        values = load_track(file_path=genome_track_file, contig=chromosome, start=start+crop, end=end-crop, nan_to_zero=True, bin_size=bin_size, motif=motif)
        return values, values != 0
