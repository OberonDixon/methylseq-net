"""
Attributions of the model's predictions to its inputs. There are two paths:
    whole-dataset prediction (Predictor.predict_dataset / methylseqnet-predict): AttributionConfig and compute_batch_attributions
    single loci (Predictor.predict_locus / predict_from_tensors): find_peaks, build_attribution_baselines and locus_attributions,
        which attribute to both the sequence and the conditioning state

Whole-dataset prediction saves its attributions in predictions.h5 next to the predictions. The rest of this description is about that path.

Only attribution to the conditioning state (the methylation input) is supported. Each cell type's outputs depend only on its own
conditioning state (ConditionedSeqNN encodes and applies each state separately and keeps only that cell type's channels), so one backward
pass over the outputs of all cell types gives every cell type's attribution to its own state, with exactly zero in the other states.
The sequence is shared by all cell types, so attribution to it has no such separation, and it is not supported yet.

What is attributed (a "target group") is chosen by `targets`:
    'data_type': one group per data type of the dataset key (e.g. ATAC-seq, CAGE-seq), saved as attribution_conditioning_state_<data type>
    'all': one group of all the tasks, saved as attribution_conditioning_state_all
The scalar that integrated gradients attributes is the sum over output bins of the group's tasks, each weighted by 1/(number of the group's
tasks of its cell type), so a cell type with two tasks in the group counts as much as one with one.

Each group is saved as one dataset with the shape, dtype and compression of the 'methylation' dataset of the preprocessed input file:
(samples, variants, states, 3, length).
"""
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type, Set
import warnings

import captum
import numpy as np
import torch
from torch import nn
from captum.attr import Attribution, IntegratedGradients

from methylseqnet.peaks import selected_peaks_from_target
from methylseqnet.transforms import InsertSyntheticCpG, LoaderTransform, DinucShuffleSyntheticCpG

SUPPORTED_INPUTS = ("conditioning_state",)
TARGET_MODES = ("data_type", "all")
ATTRIBUTION_KEY_PREFIX = "attribution_"
# arguments of attribute() that compute_batch_attributions sets itself
RESERVED_ATTRIBUTE_KWARGS = ("inputs", "baselines", "additional_forward_args", "target")
# model settings that change what is predicted, or which output bins there are, recorded with the attributions
MODEL_SETTINGS = ("crop_off_output", "crop_off_conditioning_input", "interpolate_conditioning_state_location", "conditioning_operation")


def default_baseline_transform():
    """Every CpG methylated at 0.95 and the sequence unchanged: the methylation baseline of the locus plots (which use 5 integration steps; the
    default here is 10)."""
    return InsertSyntheticCpG(center_window_size=-1, center_cpg_frac=0.95)


def default_attribution_kwargs():
    return {"n_steps": 10, "internal_batch_size": 1}


def describe_transform(transform):
    """Name and settings of a loader transform, for provenance."""
    name = getattr(transform, "__name__", type(transform).__name__)
    return {"name": name, "parameters": getattr(transform, "__dict__", {})}


def code_version():
    """The git commit of this methylseqnet source and whether the package had uncommitted changes, 'unknown' outside a git checkout."""
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True, timeout=60,
        ).stdout.strip()
    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)  # not some other repository that happens to contain an installed copy
        return {"methylseqnet_commit": git("rev-parse", "HEAD"), "methylseqnet_uncommitted_changes": str(bool(git("status", "--porcelain", "--", ".")))}
    except (OSError, subprocess.SubprocessError):
        return {"methylseqnet_commit": "unknown", "methylseqnet_uncommitted_changes": "unknown"}


@dataclass
class AttributionConfig:
    """
    inputs: what to attribute to. Only 'conditioning_state' is supported (see the module docstring).
    targets: 'data_type' (one group per data type) or 'all' (one group of all tasks).
    baseline_transform: LoaderTransform that makes the baseline conditioning state from (sequence, conditioning state); called as
        transform(sequence, conditioning_state, target, mask) on batches of shape (batch, variants, ...) and its second output is the baseline.
        It must leave the sequence unchanged (transforms that shuffle the sequence are not supported: only the conditioning state is attributed).
    attribution_class: captum's IntegratedGradients or a subclass of it (other methods have not been made to work here).
    attribution_constructor_kwargs, attribution_kwargs: its constructor arguments, and arguments of its attribute() call (n_steps,
        internal_batch_size, ...). attribution_kwargs are added to the defaults (n_steps=10, internal_batch_size=1), so giving one keeps the other.
    freeze_parameters: switch off gradients of the model's parameters during the attribution (restored afterwards). Only the gradient with
        respect to the conditioning state is needed, but with trainable parameters autograd keeps the activations of the whole network, including
        the sequence trunk that does not depend on the conditioning state, for every integration step. A Borzoi model runs out of memory
        on a 32 GB GPU without this and needs about 5-8 GiB with it. The attributions agree either way to within the run-to-run noise of the GPU
        backward pass (about 1e-4 relative; repeating the same attribution does not give bit-identical numbers either).
    storage_dtype: dtype the attributions are stored as in predictions.h5. The preprocessed datasets store the conditioning state as float16.
    """
    inputs: str = "conditioning_state"
    targets: str = "data_type"
    baseline_transform: LoaderTransform = field(default_factory=default_baseline_transform)
    attribution_class: Type[Attribution] = IntegratedGradients
    attribution_constructor_kwargs: dict = field(default_factory=dict)
    attribution_kwargs: dict = field(default_factory=default_attribution_kwargs)
    freeze_parameters: bool = True
    storage_dtype: Any = np.float16

    def __post_init__(self):
        self.attribution_kwargs = {**default_attribution_kwargs(), **self.attribution_kwargs}
        self.validate()

    def validate(self):
        if self.inputs not in SUPPORTED_INPUTS:
            raise NotImplementedError(
                f"Attribution to '{self.inputs}' is not supported: only attribution to {list(SUPPORTED_INPUTS)} has been implemented and tested "
                f"for whole-dataset prediction."
            )
        if self.targets not in TARGET_MODES:
            raise ValueError(f"Unknown attribution targets '{self.targets}'; use one of {list(TARGET_MODES)}.")
        if not (isinstance(self.attribution_class, type) and issubclass(self.attribution_class, IntegratedGradients)):
            raise NotImplementedError(f"Only IntegratedGradients (or a subclass) is supported as attribution_class, got {self.attribution_class}.")
        for name in ("n_steps", "internal_batch_size"):
            value = self.attribution_kwargs.get(name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"attribution_kwargs['{name}'] must be a positive integer, got {value!r}.")
        if self.attribution_kwargs.get("return_convergence_delta"):
            raise NotImplementedError("return_convergence_delta is not supported: the convergence delta is not saved.")
        reserved = [name for name in RESERVED_ATTRIBUTE_KWARGS if name in self.attribution_kwargs]
        if reserved:
            raise ValueError(f"attribution_kwargs cannot set {reserved}; they are set by the attribution itself.")

    def check_model(self, model):
        """Raise if this model's predictions do not depend on the conditioning state, so there is nothing to attribute to it."""
        if math.isclose(model.true_conditioning_state_weight, 0.0, abs_tol=1e-12):
            raise ValueError(
                "Attribution to the conditioning state needs true_conditioning_state_weight > 0: at 0 the predictions are made from the "
                "conditioning state imputed from the sequence and do not depend on the given one."
            )

    def provenance(self, model, model_checkpoint, run_details=None):
        """
        How the attributions are computed, as HDF5 attributes for each attribution dataset: these settings, the model's settings that change
        the predictions, the code versions, and run_details (what only the caller knows, such as the input file and its transforms).
        Values of run_details that are not numbers or strings are stored as JSON.
        """
        def as_json(value):
            return json.dumps(value, default=repr, sort_keys=True)
        return {
            "attribution_method": self.attribution_class.__name__,
            "attribution_inputs": self.inputs,
            "attribution_targets": self.targets,
            "attribution_kwargs": as_json(self.attribution_kwargs),
            "attribution_constructor_kwargs": as_json(self.attribution_constructor_kwargs),
            "baseline_transform": type(self.baseline_transform).__name__,
            "baseline_transform_parameters": as_json(getattr(self.baseline_transform, "__dict__", {})),
            "target_definition": "sum over output bins of the group's tasks, each weighted by 1 / (number of the group's tasks of its cell type)",
            "true_conditioning_state_weight": float(model.true_conditioning_state_weight),
            "model_checkpoint": str(model_checkpoint),
            **{name: getattr(model, name, "unknown") for name in MODEL_SETTINGS},
            **code_version(),
            "torch_version": str(torch.__version__),
            "captum_version": str(captum.__version__),
            **{name: value if isinstance(value, (bool, int, float, str)) else as_json(value) for name, value in (run_details or {}).items()},
        }

    def dataset_options(self, provenance=None):
        """Options for the prediction writer's datasets of the attributions: the dtype, lzf compression and one chunk per sample, as in the
        preprocessed datasets, and the provenance (see provenance()) as dataset attributes."""
        options = {"dtype": self.storage_dtype, "compression": "lzf", "per_sample_chunks": True}
        if provenance:
            options["attrs"] = provenance
        return {ATTRIBUTION_KEY_PREFIX: options}


def attribution_key(inputs, group):
    return f"{ATTRIBUTION_KEY_PREFIX}{inputs}_{group}"


def target_groups(io_mappings_df, dataset_key, targets):
    """
    {group name: positions of the group's tasks among the dataset key's output channels}, in the order the model's predictions have them
    for this key (the order of the key's absolute channels, as ConditionedSeqNN.predict_step slices them).
    """
    rows = io_mappings_df[io_mappings_df["dataset_key"] == dataset_key].reset_index(drop=True)
    if len(rows) == 0:
        raise ValueError(f"Dataset key '{dataset_key}' has no tasks in the model's io_mappings.")
    if targets == "all":
        return {"all": np.arange(len(rows))}
    if targets == "data_type":
        return {data_type: rows.index[rows["data_type"] == data_type].to_numpy() for data_type in rows["data_type"].unique()}
    raise ValueError(f"Unknown attribution targets '{targets}'; use one of {list(TARGET_MODES)}.")


def group_weights(io_mappings_df, dataset_key, positions):
    """Weight per output channel of the dataset key: 1 / (number of the group's tasks of that channel's cell type) in the group, 0 outside."""
    rows = io_mappings_df[io_mappings_df["dataset_key"] == dataset_key].reset_index(drop=True)
    weights = np.zeros(len(rows), dtype=np.float32)
    for _, cell_type_rows in rows.iloc[positions].groupby("cell_type"):
        weights[cell_type_rows.index.to_numpy()] = 1.0 / len(cell_type_rows)
    return weights


def compute_batch_attributions(model, sequence, conditioning_state, dataset_key, config):
    """
    Attributions of the model's outputs to the conditioning state for a batch.

    sequence: (batch, variants, 4, length); conditioning_state: (batch, variants, states, 3, length), as ConditionedSeqNN.predict_step
    receives them. Returns {attribution_conditioning_state_<group>: tensor of shape (batch, variants, states, 3, length)} on the CPU in float32.
    """
    config.validate()
    config.check_model(model)
    if dataset_key == "all":
        raise NotImplementedError("Attribution is not supported for the combined dataset key 'all'; use the key of the dataset being predicted.")
    io_mappings_df = model.get_io_mappings_df()
    rows = io_mappings_df[io_mappings_df["dataset_key"] == dataset_key].reset_index(drop=True)
    output_channels = rows["absolute_channel"].tolist()
    groups = target_groups(io_mappings_df, dataset_key, config.targets)

    # the baseline may need the whole batch (it is a LoaderTransform), so make it once and take the variants from it
    try:
        baseline_sequence, baseline = config.baseline_transform(sequence, conditioning_state, torch.zeros(0), torch.zeros(0))[:2]
    except Exception as e:
        raise ValueError(f"baseline_transform {type(config.baseline_transform).__name__} failed on a batch of shape (batch, variants, ...): {e}") from e
    if not torch.equal(baseline_sequence.to(sequence.device), sequence):
        raise ValueError(
            f"baseline_transform {type(config.baseline_transform).__name__} changed the sequence. Only the conditioning state is attributed, "
            "so the baseline must keep the sequence: a baseline methylation for a different sequence would be at the wrong positions."
        )
    baseline = baseline.to(conditioning_state.device)

    saved_supplemental_outputs = model.supplemental_predict_outputs
    model.supplemental_predict_outputs = set()  # the many forward passes must not record supplemental outputs
    parameter_flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()] if config.freeze_parameters else []
    for parameter, _ in parameter_flags:
        parameter.requires_grad_(False)
    results = {}
    try:
        with torch.enable_grad():
            for group_name, positions in groups.items():
                weights = torch.tensor(group_weights(io_mappings_df, dataset_key, positions), device=conditioning_state.device)
                per_variant = []
                for variant_idx in range(sequence.shape[1]):
                    def weighted_output(state, variant_sequence):   # captum repeats the sequence to match the integration steps in a call
                        outputs = model(variant_sequence, state, dataset_key)
                        if outputs.shape[1] > len(output_channels):
                            outputs = outputs[:, output_channels, :]
                        return (outputs * weights[None, :, None]).sum(dim=(1, 2))

                    method = config.attribution_class(weighted_output, **config.attribution_constructor_kwargs)
                    state = conditioning_state[:, variant_idx].detach().clone().requires_grad_(True)
                    per_variant.append(method.attribute(
                        inputs=state, baselines=baseline[:, variant_idx], additional_forward_args=(sequence[:, variant_idx],),
                        **config.attribution_kwargs,
                    ).detach())
                result = torch.stack(per_variant, dim=1).cpu()
                largest = float(np.finfo(config.storage_dtype).max)  # as a numpy scalar, comparing would cast the other side to its dtype
                if not torch.isfinite(result).all() or result.abs().max().item() > largest:
                    raise ValueError(
                        f"Attributions of group '{group_name}' are not finite or exceed what {np.dtype(config.storage_dtype).name} can store "
                        f"(largest magnitude {result.abs().max().item():.3g}, limit {largest:.3g}); use a wider storage_dtype."
                    )
                results[attribution_key(config.inputs, group_name)] = result
    finally:
        for parameter, requires_grad in parameter_flags:
            parameter.requires_grad_(requires_grad)
        model.supplemental_predict_outputs = saved_supplemental_outputs
        model.hooked_supplemental_outputs.clear()
        model.hooked_activations.clear()
    return results


##############################################################################################################################
# Single-locus attributions (Predictor.predict_from_tensors)
##############################################################################################################################

def locus_attributions(
    model,
    sequence: torch.Tensor,           # (B, C, L)
    conditioning_state: torch.Tensor, # (B, states, C, L)
    sequence_baselines: list[torch.Tensor], # list of (B, C, L) tensors
    conditioning_baselines: list[torch.Tensor], # list of (B, states, C, L) tensors
    channel_subset: Set[int] | list[int] | None, # if not None, subset of output channels to attribute over (e.g., {0,2} to attribute over channels 0 and 2 and ignore channel 1)
    positions: torch.Tensor | None = None,  # (n_positions,) — integer indices, indexes L
    weights: torch.Tensor | None = None,    # (n_positions,) — same length as positions
    attribution_class: Type[Attribution] = IntegratedGradients,
    attribution_constructor_kwargs: dict = {},
    attribution_kwargs: dict = {},
) -> dict[str, torch.Tensor]:
    """
    Returns dict with 'sequence_attributions'      (B, C, L)
                and 'conditioning_state_attributions' (B, states, C, L)
    """
    if weights is not None and sum(weights) == 0:
        warnings.warn("All attribution weights are zero, skipping attribution computation and returning zero attributions.")
        return {
            'sequence_attributions': torch.zeros_like(sequence).detach().cpu(),
            'conditioning_state_attributions': torch.zeros_like(conditioning_state).detach().cpu(),
        }           

    if len(sequence_baselines) == 0 or len(conditioning_baselines) == 0:
        raise ValueError("Attribution baselines must be provided for both sequence and conditioning state.")

    sequence = sequence.requires_grad_(True)
    conditioning_state = conditioning_state.requires_grad_(True)

    saved_supplemental = model.supplemental_predict_outputs
    model.supplemental_predict_outputs = set()
    try:
        wrapper = make_attribution_wrapper(model, channel_subset, positions, weights)
        dl = attribution_class(wrapper,**attribution_constructor_kwargs)
        all_seq_attrs = []
        all_cond_attrs = []
        for sequence_baseline, conditioning_baseline in zip(sequence_baselines, conditioning_baselines):
            seq_attr, cond_attr = dl.attribute(
                inputs=(sequence, conditioning_state),
                baselines=(sequence_baseline, conditioning_baseline),
                **attribution_kwargs,
            )
            all_seq_attrs.append(seq_attr.detach().cpu())
            all_cond_attrs.append(cond_attr.detach().cpu())
        seq_attr = torch.stack(all_seq_attrs).mean(0)
        cond_attr = torch.stack(all_cond_attrs).mean(0)
    finally:
        model.supplemental_predict_outputs = saved_supplemental

    return {
        'sequence_attributions': seq_attr,
        'conditioning_state_attributions': cond_attr,
    }

def find_peaks(
    predictions,
    peak_threshold: float | None,
    min_peak_distance_bins: int = 128,
    weight_peaks_by_magnitude: bool = False,
):
    if peak_threshold is None:
        peak_positions = torch.arange(predictions.shape[-1], dtype=torch.int)
    else:
        peak_positions = torch.tensor(
            selected_peaks_from_target(
                target = predictions.mean(dim=1).squeeze(0).cpu().numpy(),
                peak_threshold = peak_threshold,
                min_peak_distance_bins = min_peak_distance_bins,
            ),
            dtype=torch.long,
        )
    if weight_peaks_by_magnitude:
        peak_weights = predictions.mean(dim=1).squeeze(0)[peak_positions]
    else:
        peak_weights = torch.ones_like(peak_positions, dtype=torch.float32)
    return peak_positions, peak_weights     

def build_attribution_baselines(
    sequence: torch.Tensor,           # (B, C, L)
    conditioning_state: torch.Tensor, # (B, states, C, L)
    attribution_baselines_per_sample: int = 1,
    attribution_baseline_transform: LoaderTransform | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if attribution_baseline_transform is not None:
        baseline_transform = attribution_baseline_transform
    else:
        baseline_transform = DinucShuffleSyntheticCpG(
            cpg_frac = 0.95,
        )
    sequence_baselines, conditioning_baselines = zip(*[
        baseline_transform(sequence, conditioning_state, torch.zeros(0), torch.zeros(0))[:2]
        for _ in range(attribution_baselines_per_sample)
    ])
    return sequence_baselines, conditioning_baselines

def make_attribution_wrapper(
    model,
    channel_subset: Set[int] | None = None,
    positions: torch.Tensor | None = None,  # (n_positions,) — integer indices
    weights: torch.Tensor | None = None,    # (n_positions,) — same length as positions
) -> nn.Module:
    class _Wrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, sequence, conditioning_state):
            preds = model(sequence, conditioning_state)
            if channel_subset is not None:
                track = preds[:, channel_subset, :].mean(dim=1)  # (B, L)
            else:
                track = preds.mean(dim=1)  # (B, L)
            if positions is not None:
                track = track[:, positions]  # (B, n_positions)
            if weights is not None:
                # weights should be (n_positions,), broadcasts to (B, n_positions)
                return (track * weights).sum(dim=-1)  # (B,)
            return track.sum(dim=-1)  # (B,)

    return _Wrapper(model).eval()

