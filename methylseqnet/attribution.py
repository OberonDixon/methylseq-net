"""
Attributions of the model's predictions to its inputs for whole-dataset prediction (Predictor.predict_dataset / methylseqnet-predict),
saved in predictions.h5 next to the predictions.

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
from dataclasses import dataclass, field
from typing import Any, Type

import numpy as np
import torch
from captum.attr import Attribution, IntegratedGradients

from methylseqnet.transforms import InsertSyntheticCpG, LoaderTransform

SUPPORTED_INPUTS = ("conditioning_state",)
TARGET_MODES = ("data_type", "all")
ATTRIBUTION_KEY_PREFIX = "attribution_"
# arguments of attribute() that compute_batch_attributions sets itself
RESERVED_ATTRIBUTE_KWARGS = ("inputs", "baselines", "additional_forward_args", "target")


def default_baseline_transform():
    """Every CpG methylated at 0.95 and the sequence unchanged: the methylation baseline of the locus plots (which use 5 integration steps; the
    default here is 10)."""
    return InsertSyntheticCpG(center_window_size=-1, center_cpg_frac=0.95)


def default_attribution_kwargs():
    return {"n_steps": 10, "internal_batch_size": 1}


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

    def provenance(self, model, model_checkpoint):
        """How the attributions are computed, as HDF5 attributes for each attribution dataset."""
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
        raise ValueError(
            f"baseline_transform {type(config.baseline_transform).__name__} failed on a batch of shape (batch, variants, ...): {e}. "
            "Transforms that shuffle the sequence are not supported for whole-dataset attribution."
        ) from e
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
                largest = np.finfo(config.storage_dtype).max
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
