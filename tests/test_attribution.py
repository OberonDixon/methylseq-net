"""
Attributions of predictions to the conditioning state in whole-dataset prediction (methylseqnet/attribution.py).

The model here is a stub whose output channel c, of cell type k, is  coef[c] * (m0 + 2 * m1 + m2**2)  of that cell type's own conditioning
state m = conditioning_state[:, k] (three channels, per position), so the integrated gradients, which are exact for polynomials at 10 steps,
are known in closed form: coef[c] * ((x0 - b0), 2 * (x1 - b1), (x2**2 - b2**2)) for input x and baseline b.
"""
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn as nn
from captum.attr import DeepLift

from methylseqnet.attribution import AttributionConfig, ATTRIBUTION_KEY_PREFIX, compute_batch_attributions, find_peaks, group_weights, target_groups
from methylseqnet.dataset import CompositeDataset
from methylseqnet.layers import ZeroChannels
from methylseqnet.model import ConditionedSeqNN
from test_dataset_views import ATLAS, LENGTH, StubDataset, make_model

# the 'atlas' key of make_model: absolute channels 0 (Acinar ATAC), 1 (Adipocyte ATAC), 2 (Adipocyte CAGE); cell types 0 = Acinar, 1 = Adipocyte
COEF = torch.tensor([1.0, 2.0, 3.0] + [0.0] * 6)
STATE_OF_CHANNEL = {0: 0, 1: 1, 2: 1}
BASELINE_LEVEL = 0.25


def make_attribution_model():
    model = make_model()
    model.weight = torch.nn.Parameter(torch.ones(1))  # something for attribution to freeze and give back
    model.supplemental_predict_outputs = set()
    model.predict_extra_outputs = None
    model.true_conditioning_state_weight = 1.0

    def forward(sequence, conditioning_state, dataset_key):
        out = torch.zeros(sequence.shape[0], model.out_tracks, conditioning_state.shape[-1])
        for channel, state in STATE_OF_CHANNEL.items():
            m = conditioning_state[:, state]
            out[:, channel] = COEF[channel] * (m[:, 0] + 2 * m[:, 1] + m[:, 2] ** 2)
        return out

    model.forward = forward
    return model


def constant_baseline(sequence, conditioning_state, target, mask):
    return sequence, torch.full_like(conditioning_state, BASELINE_LEVEL), target, mask


def make_config(**kwargs):
    return AttributionConfig(baseline_transform=constant_baseline, **kwargs)


def make_inputs(batch=2, variants=1):
    generator = torch.Generator().manual_seed(0)
    return torch.zeros(batch, variants, 4, LENGTH), torch.rand(batch, variants, 2, 3, LENGTH, generator=generator)  # 2 states in the atlas key


def expected_attribution(conditioning_state, channel_weights):
    """Exact attribution to every state, given each output channel's weight (bins map one to one onto positions here)."""
    x, b = conditioning_state, BASELINE_LEVEL
    per_unit = torch.stack([x[..., 0, :] - b, 2 * (x[..., 1, :] - b), x[..., 2, :] ** 2 - b ** 2], dim=-2)  # per unit of coef
    expected = torch.zeros_like(x)
    for channel, weight in channel_weights.items():
        state = STATE_OF_CHANNEL[channel]
        expected[..., state, :, :] += weight * COEF[channel] * per_unit[..., state, :, :]
    return expected


def test_groups_weights_and_config():
    df = make_attribution_model().get_io_mappings_df()
    groups = target_groups(df, "atlas", "data_type")
    assert {k: v.tolist() for k, v in groups.items()} == {"ATAC-seq": [0, 1], "CAGE-seq": [2]}
    assert list(target_groups(df, "atlas", "all")) == ["all"]
    # a cell type with two tasks in the group counts as much as one with one
    assert group_weights(df, "atlas", groups["ATAC-seq"]).tolist() == [1.0, 1.0, 0.0]
    assert group_weights(df, "atlas", target_groups(df, "atlas", "all")["all"]).tolist() == [1.0, 0.5, 0.5]
    # only the conditioning state is supported, the rest of the config is checked, and the defaults
    with pytest.raises(NotImplementedError, match="sequence"):
        AttributionConfig(inputs="sequence")
    with pytest.raises(ValueError, match="targets"):
        AttributionConfig(targets="task")
    config = AttributionConfig()
    assert (config.inputs, config.targets, config.attribution_kwargs["n_steps"]) == ("conditioning_state", "data_type", 10)
    assert config.baseline_transform.center_cpg_frac == 0.95 and config.baseline_transform.window_size == -1
    assert config.dataset_options()[ATTRIBUTION_KEY_PREFIX] == {"dtype": np.float16, "compression": "lzf", "per_sample_chunks": True}


@pytest.mark.parametrize("variants", [1, 2])
def test_attributions_match_the_exact_values_per_data_type_and_for_all(variants):
    model = make_attribution_model()
    sequence, conditioning_state = make_inputs(variants=variants)
    by_type = compute_batch_attributions(model, sequence, conditioning_state, "atlas", make_config())
    assert set(by_type) == {"attribution_conditioning_state_ATAC-seq", "attribution_conditioning_state_CAGE-seq"}
    torch.testing.assert_close(by_type["attribution_conditioning_state_ATAC-seq"], expected_attribution(conditioning_state, {0: 1.0, 1: 1.0}), rtol=1e-5, atol=1e-6)
    cage = by_type["attribution_conditioning_state_CAGE-seq"]
    torch.testing.assert_close(cage, expected_attribution(conditioning_state, {2: 1.0}), rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(cage[:, :, 0]) == 0  # only Adipocyte (state 1) has a CAGE task: Acinar's state gets exactly nothing
    # 'all': Acinar's one task with weight 1, Adipocyte's two tasks with weight 1/2 each
    everything = compute_batch_attributions(model, sequence, conditioning_state, "atlas", make_config(targets="all"))
    torch.testing.assert_close(
        everything["attribution_conditioning_state_all"], expected_attribution(conditioning_state, {0: 1.0, 1: 0.5, 2: 0.5}), rtol=1e-5, atol=1e-6)
    with pytest.raises(NotImplementedError, match="'all'"):
        compute_batch_attributions(model, sequence, conditioning_state, "all", make_config())


def test_predict_step_adds_attributions_and_leaves_the_rest_alone():
    model = make_attribution_model()
    model.supplemental_predict_outputs = {"cpg_density"}  # recorded by the real forward only; here it has to be left as it was
    sequence, conditioning_state = make_inputs(variants=1)
    batch = {"sequence": sequence, "conditioning_state": conditioning_state, "specifier": ["a", "b"], "dataset_key": ["atlas"] * 2}
    plain = model.predict_step(batch, 0)
    model.predict_extra_outputs = partial(compute_batch_attributions, config=make_config())
    result = model.predict_step(batch, 0)
    assert set(result) == {"predictions", "specifier", "attribution_conditioning_state_ATAC-seq", "attribution_conditioning_state_CAGE-seq"}
    assert torch.equal(result["predictions"], plain["predictions"]) and result["specifier"] == plain["specifier"]
    assert result["attribution_conditioning_state_ATAC-seq"].shape == (2, 1, 2, 3, LENGTH)  # batch, variants, states, 3, length
    assert model.supplemental_predict_outputs == {"cpg_density"} and model.hooked_supplemental_outputs == {}
    assert model.weight.requires_grad  # frozen during the attribution, given back after
    unfrozen = make_config(freeze_parameters=False)
    model.predict_extra_outputs = partial(compute_batch_attributions, config=unfrozen)
    assert torch.equal(model.predict_step(batch, 0)["attribution_conditioning_state_ATAC-seq"], result["attribution_conditioning_state_ATAC-seq"])


def test_attribution_through_a_real_model_with_any_internal_batch_size():
    """A tiny randomly initialised ConditionedSeqNN: its forward needs the sequence and the conditioning state to have the same batch size."""
    torch.manual_seed(0)
    model = ConditionedSeqNN(
        sequence_encoder=[partial(nn.AvgPool1d, kernel_size=4)],
        conditioning_state_encoder=[partial(nn.Conv1d, 7, 3, kernel_size=4, stride=4), nn.Softplus],
        embeddings_to_unconditional_seq_rep=[ZeroChannels], embeddings_to_conditional_seq_rep=[ZeroChannels], output_head=[],
        conditioning_operation="keep_modulator", out_tracks=3, total_stride=4,
    )
    model.set_io_mappings(CompositeDataset({"atlas": StubDataset(ATLAS)}).get_io_mappings_str())
    model.eval()
    generator = torch.Generator().manual_seed(1)
    sequence = torch.rand(2, 1, 4, 32, generator=generator)
    conditioning_state = torch.rand(2, 1, 2, 3, 32, generator=generator)
    one_at_a_time = compute_batch_attributions(model, sequence, conditioning_state, "atlas", make_config(attribution_kwargs={"n_steps": 6}))
    for kwargs in ({"n_steps": 6, "internal_batch_size": 4}, {"n_steps": 6, "internal_batch_size": None}):
        batched = compute_batch_attributions(model, sequence, conditioning_state, "atlas", make_config(attribution_kwargs=kwargs))
        for key, value in one_at_a_time.items():
            torch.testing.assert_close(batched[key], value, rtol=1e-4, atol=1e-6)
    cage = one_at_a_time["attribution_conditioning_state_CAGE-seq"]
    assert torch.count_nonzero(cage[:, :, 0]) == 0 and torch.count_nonzero(cage[:, :, 1]) > 0


def test_unsupported_settings_are_rejected_and_settings_are_recorded():
    # giving some attribute() arguments keeps the other defaults
    assert AttributionConfig(attribution_kwargs={"n_steps": 4}).attribution_kwargs == {"n_steps": 4, "internal_batch_size": 1}
    for kwargs, error in (
        (dict(attribution_class=DeepLift), NotImplementedError),
        (dict(attribution_kwargs={"return_convergence_delta": True}), NotImplementedError),
        (dict(attribution_kwargs={"n_steps": 0}), ValueError),
        (dict(attribution_kwargs={"baselines": 0}), ValueError),
    ):
        with pytest.raises(error):
            AttributionConfig(**kwargs)
    model = make_attribution_model()
    inputs = make_inputs()

    def shuffled_sequence_baseline(sequence, conditioning_state, target, mask):
        return sequence + 1, torch.zeros_like(conditioning_state), target, mask

    with pytest.raises(ValueError, match="changed the sequence"):
        compute_batch_attributions(model, *inputs, "atlas", AttributionConfig(baseline_transform=shuffled_sequence_baseline))
    with torch.no_grad():
        model.weight.fill_(1.0)
    forward = model.forward
    model.forward = lambda *args: forward(*args) * 1e8  # attributions too large for float16
    with pytest.raises(ValueError, match="float16"):
        compute_batch_attributions(model, *inputs, "atlas", make_config())
    model.true_conditioning_state_weight = 0.0
    with pytest.raises(ValueError, match="true_conditioning_state_weight"):
        compute_batch_attributions(model, *inputs, "atlas", make_config())
    model.true_conditioning_state_weight = 0.5
    provenance = make_config().provenance(model, "some/checkpoint.ckpt")
    assert provenance["true_conditioning_state_weight"] == 0.5 and provenance["model_checkpoint"] == "some/checkpoint.ckpt"
    assert provenance["baseline_transform"] == "function" and '"n_steps": 10' in provenance["attribution_kwargs"]
    assert make_config().dataset_options(provenance)[ATTRIBUTION_KEY_PREFIX]["attrs"] == provenance
    run_details = {"dataset_key": "atlas", "dataset_files": ["a.h5"], "restrict_to_dataset_tasks": False}
    provenance = make_config().provenance(model, "some/checkpoint.ckpt", run_details)
    assert provenance["dataset_files"] == '["a.h5"]' and provenance["restrict_to_dataset_tasks"] is False
    assert provenance["crop_off_output"] == "unknown"  # the stub model has no crop settings
    assert provenance["captum_version"] and provenance["methylseqnet_commit"]


@pytest.mark.parametrize("distance", [4, 16])
def test_find_peaks_uses_the_requested_peak_distance(distance):
    predictions = torch.zeros(1, 2, 40)
    predictions[..., [2, 8, 30]] = 20.0
    positions, weights = find_peaks(predictions, peak_threshold=10, min_peak_distance_bins=distance)
    assert positions.tolist() == ([2, 8, 30] if distance == 4 else [2, 30]) and len(weights) == len(positions)
