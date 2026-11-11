import pytest
import torch.nn as nn

from methylseqnet.predict import Predictor


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.crop_off_output = 64
        self.crop_off_conditioning_input = 0
        self.supplemental_predict_outputs = set()
        self.true_conditioning_state_weight = 1.0


def test_crop_overrides_are_applied():
    predictor = Predictor(model=_DummyModel(), device="cpu", crop_off_output=1280, crop_off_conditioning_input=128)
    assert predictor.model.crop_off_output == 1280
    assert predictor.model.crop_off_conditioning_input == 128


def test_crop_defaults_keep_model_settings():
    predictor = Predictor(model=_DummyModel(), device="cpu")
    assert predictor.model.crop_off_output == 64
    assert predictor.model.crop_off_conditioning_input == 0


def test_crop_override_zero_is_applied():
    predictor = Predictor(model=_DummyModel(), device="cpu", crop_off_output=0)
    assert predictor.model.crop_off_output == 0


def test_crop_override_rejects_negative():
    with pytest.raises(ValueError):
        Predictor(model=_DummyModel(), device="cpu", crop_off_output=-1)


def test_crop_override_conflicts_with_variable_input_length():
    with pytest.raises(ValueError):
        Predictor(model=_DummyModel(), device="cpu", remove_crop_for_variable_input_length=True, crop_off_output=1)
