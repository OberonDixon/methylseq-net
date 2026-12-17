"""StepPatienceEarlyStopping: the patience window is counted in optimizer steps, and survives a resume."""
import pytest
import torch

from methylseqnet.callbacks import StepPatienceEarlyStopping
from methylseqnet.train import create_callbacks


class StubStrategy:
    def reduce_boolean_decision(self, decision, all=True):
        return decision


class StubTrainer:
    """The attributes StepPatienceEarlyStopping reads off a Trainer."""

    def __init__(self):
        self.sanity_checking = False
        self.should_stop = False
        self.global_step = 0
        self.callback_metrics = {}
        self.strategy = StubStrategy()


def feed(callback, scores, steps_per_check, trainer=None):
    """Report one score per validation check, steps_per_check optimizer steps apart; returns (trainer, step it stopped at or None)."""
    trainer = trainer or StubTrainer()
    for i, score in enumerate(scores, start=1):
        trainer.global_step = i * steps_per_check
        trainer.callback_metrics[callback.monitor] = torch.tensor(score)
        callback.on_validation_end(trainer, None)
        if trainer.should_stop:
            return trainer, trainer.global_step
    return trainer, None


def test_patience_is_counted_in_steps_not_in_checks():
    """The same scores at two validation cadences stop after the same number of optimizer steps."""
    scores = [0.60] + [0.59] * 40          # one improvement, then a flat run
    stops = []
    for steps_per_check in (79, 250, 313):
        callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2500)
        _, stop = feed(callback, scores, steps_per_check)
        stops.append(stop)
        # stopped at the first check at or past 2500 steps after the improvement at steps_per_check
        assert stop == pytest.approx(2500 + steps_per_check, abs=steps_per_check)
    # a check-counting callback would have stopped these 79/250/313 steps apart; in steps they agree to within one check
    assert max(stops) - min(stops) < 313


def test_improvement_restarts_the_window():
    scores = [0.60, 0.59, 0.59, 0.61, 0.60, 0.60, 0.60, 0.60, 0.60]
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=1000)
    _, stop = feed(callback, scores, steps_per_check=250)
    assert callback.best_step == 1000                      # the 0.61 at check 4, 750 steps after the 0.60 at check 1
    assert stop == 2000                                    # 1000 steps after that, not 1000 after the first score


def test_min_mode_and_min_delta():
    """mode='min' improves downwards, and min_delta makes a too-small improvement not count."""
    losses = [0.20, 0.19, 0.189, 0.189, 0.189, 0.189]
    strict = StepPatienceEarlyStopping(monitor='val/loss', mode='min', patience_steps=750, min_delta=0.005)
    _, stop_strict = feed(strict, losses, steps_per_check=250)
    assert strict.best_score == pytest.approx(0.19) and strict.best_step == 500   # 0.189 is an improvement, but not by 0.005
    assert stop_strict == 1250

    loose = StepPatienceEarlyStopping(monitor='val/loss', mode='min', patience_steps=750, min_delta=0.0)
    _, stop_loose = feed(loose, losses, steps_per_check=250)
    assert loose.best_step == 750                                  # 0.189 counts, so the window starts later
    assert stop_loose == 1500


def test_nan_scores_do_not_reset_the_window():
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=500)
    _, stop = feed(callback, [0.60, float('nan'), float('nan'), float('nan')], steps_per_check=250)
    assert callback.best_score == pytest.approx(0.60)
    assert stop == 750


def test_sanity_check_is_ignored():
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=250)
    trainer = StubTrainer()
    trainer.sanity_checking = True
    trainer.global_step = 5000
    trainer.callback_metrics['val/mean_pearson'] = torch.tensor(0.1)
    callback.on_validation_end(trainer, None)
    assert callback.best_score is None and trainer.should_stop is False


def test_missing_monitor_warns_and_does_not_stop():
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=250)
    trainer = StubTrainer()
    trainer.global_step = 5000
    trainer.callback_metrics['val/loss'] = torch.tensor(0.2)
    with pytest.warns(UserWarning, match='was not logged'):
        callback.on_validation_end(trainer, None)
    assert trainer.should_stop is False


def test_state_survives_a_resume():
    """A requeue rebuilds the callback and loads its state, so the window keeps running from the earlier best."""
    before = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2000)
    feed(before, [0.60, 0.59, 0.59], steps_per_check=250)
    assert before.best_step == 250

    after = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2000)
    after.load_state_dict(before.state_dict())
    assert (after.best_score, after.best_step) == (before.best_score, before.best_step)
    trainer = StubTrainer()
    trainer.global_step = 750                             # resumed where the first run left off
    for score in [0.59] * 8:
        trainer.global_step += 250
        trainer.callback_metrics['val/mean_pearson'] = torch.tensor(score)
        after.on_validation_end(trainer, None)
        if trainer.should_stop:
            break
    assert trainer.global_step == 2250                    # 2000 steps after the best at step 250, not after the resume


def test_resume_with_a_different_monitor_starts_empty():
    saved = StepPatienceEarlyStopping(monitor='val/loss', mode='min', patience_steps=2000)
    feed(saved, [0.2, 0.19], steps_per_check=250)
    resumed = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2000)
    with pytest.warns(UserWarning, match='not comparable'):
        resumed.load_state_dict(saved.state_dict())
    assert resumed.best_score is None and resumed.best_step is None


def test_reset_on_train_start_clears_the_window_for_a_new_stage():
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2000, reset_on_train_start=True)
    feed(callback, [0.60, 0.59], steps_per_check=250)
    assert callback.best_step == 250
    callback.on_train_start(StubTrainer(), None)
    assert callback.best_score is None and callback.best_step is None


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        StepPatienceEarlyStopping(monitor='val/loss', mode='lower', patience_steps=100)
    with pytest.raises(ValueError):
        StepPatienceEarlyStopping(monitor='val/loss', mode='min', patience_steps=0)
    with pytest.raises(ValueError):
        StepPatienceEarlyStopping(monitor='val/loss', mode='min', patience_steps=100, min_delta=-0.1)


def test_create_callbacks_adds_it_only_when_asked(tmp_path):
    def early_stoppers(**kwargs):
        return [c for c in create_callbacks(model_dir=tmp_path, **kwargs) if isinstance(c, StepPatienceEarlyStopping)]

    assert early_stoppers() == []                                     # off by default
    (callback,) = early_stoppers(patience_steps=2500)
    assert (callback.monitor, callback.mode, callback.patience_steps, callback.min_delta) == ('val/mean_pearson', 'max', 2500, 0.0)
    (on_loss,) = early_stoppers(patience_steps=2500, checkpoint_monitor='val/loss')
    assert (on_loss.monitor, on_loss.mode) == ('val/loss', 'min')     # follows the checkpoint monitor
    (with_delta,) = early_stoppers(patience_steps=2500, patience_min_delta=0.002)
    assert with_delta.min_delta == 0.002
    (new_stage,) = early_stoppers(patience_steps=2500, starting_from_best=True)
    assert new_stage.reset_on_train_start is True                     # a stage that starts from the previous best resets the window
    (without_checkpoints,) = early_stoppers(patience_steps=2500, no_checkpoints=True)
    assert without_checkpoints.patience_steps == 2500                 # independent of checkpointing


# One real validation curve per setting, as mean Pearson per validation check: task40 (sandbox, 250 steps a check) and
# task36 (reproducibility config, 313 steps a check). Both peak late and plateau within the check-to-check noise.
TASK40 = [0.5998, 0.6310, 0.6501, 0.6590, 0.6634, 0.6658, 0.6707, 0.6794, 0.6813, 0.6733, 0.6784, 0.6743, 0.6825,
          0.6852, 0.6855, 0.6810, 0.6921, 0.6908, 0.6900, 0.6922, 0.6848, 0.6872, 0.6899, 0.6942, 0.6973, 0.6934, 0.6985]


def test_patience_2500_keeps_the_plateau_of_a_real_curve():
    """On task40's curve, 2500 steps of patience never fires before the end: the run improves too often to be cut short."""
    callback = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=2500)
    _, stop = feed(callback, TASK40, steps_per_check=250)
    assert stop is None
    assert callback.best_score == pytest.approx(max(TASK40))

    # a tight patience, by contrast, stops in the middle of the climb and gives up real performance
    tight = StepPatienceEarlyStopping(monitor='val/mean_pearson', mode='max', patience_steps=500)
    _, tight_stop = feed(tight, TASK40, steps_per_check=250)
    assert tight_stop == 2750
    assert max(TASK40) - tight.best_score > 0.015
