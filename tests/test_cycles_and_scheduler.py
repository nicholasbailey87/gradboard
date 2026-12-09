import copy
import math

import pytest
import torch

from gradboard.cycles import Cycle, CycleProduct, CycleSequence
from gradboard.scheduler import PASS


# ---------------------------------------------------------------------------
# Cycle: exact steps_per_epoch and drop_last handling
# ---------------------------------------------------------------------------


def test_cycle_drop_last_false_divisible_exact():
    cycle = Cycle("half_cosine", training_examples=100, epochs=5, batch_size=10)
    assert cycle.steps_per_epoch == 10
    assert cycle.total_steps == 50
    assert len(cycle) == 50
    assert cycle.t_0 == 50


def test_cycle_drop_last_false_non_divisible_uses_ceil():
    cycle = Cycle("half_cosine", training_examples=105, epochs=5, batch_size=10)
    assert cycle.steps_per_epoch == 11
    assert cycle.total_steps == 55
    assert len(cycle) == 55


def test_cycle_drop_last_false_smaller_than_batch_size():
    cycle = Cycle("half_cosine", training_examples=5, epochs=3, batch_size=10)
    assert cycle.steps_per_epoch == 1
    assert cycle.total_steps == 3


def test_cycle_drop_last_true_divisible_and_non_divisible():
    c_div = Cycle(
        "half_cosine",
        training_examples=100,
        epochs=5,
        batch_size=10,
        drop_last=True,
    )
    assert c_div.steps_per_epoch == 10
    assert c_div.total_steps == 50

    c_rem = Cycle(
        "half_cosine",
        training_examples=105,
        epochs=5,
        batch_size=10,
        drop_last=True,
    )
    assert c_rem.steps_per_epoch == 10
    assert c_rem.total_steps == 50


def test_cycle_drop_last_true_zero_steps_raises():
    with pytest.raises(ValueError, match="steps per epoch"):
        Cycle(
            "half_cosine",
            training_examples=5,
            epochs=3,
            batch_size=10,
            drop_last=True,
        )


def test_cycle_explicit_steps_per_epoch_without_examples_or_batch_size():
    cycle = Cycle("half_cosine", epochs=4, steps_per_epoch=25, t_0=2, t_mult=2.0)
    assert cycle.training_examples is None
    assert cycle.batch_size is None
    assert cycle.steps_per_epoch == 25
    assert cycle.total_steps == 100
    assert cycle.t_0 == 50
    # Ensure evaluation across the entire schedule works without error.
    values = [cycle(s) for s in range(len(cycle))]
    assert len(values) == 100
    assert all(0.0 <= v <= 1.0 for v in values)


@pytest.mark.parametrize("bad_steps", [0, -1, -10, 2.5, True, False])
def test_cycle_invalid_steps_per_epoch_raises(bad_steps):
    with pytest.raises(ValueError, match="steps_per_epoch"):
        Cycle("half_cosine", epochs=4, steps_per_epoch=bad_steps)


def test_cycle_validation_errors():
    with pytest.raises(ValueError, match="epochs"):
        Cycle("half_cosine", training_examples=100, epochs=0, batch_size=10)
    with pytest.raises(ValueError, match="epochs"):
        Cycle("half_cosine", epochs=None, steps_per_epoch=10)
    with pytest.raises(ValueError, match="training_examples and batch_size"):
        Cycle("half_cosine", epochs=4)
    with pytest.raises(ValueError, match="training_examples"):
        Cycle("half_cosine", training_examples=0, epochs=4, batch_size=10)
    with pytest.raises(ValueError, match="batch_size"):
        Cycle("half_cosine", training_examples=100, epochs=4, batch_size=0)
    with pytest.raises(ValueError, match="t_0"):
        Cycle("half_cosine", epochs=4, steps_per_epoch=10, t_0=0)


def test_cycle_positional_call_compatibility():
    cycle = Cycle("ascent", 100, 4, 25, 2, 1.0, 0.5, 0.1, 0.9, False)
    assert cycle.steps_per_epoch == 4
    assert cycle.total_steps == 16
    assert cycle.t_0 == 8
    assert cycle.low == 0.1
    assert cycle.high == 0.9
    assert cycle.reflect is False
    assert cycle(0) == pytest.approx(0.1)


def test_cycle_product_and_sequence_with_steps_per_epoch_and_drop_last():
    c1 = Cycle("half_cosine", epochs=4, steps_per_epoch=10)
    c2 = Cycle("ascent", epochs=2, steps_per_epoch=10)
    prod = CycleProduct([c1, c2])
    assert len(prod) == 40
    assert prod.steps_per_epoch == 10
    assert prod(0) == pytest.approx(c1(0) * c2(0))

    c3 = Cycle("ascent", training_examples=35, epochs=2, batch_size=10, drop_last=True)
    c4 = Cycle(
        "half_cosine", training_examples=35, epochs=3, batch_size=10, drop_last=True
    )
    seq = CycleSequence([c3, c4])
    assert len(seq) == 2 * 3 + 3 * 3
    assert seq(0) == pytest.approx(c3(0))
    assert seq(len(c3)) == pytest.approx(c4(0))


# ---------------------------------------------------------------------------
# PASS: load_state_dict LR restoration and finished/final-step semantics
# ---------------------------------------------------------------------------


def _make_model_optimiser_scheduler(
    schedule,
    group_lrs=(1e-3, 3e-4),
    cool_point_multiplier=0.0,
):
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.Linear(4, 2),
    )
    optimiser = torch.optim.AdamW(
        [
            {
                "params": list(model[0].parameters()),
                "lr": group_lrs[0],
                "weight_decay": 0.01,
            },
            {
                "params": list(model[1].parameters()),
                "lr": group_lrs[1],
                "weight_decay": 0.0,
            },
        ]
    )
    scheduler = PASS(
        schedule,
        model,
        optimiser,
        range_test=False,
        cool_point_multiplier=cool_point_multiplier,
    )
    return model, optimiser, scheduler


@pytest.mark.parametrize("resume_step", [1, 12, 25, 60, 99])
def test_pass_load_state_dict_preserves_resumed_lr_across_param_groups(resume_step):
    schedule = CycleSequence(
        [
            Cycle("ascent", epochs=2, steps_per_epoch=10, low=0.0, high=1.0),
            Cycle("half_cosine", epochs=8, steps_per_epoch=10, low=0.1, high=1.0),
        ]
    )
    assert len(schedule) == 100

    group_lrs = (2e-3, 5e-4)
    _, opt1, sched1 = _make_model_optimiser_scheduler(
        schedule, group_lrs=group_lrs, cool_point_multiplier=0.0
    )

    # Step-0 LR during warmup is 0.0.
    assert [g["lr"] for g in opt1.param_groups] == pytest.approx([0.0, 0.0])

    for _ in range(resume_step):
        sched1.step()

    expected_lrs = [g["lr"] for g in opt1.param_groups]
    assert all(lr > 0.0 for lr in expected_lrs)
    state = copy.deepcopy(sched1.state_dict())

    # Fresh scheduler starts at step 0 with different initial LRs and cool_point.
    _, opt2, sched2 = _make_model_optimiser_scheduler(
        schedule, group_lrs=(9e-1, 9e-1), cool_point_multiplier=0.5
    )
    sched2.load_state_dict(state)

    assert sched2.step_count == resume_step
    assert sched2.cool_point_multiplier == 0.0
    assert [g["lr"] for g in opt2.param_groups] == pytest.approx(
        expected_lrs, rel=1e-12
    )

    # Continuing to step after resume stays lockstep with the unbroken scheduler.
    sched1.step()
    sched2.step()
    assert sched2.step_count == sched1.step_count
    assert [g["lr"] for g in opt2.param_groups] == pytest.approx(
        [g["lr"] for g in opt1.param_groups], rel=1e-12
    )


def test_pass_reaches_final_step_and_finishes_cleanly():
    schedule = Cycle("half_cosine", epochs=1, steps_per_epoch=5, low=0.1, high=1.0)
    base_lr = 1e-2
    _, opt, sched = _make_model_optimiser_scheduler(
        schedule, group_lrs=(base_lr, base_lr / 2), cool_point_multiplier=0.0
    )

    observed_lrs = []
    for step_idx in range(len(schedule)):
        assert not sched.finished
        assert sched.step_count == step_idx
        observed_lrs.append(opt.param_groups[0]["lr"])
        sched.step()

    assert sched.finished
    assert sched.step_count == len(schedule)

    expected_lrs = [base_lr * schedule(i) for i in range(len(schedule))]
    assert observed_lrs == pytest.approx(expected_lrs, rel=1e-12)
    # Specifically verify the final step's LR differs from step T-2 and was reached.
    assert observed_lrs[-1] == pytest.approx(base_lr * schedule(4), rel=1e-12)
    assert observed_lrs[-1] != pytest.approx(observed_lrs[-2], rel=1e-3)

    # Calling step() or accessing _schedule_multiplier after finished is a safe no-op.
    final_lr = opt.param_groups[0]["lr"]
    assert sched._schedule_multiplier == pytest.approx(schedule(4))
    sched.step()
    assert sched.step_count == len(schedule)
    assert opt.param_groups[0]["lr"] == pytest.approx(final_lr)


def test_pass_single_step_schedule():
    schedule = Cycle("ascent", epochs=1, steps_per_epoch=1, low=0.2, high=1.0)
    _, opt, sched = _make_model_optimiser_scheduler(
        schedule, group_lrs=(1e-2, 5e-3), cool_point_multiplier=0.0
    )
    assert not sched.finished
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2 * schedule(0))
    sched.step()
    assert sched.finished
    assert sched.step_count == 1


# ---------------------------------------------------------------------------
# PASS: no deep-copying of parameter tensors in original_param_groups
# ---------------------------------------------------------------------------


class _NoDeepCopyParameter(torch.nn.Parameter):
    def __deepcopy__(self, memo):
        raise AssertionError("Parameter tensor must not be deep-copied by PASS")


def test_pass_does_not_deepcopy_parameters_into_original_param_groups_or_state_dict():
    schedule = Cycle("half_cosine", epochs=2, steps_per_epoch=5)
    weight = _NoDeepCopyParameter(torch.randn(3, 3))
    bias = _NoDeepCopyParameter(torch.randn(3))
    model = torch.nn.Module()
    model.register_parameter("weight", weight)
    model.register_parameter("bias", bias)

    optimiser = torch.optim.SGD(
        [
            {"params": [weight], "lr": 1e-2, "momentum": 0.9},
            {"params": [bias], "lr": 5e-3, "momentum": 0.0},
        ]
    )

    # Construction and state_dict() must not trigger __deepcopy__ on parameters.
    scheduler = PASS(schedule, model, optimiser, range_test=False)
    state = scheduler.state_dict()

    for container in (scheduler.original_param_groups, state["original_param_groups"]):
        assert len(container) == 2
        for group in container:
            assert "params" not in group
            assert not any(isinstance(v, torch.Tensor) for v in group.values())

    assert scheduler.original_param_groups[0]["lr"] == 1e-2
    assert scheduler.original_param_groups[0]["momentum"] == 0.9
    assert scheduler.original_param_groups[1]["lr"] == 5e-3

    # Mutating optimiser.param_groups later must not mutate original_param_groups.
    optimiser.param_groups[0]["lr"] = 999.0
    assert scheduler.original_param_groups[0]["lr"] == 1e-2


def test_pass_load_state_dict_legacy_checkpoint_with_params():
    schedule = CycleSequence(
        [
            Cycle("ascent", epochs=1, steps_per_epoch=10, low=0.0, high=1.0),
            Cycle("half_cosine", epochs=1, steps_per_epoch=10, low=0.1, high=1.0),
        ]
    )
    model1, opt1, sched1 = _make_model_optimiser_scheduler(
        schedule, group_lrs=(4e-3, 1e-3), cool_point_multiplier=0.0
    )
    for _ in range(7):
        sched1.step()
    expected_lrs = [g["lr"] for g in opt1.param_groups]

    # Simulate a legacy checkpoint where original_param_groups included "params" tensors.
    legacy_state = copy.deepcopy(sched1.state_dict())
    for orig_group, live_group in zip(
        legacy_state["original_param_groups"], opt1.param_groups, strict=True
    ):
        orig_group["params"] = [p.detach().clone() for p in live_group["params"]]

    _, opt2, sched2 = _make_model_optimiser_scheduler(
        schedule, group_lrs=(1e-1, 1e-1), cool_point_multiplier=0.2
    )
    sched2.load_state_dict(legacy_state)

    assert sched2.step_count == 7
    assert [g["lr"] for g in opt2.param_groups] == pytest.approx(
        expected_lrs, rel=1e-12
    )
    assert all("params" not in g for g in sched2.original_param_groups)
    assert all("params" not in g for g in sched2.state_dict()["original_param_groups"])


def test_pass_range_test_apply_does_not_store_params():
    schedule = Cycle("half_cosine", epochs=2, steps_per_epoch=5)
    model, opt, sched = _make_model_optimiser_scheduler(
        schedule, group_lrs=(1e-3, 1e-3), cool_point_multiplier=0.0
    )
    # Drive a minimal synthetic range test to termination via NaN loss.
    sched.start_range_test()
    for loss in (2.0, 1.5, 1.0, 0.8, 1.2, math.nan):
        sched.step(loss)

    assert not sched.in_range_test
    assert sched.trained
    assert all("params" not in g for g in sched.original_param_groups)
    assert all(
        not any(isinstance(v, torch.Tensor) for v in g.values())
        for g in sched.original_param_groups
    )
