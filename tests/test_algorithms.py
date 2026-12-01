from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from fedlab.algorithms import (
    ServerState,
    Update,
    aggregate,
    aggregation_weights,
    initialize,
    option_ii_delta,
)
from fedlab.config import RunConfig
from fedlab.data import Examples
from fedlab.models import fashion_cnn, load_parameters, parameters
from fedlab.simulation import execute_round
from fedlab.training import Work, proximal_penalty, train_batches


def vector(*values):
    return torch.tensor(values, dtype=torch.float64)


def test_weighted_uniform_single_identical_and_no_alias():
    initial = vector(1, 2)
    state = initialize(initial, 3, scaffold=False)
    first = Update(0, 1, vector(2, -4))
    second = Update(2, 3, vector(6, 4))
    assert aggregation_weights([first, second], uniform=False) == [0.25, 0.75]
    assert aggregation_weights([first, second], uniform=True) == [0.5, 0.5]
    weighted = aggregate(state, [second, first], total_clients=3)
    torch.testing.assert_close(weighted.model, vector(6, 4))
    torch.testing.assert_close(
        aggregate(state, [first, second], total_clients=3, uniform=True).model, vector(5, 2)
    )
    torch.testing.assert_close(aggregate(state, [first], total_clients=3).model, vector(3, -2))
    torch.testing.assert_close(
        aggregate(state, [first, Update(2, 3, first.model_delta)], total_clients=3).model,
        vector(3, -2),
    )
    weighted.model.zero_()
    torch.testing.assert_close(state.model, initial)
    torch.testing.assert_close(first.model_delta, vector(2, -4))
    assert initial.data_ptr() != state.model.data_ptr()


def test_proximal_penalty_and_gradient_are_analytical_and_reference_is_detached():
    model = nn.Linear(2, 1, bias=False, dtype=torch.float64)
    reference = vector(1, -2).requires_grad_()
    load_parameters(model, reference)
    assert proximal_penalty(model, reference, 0.5).item() == 0
    load_parameters(model, vector(3, -6))
    penalty = proximal_penalty(model, reference, 0.5)
    assert penalty.item() == 5
    penalty.backward()
    torch.testing.assert_close(model.weight.grad.flatten(), vector(1, -2))
    assert reference.grad is None
    torch.testing.assert_close(reference.detach(), vector(1, -2))


def test_real_sgd_step_zero_prox_equivalence_and_positive_mu_shrinks(synthetic):
    model = fashion_cnn(44)
    initial = parameters(model)
    batches = [np.arange(8), np.arange(8, 16)]
    train_batches(model, synthetic, batches, 0.1, Work())
    plain = parameters(model)
    load_parameters(model, initial)
    train_batches(model, synthetic, batches, 0.1, Work(), reference=initial, mu=0)
    assert torch.equal(parameters(model), plain)
    load_parameters(model, initial)
    train_batches(model, synthetic, batches[:1], 0.1, Work())
    first = parameters(model)
    load_parameters(model, initial)
    train_batches(model, synthetic, batches, 0.1, Work(), reference=initial, mu=1)
    # Only the second gradient receives an additional proximal term.
    torch.testing.assert_close(
        parameters(model), plain - 0.1 * (first - initial), rtol=1e-5, atol=2e-8
    )
    assert torch.equal(initial, parameters(fashion_cnn(44)))


def test_scaffold_corrected_two_round_quadratic():
    initial = initialize(vector(0), 2, scaffold=True)
    first = Update(0, 1, vector(0.19), option_ii_delta(vector(0.19), initial.control, 2, 0.1))
    round_one = aggregate(initial, [first], total_clients=2)
    torch.testing.assert_close(round_one.model, vector(0.19), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(round_one.control, vector(-0.475), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(round_one.client_controls[1], vector(0))
    point = round_one.model.clone()
    for expected in (0.5185, 0.81415):
        point = point - 0.1 * (point - 3 - round_one.client_controls[1] + round_one.control)
        torch.testing.assert_close(point, vector(expected), rtol=1e-12, atol=1e-12)
    second_delta = point - round_one.model
    second_control = option_ii_delta(second_delta, round_one.control, 2, 0.1)
    end = aggregate(round_one, [Update(1, 3, second_delta, second_control)], total_clients=2)
    torch.testing.assert_close(end.model, vector(0.81415), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(end.control, vector(-1.797875), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(end.client_controls[0], vector(-0.95))
    torch.testing.assert_close(end.client_controls[1], vector(-2.64575))
    torch.testing.assert_close(end.control, torch.stack(end.client_controls).mean(0))
    torch.testing.assert_close(round_one.control, vector(-0.475))


def test_scaffold_population_denominator_server_rate_and_all_drop_aliasing():
    state = initialize(vector(2, -1), 4, scaffold=True)
    updates = [
        Update(0, 1, vector(2, 2), vector(4, -8)),
        Update(2, 9, vector(-1, 6), vector(12, 4)),
    ]
    result = aggregate(state, updates, total_clients=4, server_rate=0.5)
    torch.testing.assert_close(result.model, vector(2.25, 1))
    torch.testing.assert_close(result.control, vector(4, -1))
    torch.testing.assert_close(result.control, torch.stack(result.client_controls).mean(0))
    idle = aggregate(result, [], total_clients=4, server_rate=0.5)
    for before, after in zip(
        (result.model, result.control, *result.client_controls),
        (idle.model, idle.control, *idle.client_controls),
        strict=True,
    ):
        assert torch.equal(before, after) and before.data_ptr() != after.data_ptr()
    result.client_controls[0].zero_()
    torch.testing.assert_close(updates[0].control_delta, vector(4, -8))
    torch.testing.assert_close(state.client_controls[0], vector(0, 0))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        aggregate(
            state,
            [updates[0], Update(1, 2, vector(float("nan"), 0), vector(1, 2))],
            total_clients=4,
        )
    torch.testing.assert_close(state.control, vector(0, 0))


def test_scaffold_full_engine_local_correction_and_epoch_step_denominator(synthetic):
    cfg = replace(
        RunConfig(),
        algorithm="scaffold",
        clients=2,
        invited=2,
        seed=9,
        local_steps=0,
        local_epochs=1,
        batch_size=4,
        local_rate=0.07,
    )
    fit = (np.arange(5), np.arange(20, 29))
    scratch = fashion_cnn(cfg.seed)
    state = initialize(parameters(scratch), 2, scaffold=True)
    event = {}
    after = execute_round(cfg, state, scratch, synthetic, fit, 0, event)
    assert (event["steps"], event["examples"]) == (5, 14)
    torch.testing.assert_close(after.control, torch.stack(after.client_controls).mean(0))
    # Different actual step counts imply a step-weighted combination of client controls.
    torch.testing.assert_close(
        after.model - state.model,
        -0.07 * (2 * after.client_controls[0] + 3 * after.client_controls[1]) / 2,
        rtol=1e-4,
        atol=2e-8,
    )
    second_event = {}
    after_two = execute_round(cfg, after, scratch, synthetic, fit, 1, second_event)
    torch.testing.assert_close(after_two.control, torch.stack(after_two.client_controls).mean(0))
    assert second_event["steps"] == 5


def test_scaffold_applies_nonzero_local_control_correction():
    cfg = replace(
        RunConfig(),
        algorithm="scaffold",
        clients=2,
        invited=1,
        local_steps=2,
        batch_size=1,
        local_rate=0.1,
    )
    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10, bias=False))
    initial = torch.zeros_like(parameters(model))
    controls = (torch.full_like(initial, 0.75), torch.full_like(initial, -0.25))
    state = ServerState(initial, torch.full_like(initial, 0.25), controls)
    data = Examples(torch.zeros((2, 28, 28), dtype=torch.uint8), torch.tensor([0, 1]), "zeros")
    event = {}
    result = execute_round(cfg, state, model, data, (np.array([0]), np.array([1])), 0, event)
    (responder,) = event["responders"]
    expected = 0.1 if responder == 0 else -0.1
    torch.testing.assert_close(result.model, torch.full_like(initial, expected))
    torch.testing.assert_close(result.client_controls[responder], initial)
    torch.testing.assert_close(result.client_controls[1 - responder], controls[1 - responder])
    torch.testing.assert_close(result.control, controls[1 - responder] / 2)
