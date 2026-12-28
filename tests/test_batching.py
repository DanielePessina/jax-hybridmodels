"""Solving a bucket or a population a few at a time gives the same result in less memory."""

from __future__ import annotations

import dataclasses
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from _models import SOLVER, network_model, parameter_model, temp_rate

import jaxhybridmodels as hm
from jaxhybridmodels.training.kernels import build_bucket_step


@pytest.fixture(scope="module")
def data() -> hm.Dataset:
    """Five experiments in one bucket and two in another, so batches of 2 leave a remainder."""
    experiments = []
    for i, temp in enumerate(np.linspace(0.2, 1.8, 7)):
        ts = jnp.linspace(0.3, 2.0, 5 if i < 5 else 3)
        obs = hm.ChannelObs(ts=ts, values=jnp.exp(-temp_rate(temp) * ts), variance=1e-2)
        experiments.append(
            hm.make_experiment(
                channels={"conc": obs}, covariates={"temp": temp}, y0=[1.0], t0=0.0, exp_id=f"e{i}"
            )
        )
    return hm.make_dataset(experiments, output_channel_names=("conc",))


def _batched(model: hm.HybridModel, batch_size: int | None) -> hm.HybridModel:
    solver = dataclasses.replace(model.solver, batch_size=batch_size)
    return _with_solver(model, solver)


def _with_solver(model: hm.HybridModel, solver: hm.SolverConfig) -> hm.HybridModel:
    return hm.HybridModel(
        predictors=model.predictors,
        simulate_fn=model.simulate_fn,
        state_to_output=model.state_to_output,
        output_channel_names=model.output_channel_names,
        solver=solver,
    )


def _close(a: Any, b: Any, rtol: float = 1e-4) -> None:
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if eqx.is_inexact_array(x):
            np.testing.assert_allclose(x, y, rtol=rtol, atol=1e-5)


@pytest.mark.parametrize("segments", [1, 2])
@pytest.mark.parametrize(
    "adjoint",
    [diffrax.DirectAdjoint(), diffrax.RecursiveCheckpointAdjoint()],
    ids=lambda a: type(a).__name__,
)
def test_a_batched_fit_follows_the_same_path(data, segments, adjoint):
    base = network_model()
    base = _with_solver(base, dataclasses.replace(SOLVER, adjoint=adjoint))
    phases = tuple(
        hm.TrainingPhase(steps=3, lr=0.02, shooting_segments=count) for count in (segments, 1)
    )
    config = hm.OptaxTrainingConfig(phases=phases)
    fits = [
        _batched(base, n).fit(data, config, key=jr.key(0), verbose=False, validation=data)
        for n in (None, 2)
    ]
    np.testing.assert_allclose(fits[0].history.loss, fits[1].history.loss, rtol=1e-4)
    _close(fits[0].model.predictors, fits[1].model.predictors)


def test_batched_predictions_match_on_every_grid(data):
    whole, batched = network_model(), _batched(network_model(), 2)
    _close(whole.predict(data).buckets, batched.predict(data).buckets)
    _close(whole.predict(data, n_points=7).buckets, batched.predict(data, n_points=7).buckets)
    values = {"temp": jnp.linspace(0.2, 1.8, 5)}
    conditions: dict[str, Any] = {
        "ts": jnp.linspace(0.0, 1.0, 4),
        "y0": [1.0],
        "covariates": {"temp": 1.0},
    }
    _close(whole.sweep(values, **conditions), batched.sweep(values, **conditions))


def test_batched_fisher_information_matches(data):
    whole, batched = parameter_model(0.8), _batched(parameter_model(0.8), 2)
    information = [
        hm.inference.make_problem(model, data, noise_sd="data").fisher().information
        for model in (whole, batched)
    ]
    np.testing.assert_allclose(information[0], information[1], rtol=1e-4)


def test_a_batched_population_finds_the_same_fit(data):
    config = hm.EvosaxTrainingConfig(population_size=7, generations=4)
    split = dataclasses.replace(config, population_batch_size=3)
    a = parameter_model().fit(data, config, key=jr.key(0), verbose=False)
    b = parameter_model().fit(data, split, key=jr.key(0), verbose=False)
    np.testing.assert_allclose(a.history.loss, b.history.loss, rtol=1e-4)


def test_a_batched_gradient_needs_less_memory():
    """The reason for the option: the compiled step's scratch memory falls."""
    ts = jnp.linspace(0.1, 2.0, 4)
    many = hm.make_dataset(
        [
            hm.make_experiment(
                channels={"conc": hm.ChannelObs(ts=ts, values=jnp.exp(-ts))},
                covariates={"temp": 1.0},
                y0=[1.0],
                t0=0.0,
                exp_id=str(i),
            )
            for i in range(64)
        ],
        output_channel_names=("conc",),
    )

    def scratch(batch_size: int | None) -> int:
        model = _batched(network_model(), batch_size)
        mask = hm.trainable_mask(model.predictors)
        step = build_bucket_step(
            simulate_fn=model.simulate_fn,
            state_to_output=model.state_to_output,
            solver=model.solver,
            loss_fn=lambda pred, bp: jnp.mean((pred - bp.observed) ** 2),
            trainable=mask,
        )
        arrays, static = eqx.partition(model.predictors, eqx.is_array)
        compiled = (
            jax.jit(lambda a, bp: step(eqx.combine(a, static), bp))
            .lower(arrays, many.bucket_payloads[0])
            .compile()
        )
        return compiled.memory_analysis().temp_size_in_bytes

    assert scratch(4) < scratch(None) / 4


def test_reloading_with_another_batch_size_does_not_warn(tmp_path, recwarn):
    hm.save(tmp_path / "run", _batched(parameter_model(), 2))
    hm.load(tmp_path / "run", like=parameter_model())
    assert not [w for w in recwarn if "solver" in str(w.message)]
    config = dataclasses.replace(SOLVER, batch_size=2)
    assert hm.SolverConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize("value", [0, -1, 2.0, True])
def test_a_batch_size_must_be_a_positive_int(value):
    with pytest.raises(ValueError, match="batch_size must be a positive int"):
        hm.SolverConfig(batch_size=value)
    with pytest.raises(ValueError, match="batch_size must be a positive int"):
        hm.EvosaxTrainingConfig(population_batch_size=value)
