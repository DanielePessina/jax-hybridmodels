"""``HybridModel.sweep`` against ``simulate`` one run at a time."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxhybridmodels as hm


def decay(t, y, predictors, covariates):
    del t
    return covariates["feed"].sum() - predictors["rates"]["k"].value * covariates["heat"] * y


def scaled(state, *, predictors):
    return predictors["gain"].value * state


@pytest.fixture(scope="module")
def model():
    return hm.HybridModel.from_vector_field(
        vector_field=decay,
        predictors={
            "rates": {"k": hm.Parameter(0.5, bounds=(0.0, 2.0))},
            "gain": hm.Constant(2.0),
        },
        state_to_output=scaled,
        output_channel_names=("a",),
        solver=hm.SolverConfig(rtol=1e-6, atol=1e-8, max_steps=256),
    )


SHARED: dict[str, Any] = dict(
    ts=jnp.array([1.0, 2.0, 3.0]), t0=0.0, y0=[1.0], covariates={"heat": 1.0, "feed": jnp.zeros(2)}
)


def test_each_row_is_one_simulation(model):
    # 0 and 2 are the parameter's own bounds, which a sampler may well draw.
    k = jnp.array([0.0, 0.7, 2.0])
    gain = jnp.array([1.0, 2.0, 3.0])
    feed = jnp.array([[0.0, 0.0], [0.1, 0.2], [0.5, 0.0]])
    rows = {"rates.k": k, "gain": gain, "feed": feed}
    outputs = model.sweep(rows, **SHARED)
    assert outputs.shape == (3, 3, 1)
    total = feed.sum(axis=1)[:, None]
    t = SHARED["ts"][None, :]
    rate = jnp.maximum(k, 1e-6)[:, None]
    exact = gain[:, None] * (total / rate + (1.0 - total / rate) * jnp.exp(-rate * t))
    assert np.allclose(outputs[..., 0], exact, rtol=1e-3)
    assert np.allclose(model.sweep(rows, batch_size=2, **SHARED), outputs, rtol=1e-6)

    inside = eqx.tree_at(
        lambda m: m.predictors["rates"]["k"], model, hm.Parameter(0.7, bounds=(0.0, 2.0))
    )
    conditions = {**SHARED, "covariates": {"heat": 1.0, "feed": feed[1]}}
    assert np.allclose(inside.simulate(**conditions).outputs["a"], outputs[1, :, 0], rtol=1e-5)


def test_conditions_can_come_from_an_experiment(model):
    experiment = hm.make_experiment(
        channels={"a": hm.ChannelObs(ts=[1.0, 2.0, 3.0], values=[0.0, 0.0, 0.0])},
        covariates=SHARED["covariates"],
        y0=[1.0],
    )
    outputs = model.sweep({"heat": [1.0, 2.0]}, experiment)
    assert np.allclose(outputs[0, :, 0], model.simulate(experiment).outputs["a"], rtol=1e-6)
    assert outputs[1, -1, 0] < outputs[0, -1, 0]


def test_it_differentiates(model):
    def total(k):
        return model.sweep({"rates.k": k}, **SHARED).sum()

    slope = jax.grad(total)(jnp.array([0.5]))
    t = SHARED["ts"]
    assert float(slope[0]) == pytest.approx(float((-2.0 * t * jnp.exp(-0.5 * t)).sum()), rel=1e-3)


def test_a_failed_run_is_nan_and_the_others_are_not(model):
    with pytest.warns(UserWarning, match="1 of 2 runs"):
        outputs = model.sweep({"heat": [1.0, 1e6]}, **SHARED)
    assert np.isfinite(outputs[0]).all()
    assert np.isnan(outputs[1, -1, 0])


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({"k": [1.0]}, r"no Parameter, Constant or covariate 'k'.*rates\.k"),
        ({"heat": 1.0}, "one entry per run"),
        ({"feed": [1.0, 2.0]}, "'feed' needs shape"),
        ({"heat": [1.0], "gain": [1.0, 2.0]}, "same number of runs"),
        ({}, "values is empty"),
    ],
)
def test_bad_rows_are_refused(model, rows, message):
    with pytest.raises(ValueError, match=message):
        model.sweep(rows, **SHARED)
