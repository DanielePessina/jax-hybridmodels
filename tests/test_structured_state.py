"""A state with named parts gives the same model as the same state in one vector."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import jaxhybridmodels as hm

CHANNELS = ("substrate", "total")
STATE = {"substrate": 0.0, "biomass": 0.0, "inner": {"pools": jnp.zeros((2, 1))}}
# JAX's leaf order: biomass, inner.pools, substrate.
SOLVER = hm.SolverConfig(rtol=1e-4, atol=(1e-6, 1e-6, 1e-6, 1e-6), max_steps=128, dt0=0.05)


def _field(t: Any, y: Any, p: Any, c: Any) -> Any:
    growth = p["mu"].value * y["substrate"] * y["biomass"] * c["heat"]
    drain = 0.5 * y["inner"]["pools"]
    return {
        "biomass": growth,
        "substrate": -growth,
        "inner": {"pools": growth * jnp.ones((2, 1)) - drain},
    }


def _output(state: Any, *, covariates: Any) -> Any:
    pools = state["inner"]["pools"].sum(axis=(-2, -1))
    return jnp.stack([state["substrate"], covariates["heat"] * pools], axis=-1)


def _flat_field(t: Any, y: Any, p: Any, c: Any) -> Any:
    growth = p["mu"].value * y[3] * y[0] * c["heat"]
    return jnp.concatenate([growth[None], growth - 0.5 * y[1:3], -growth[None]])


def _flat_output(state: Any, *, covariates: Any) -> Any:
    return jnp.stack([state[..., 3], covariates["heat"] * state[..., 1:3].sum(-1)], axis=-1)


def _start(y0: Any, p: Any, c: Any) -> Any:
    return {**y0, "biomass": p["b0"].value}


def _flat_start(y0: Any, p: Any, c: Any) -> Any:
    return y0.at[0].set(p["b0"].value)


def _simulate(p: Any, ts: Any, c: Any, y0: Any, solver: Any) -> Any:
    """A hand-written solve on the pytree itself, which diffrax takes as it is."""
    return diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, args: _field(t, y, p, c)),
        solver.solver,
        ts[0],
        ts[-1],
        solver.dt0,
        y0,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=1e-4, atol=1e-6),
        max_steps=solver.max_steps,
        throw=solver.throw,
    )


def _predictors(mu: float = 0.5) -> dict[str, Any]:
    return {"mu": hm.Parameter(mu, bounds=(0.0, 5.0)), "b0": hm.Parameter(0.2, bounds=(0.0, None))}


def _model(named: bool = True, *, start: bool = True, **changes: Any) -> hm.HybridModel:
    options: dict[str, Any] = dict(
        vector_field=_field if named else _flat_field,
        predictors=_predictors(),
        state_to_output=_output if named else _flat_output,
        output_channel_names=CHANNELS,
        solver=SOLVER,
        initial_state_fn=(_start if named else _flat_start) if start else None,
        state_like=STATE if named else None,
    )
    return hm.HybridModel.from_vector_field(**{**options, **changes})


def _experiments(named: bool = True) -> list[hm.Experiment]:
    out = []
    for i, heat in enumerate([0.8, 1.0, 1.4]):
        ts = jnp.linspace(0.3, 2.0, 4 + (i == 2))
        parts = {"substrate": 2.0, "biomass": 0.3, "inner": {"pools": jnp.asarray([[0.1], [0.2]])}}
        y0 = parts if named else [0.3, 0.1, 0.2, 2.0]
        values = 2.0 * jnp.exp(-heat * ts)
        out.append(
            hm.make_experiment(
                channels={
                    "substrate": hm.ChannelObs(ts=ts, values=values, variance=1e-2),
                    "total": hm.ChannelObs(ts=ts, values=2.0 - values, variance=1e-2),
                },
                covariates={"heat": heat},
                y0=y0,
                t0=0.0,
                exp_id=str(i),
            )
        )
    return out


def _penalty(state: Any, bp: Any) -> Any:
    return jnp.mean(state["biomass"] ** 2)


def _flat_penalty(state: Any, bp: Any) -> Any:
    return jnp.mean(state[..., 0] ** 2)


OPTAX = hm.OptaxTrainingConfig(
    phases=(
        hm.TrainingPhase(steps=3, lr=0.05, shooting_segments=2),
        hm.TrainingPhase(steps=3, lr=0.05),
    )
)
EVOSAX = hm.EvosaxTrainingConfig(population_size=6, generations=2)


@pytest.mark.parametrize("config", [OPTAX, EVOSAX], ids=["shooting", "evosax"])
def test_a_named_state_fits_exactly_as_a_flat_one(config):
    fits = []
    for named in (True, False):
        objective = hm.Objective(
            trajectory_penalty_fn=_penalty if named else _flat_penalty,
            trajectory_penalty_weight=0.1,
        )
        fits.append(
            _model(named).fit(
                _experiments(named), config, objective=objective, key=jr.key(0), verbose=False
            )
        )
    np.testing.assert_allclose(fits[0].history.loss, fits[1].history.loss, rtol=1e-5)


def test_every_prediction_path_matches_the_flat_model():
    named, flat = _model(True), _model(False)
    a, b = named.predict(_experiments()), flat.predict(_experiments(False))
    for x, y in zip(a.buckets, b.buckets, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-6)
    run, plain = named.simulate(_experiments()[0]), flat.simulate(_experiments(False)[0])
    assert plain.state is not None
    assert run.state["inner"]["pools"].shape == (len(run.ts), 2, 1)
    np.testing.assert_allclose(run.state["substrate"], plain.state[:, 3], rtol=1e-6)
    # The state a user gets back goes straight into their own function.
    output = named.state_to_output(run.state, covariates={"heat": 0.8})
    np.testing.assert_allclose(output[:, 0], run.outputs["substrate"], rtol=1e-6)
    sweeps = [
        m.sweep({"mu": jnp.asarray([0.2, 0.4])}, _experiments(named)[0])
        for m, named in ((named, True), (flat, False))
    ]
    np.testing.assert_allclose(*sweeps, rtol=1e-6)


def test_the_likelihood_matches_the_flat_model():
    information = [
        hm.inference.make_problem(_model(named), _experiments(named), noise_sd="data")
        .fisher()
        .information
        for named in (True, False)
    ]
    np.testing.assert_allclose(*information, rtol=1e-4)


def test_a_hand_written_solve_may_use_the_pytree():
    model = hm.HybridModel(
        predictors=_predictors(),
        simulate_fn=_simulate,
        state_to_output=_output,
        output_channel_names=CHANNELS,
        solver=SOLVER,
        initial_state_fn=_start,
        state_like=STATE,
    )
    a, b = model.predict(_experiments()), _model().predict(_experiments())
    for x, y in zip(a.buckets, b.buckets, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-3)
    # Built again from its own pieces, as when a predictor is swapped by hand.
    again = hm.HybridModel(
        predictors=model.predictors,
        simulate_fn=model.simulate_fn,
        state_to_output=model.state_to_output,
        output_channel_names=CHANNELS,
        solver=SOLVER,
        state_like=STATE,
    )
    np.testing.assert_array_equal(again.predict(_experiments()).buckets[0], a.buckets[0])


class Tank(NamedTuple):
    level: Any
    solutes: Any


def test_a_named_tuple_state_works_and_says_why_it_cannot_be_saved(tmp_path):
    def field(t: Any, y: Tank, p: Any, c: Any) -> Tank:
        return Tank(-y.level, -p["k"].value * y.solutes)

    model = hm.HybridModel.from_vector_field(
        vector_field=field,
        predictors={"k": hm.Parameter(1.0)},
        state_to_output=lambda y: y.solutes,
        output_channel_names=("a", "b"),
        state_like=Tank(0.0, jnp.zeros(2)),
    )
    y0 = Tank(1.0, jnp.asarray([1.0, 2.0]))
    run = model.simulate(ts=[0.0, 1.0], y0=y0)
    assert isinstance(run.state, Tank)
    np.testing.assert_allclose(run.outputs["b"][-1], 2 * np.exp(-1.0), rtol=1e-3)
    obs = hm.ChannelObs(ts=[0.0, 1.0], values=[1.0, 0.4])
    data = hm.make_dataset(
        [hm.make_experiment(channels={"a": obs, "b": obs}, y0=y0)], output_channel_names=("a", "b")
    )
    with pytest.raises(TypeError, match="dict with string keys"):
        hm.save_dataset(tmp_path / "d.npz", data)


def test_a_named_state_reloads_with_its_dataset(tmp_path, recwarn):
    data = hm.make_dataset(_experiments(), output_channel_names=CHANNELS)
    hm.save(tmp_path / "run", _model(), data=data)
    run = hm.load(tmp_path / "run", like=_model())
    assert run.data is not None
    assert not [w for w in recwarn if "functions" in str(w.message)]
    a, b = data.experiments[1].y0, run.data.experiments[1].y0
    assert jax.tree.structure(a) == jax.tree.structure(b)
    assert eqx.tree_equal(a, b)


def test_a_state_of_the_wrong_form_is_refused():
    wrong = hm.make_experiment(
        channels=_experiments()[0].channels, covariates={"heat": 1.0}, y0={"substrate": 1.0}
    )
    with pytest.raises(ValueError, match=r"y0 does not match state_like.*biomass"):
        _model().predict([wrong])
    with pytest.raises(ValueError, match="pass state_like= to HybridModel"):
        _model(False).predict(_experiments())
    with pytest.raises(ValueError, match="is one array, but the model has a state_like"):
        _model().predict(_experiments(False))
    with pytest.raises(ValueError, match="Inconsistent y0"):
        hm.make_dataset([_experiments()[0], _experiments(False)[1]], output_channel_names=CHANNELS)
    with pytest.raises(TypeError, match="pytree of named parts"):
        _model(state_like=jnp.zeros(4))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"vector_field": lambda t, y, p, c: {"substrate": y["substrate"]}}, "vector_field"),
        ({"initial_state_fn": lambda y0, p, c: y0["biomass"]}, "initial_state_fn"),
    ],
)
def test_a_function_that_returns_the_wrong_form_is_named(changes, named):
    with pytest.raises(ValueError, match=f"{named} does not match state_like"):
        _model(**changes).predict(_experiments())


def test_a_partial_keeps_its_context_keywords():
    def output(state: Any, scale: float, *, covariates: Any) -> Any:
        return scale * _output(state, covariates=covariates)

    doubled = _model(state_to_output=functools.partial(output, scale=2.0))
    a, b = doubled.predict(_experiments()), _model().predict(_experiments())
    np.testing.assert_allclose(a.buckets[0], 2 * b.buckets[0], rtol=1e-6)
