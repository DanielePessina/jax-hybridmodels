"""Measured inputs: ``Signal`` alone, in a dataset, and through a solve and a fit."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pandas as pd
import pytest

import jaxhybridmodels as hm
from jaxhybridmodels.penalties import data_penalty_points

SOLVER = hm.SolverConfig(rtol=1e-6, atol=1e-8)


def identity(state):
    return state


def filled(t, y, predictors, covariates):
    """A tank filled at the measured rate: y is the signal's integral."""
    return predictors["gain"].value * covariates["feed"](t) * jnp.ones(1)


def tank(solver=SOLVER, gain=1.0):
    return hm.HybridModel.from_vector_field(
        vector_field=filled,
        predictors={"gain": hm.Parameter(gain, bounds=(0.0, 5.0))},
        state_to_output=identity,
        output_channel_names=("level",),
        solver=solver,
    )


def run(feed, times, values=None, **kwargs):
    values = np.zeros(len(times)) if values is None else values
    return hm.make_experiment(
        channels={"level": hm.ChannelObs(ts=times, values=values)},
        covariates={"feed": feed},
        y0=[0.0],
        t0=0.0,
        **kwargs,
    )


def test_values_match_numpy_interpolation_and_hold_the_ends():
    ts, values = np.array([0.0, 1.0, 3.0]), np.array([1.0, 5.0, 2.0])
    t = np.array([-1.0, 0.0, 0.25, 1.0, 2.0, 3.0, 9.0])
    linear, previous = hm.Signal(ts, values), hm.Signal(ts, values, kind="previous")
    for signal in (linear, linear._padded(7)):
        assert np.allclose(signal(t), np.interp(t, ts, values))
        assert np.isfinite(jax.vmap(jax.grad(signal))(jnp.asarray(t))).all()
    for signal in (previous, previous._padded(7)):
        assert np.allclose(signal(t), [1.0, 1.0, 1.0, 5.0, 5.0, 2.0, 2.0])

    both = hm.Signal(ts, np.stack([values, -values], axis=1))
    assert both(1.5).shape == (2,)
    assert np.allclose(both(t), np.stack([linear(t), -linear(t)], axis=1))


def test_jumps_are_where_the_signal_changes():
    held = hm.Signal([0.0, 1.0, 2.0, 3.0], [4.0, 4.0, 7.0, 7.0], kind="previous")
    assert np.array_equal(held.jump_ts, [np.inf, np.inf, 2.0, np.inf])
    line = hm.Signal([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 2.0])
    # Straight through 1; it starts rising at 0 and stops at 2.
    for signal in (line, line._padded(6)):
        assert np.array_equal(signal.jump_ts[:4], [0.0, np.inf, 2.0, np.inf])
        assert np.isinf(signal.jump_ts[4:]).all()
    assert hm.Signal([0.0, 1.0], [0.0, 1.0], stops=False).jump_ts.size == 0


def test_a_short_pulse_is_seen_only_when_the_solver_stops_on_it():
    pulse: dict[str, Any] = dict(ts=[0.0, 5.0, 5.001], values=[0.0, 1000.0, 0.0], kind="previous")
    level = {
        stops: float(
            tank().simulate(run(hm.Signal(**pulse, stops=stops), [10.0])).outputs["level"][-1]
        )
        for stops in (True, False)
    }
    assert level[True] == pytest.approx(1.0, rel=2e-3)
    assert level[False] == 0.0


def test_experiments_with_different_logs_fit_together():
    logs = {
        "a": hm.Signal([0.0, 1.0, 4.0], [1.0, 3.0, 0.0]),
        "b": hm.Signal([0.0, 0.5, 1.0, 2.0, 4.0], [0.0, 2.0, 2.0, 1.0, 1.0]),
        "c": hm.Signal([0.0, 4.0], [1.0, 2.0]),
    }
    times = {"a": [1.0, 2.0, 4.0], "b": [2.0, 3.0, 4.0], "c": [4.0]}
    fine = np.linspace(0.0, 4.0, 40001)

    def level(name, t):
        signal = np.interp(fine, logs[name].ts, logs[name].values)
        return 2.0 * np.trapezoid(signal[fine <= t + 1e-9], fine[fine <= t + 1e-9])

    data = hm.make_dataset(
        [run(logs[n], times[n], [level(n, t) for t in times[n]], exp_id=n) for n in logs],
        output_channel_names=("level",),
    )
    assert [bp.covariates["feed"].ts.shape for bp in data.bucket_payloads] == [(1, 5), (2, 5)]

    config = hm.OptaxTrainingConfig(phases=(hm.TrainingPhase(steps=150, lr=0.05),))
    result = tank().fit(data, config, key=jr.key(0), verbose=False)
    assert float(result.model.predictors["gain"].value) == pytest.approx(2.0, rel=1e-2)

    # The same numbers from the batch, one experiment alone, and a segmented fit.
    predicted = result.model.predict(data)
    alone = result.model.simulate(data.experiments[0]).outputs["level"]
    assert np.allclose(predicted["a"].outputs["level"], alone, rtol=1e-4)
    segmented = hm.OptaxTrainingConfig(
        phases=(
            hm.TrainingPhase(steps=5, lr=0.05, shooting_segments=2),
            hm.TrainingPhase(steps=5, lr=0.05),
        )
    )
    history = tank().fit(data, segmented, key=jr.key(0), verbose=False).history
    assert np.isfinite(history.loss).all()


def test_a_sensor_can_read_the_signal():
    def sensor(state, *, covariates, ts):
        return state + covariates["feed"](ts)[:, None]

    model = hm.HybridModel.from_vector_field(
        vector_field=filled,
        predictors={"gain": hm.Constant(1.0)},
        state_to_output=sensor,
        output_channel_names=("level",),
        solver=SOLVER,
    )
    feed = hm.Signal([0.0, 2.0], [0.0, 2.0])
    predicted = model.predict([run(feed, [1.0, 2.0])], n_points=3)["experiment_0"]
    assert np.allclose(predicted.outputs["level"], [0.0, 0.5 + 1.0, 2.0 + 2.0], atol=1e-4)


def test_bound_penalty_reads_the_signal_at_each_measurement():
    rate = hm.BoundedPredictor(
        inner=hm.MLPPredictor(in_size=2, out_size=1, width_size=2, depth=1, key=jr.key(0)),
        input_keys=("feed", "size"),
        input_bounds=((0.0, 5.0), (0.0, 5.0)),
        output_bounds=(0.0, 1.0),
    )
    experiment = hm.make_experiment(
        channels={"level": hm.ChannelObs(ts=[1.0, 2.0], values=[0.0, 0.0])},
        covariates={"feed": hm.Signal([0.0, 2.0], [0.0, 4.0]), "size": 3.0},
        y0=[0.0],
        t0=0.0,
    )
    data = hm.make_dataset([experiment], output_channel_names=("level",))
    (source,) = data_penalty_points({"rate": rate}, data)
    assert source is not None
    assert np.allclose(source.points, [[2.0, 3.0], [4.0, 3.0]])


def test_loaders_read_signals_from_wide_and_long_tables():
    wide = pd.DataFrame(
        {
            "run": ["r1"] * 3 + ["r2"] * 2,
            "t": [0.0, 1.0, 2.0, 0.0, 2.0],
            "level": [0.0, np.nan, 3.0, 0.0, 1.0],
            "F": [1.0, 2.0, np.nan, 5.0, 6.0],
        }
    )
    options: dict[str, Any] = dict(time="t", experiment="run", y0=[0.0], signal_kind="previous")
    long = wide.melt(id_vars=["run", "t"], value_vars=["level", "F"]).dropna()
    from_long = hm.experiments_from_long_dataframe(
        long, channel="variable", value="value", signals=["F"], **options
    )
    from_wide = hm.experiments_from_dataframe(
        wide, channels=["level"], signals={"F": "F"}, **options
    )
    for experiments in (from_wide, from_long):
        first, second = (exp.covariates["F"] for exp in experiments)
        assert first.kind == "previous"
        assert np.array_equal(first.ts, [0.0, 1.0]) and np.array_equal(first.values, [1.0, 2.0])
        assert np.array_equal(second.values, [5.0, 6.0])
        assert list(experiments[0].channels) == ["level"]
        assert np.array_equal(experiments[0].channels["level"].ts, [0.0, 2.0])

    with pytest.raises(ValueError, match="'r2', signal 'F'.*at least one point"):
        hm.experiments_from_dataframe(
            wide.assign(F=wide.F.where(wide.run == "r1")),
            channels=["level"],
            signals=["F"],
            **options,
        )
    with pytest.raises(ValueError, match="both covariates and signals"):
        hm.experiments_from_dataframe(
            wide, channels=["level"], signals=["F"], covariates=["F"], **options
        )
    with pytest.raises(ValueError, match=r"signals names \['G'\]"):
        hm.experiments_from_long_dataframe(
            long, channel="variable", value="value", signals=["G"], **options
        )


@pytest.mark.parametrize(
    ("ts", "values", "options", "message"),
    [
        ([0.0, 1.0], [1.0], {}, "shape"),
        ([], [], {}, "at least one point"),
        ([0.0, 0.0], [1.0, 2.0], {}, "strictly increasing"),
        ([0.0, 1.0], [1.0, np.nan], {}, "finite"),
        ([0.0, 1.0], [1.0, 2.0], {"kind": "cubic"}, "kind"),
    ],
)
def test_bad_signals_are_refused(ts, values, options, message):
    with pytest.raises(ValueError, match=message):
        hm.Signal(ts, values, **options)


def test_signals_must_agree_across_experiments_and_should_cover_them():
    good = hm.Signal([0.0, 4.0], [1.0, 1.0])
    held = hm.Signal([0.0], [1.0], kind="previous")
    for other in (held, 1.0):
        with pytest.raises(ValueError, match="Inconsistent covariate shape for 'feed'"):
            hm.make_dataset([run(good, [4.0]), run(other, [4.0])], output_channel_names=("level",))
    short = hm.Signal([0.0, 1.0], [1.0, 1.0])
    with pytest.warns(UserWarning, match="'feed' of 'x' covers 0 to 1.*from 0 to 4"):
        hm.make_dataset([run(short, [4.0], exp_id="x")], output_channel_names=("level",))
