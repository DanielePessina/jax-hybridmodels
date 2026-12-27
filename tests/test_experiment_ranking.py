"""Ranking experiments, checked against information written down by hand.

The model is a straight line, ``y = a + b x``, measured once per experiment, so each
experiment's information about ``(a, b)`` is ``[[1, x], [x, x^2]] / sigma^2``.
"""

from __future__ import annotations

from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _models import identity

import jaxhybridmodels as hm
from jaxhybridmodels.inference import make_problem

SIGMA = 0.1


@pytest.fixture(autouse=True)
def x64() -> Any:
    with jax.enable_x64():
        yield


def simulate(p: Any, ts: Any, covariates: Any, y0: Any, solver: Any) -> Any:
    slope = p["a"].value + p["b"].value * covariates["x"]
    return solver.diffeqsolve(diffrax.ODETerm(lambda t, y, args: slope * jnp.ones_like(y)), ts, y0)


def line_model(**bounds: Any) -> hm.HybridModel:
    return hm.HybridModel(
        predictors={
            "a": hm.Parameter(1.0, **bounds),
            "b": hm.Parameter(0.5, **bounds),
        },
        simulate_fn=simulate,
        state_to_output=identity,
        output_channel_names=("y",),
        solver=hm.SolverConfig(rtol=1e-8, atol=1e-10),
    )


def at(x: float, *, sigma: float = SIGMA, value: float | None = None, times: int = 1) -> Any:
    ts = np.linspace(0.0, 1.0, times + 1)[1:]
    values = (1.0 + 0.5 * x) * ts if value is None else np.full(times, value)
    return hm.make_experiment(
        channels={"y": hm.ChannelObs(ts=ts, values=values, variance=sigma**2)},
        covariates={"x": x},
        y0=[0.0],
        t0=0.0,
        exp_id=f"x={x:g}",
    )


def information(*xs: float) -> np.ndarray:
    return sum((np.array([[1.0, x], [x, x * x]]) / SIGMA**2 for x in xs), np.zeros((2, 2)))


def entropy(matrix: np.ndarray, about: np.ndarray | None = None) -> float:
    covariance = np.linalg.inv(matrix)
    if about is not None:
        covariance = about @ covariance @ about.T
    return 0.5 * float(np.linalg.slogdet(covariance)[1])


DATA = (0.0, 1.0)
CANDIDATES = (-2.0, 0.5, 1.0, 4.0)


def problem(data: Any = DATA, noise_sd: Any = "data", **bounds: Any) -> Any:
    return make_problem(line_model(**bounds), [at(x) for x in data], noise_sd=noise_sd)


@pytest.mark.parametrize(
    ("about", "rows"),
    [
        (None, None),
        ("b", [[0.0, 1.0]]),
        (["a"], [[1.0, 0.0]]),
        (lambda values: values["a"] + 10.0 * values["b"], [[1.0, 10.0]]),
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"bounds": (0.01, 50.0), "warp": "log10"}])
def test_gains_are_the_closed_form_entropy_drop(about: Any, rows: Any, bounds: Any) -> None:
    ranking = problem(**bounds).rank_experiments([at(x) for x in CANDIDATES], about=about)
    rows = None if rows is None else np.asarray(rows)
    before = entropy(information(*DATA), rows)
    expected = [before - entropy(information(*DATA, x), rows) for x in CANDIDATES]
    np.testing.assert_allclose(ranking.gains, expected, rtol=1e-5)
    assert ranking.selected == (f"x={CANDIDATES[int(np.argmax(expected))]:g}",)


def test_what_a_candidate_was_measured_at_is_not_read() -> None:
    zeros = [at(x, value=0.0) for x in CANDIDATES]
    np.testing.assert_allclose(
        problem().rank_experiments(zeros).gains,
        problem().rank_experiments([at(x) for x in CANDIDATES]).gains,
    )


def test_each_pick_accounts_for_the_ones_before_it() -> None:
    # 4 and 3.9 teach the same thing, so after 4 the other end of the line is worth more.
    candidates = [at(x) for x in (4.0, 3.9, -2.5)]
    ranking = problem().rank_experiments(candidates, n_select=2)
    assert np.argsort(-ranking.gains).tolist()[:2] == [0, 1]
    assert ranking.selected == ("x=4", "x=-2.5")
    total = entropy(information(*DATA)) - entropy(information(*DATA, 4.0, -2.5))
    assert ranking.selected_gains.sum() == pytest.approx(total, rel=1e-5)


def test_replicates_let_one_candidate_be_picked_again() -> None:
    ranking = problem().rank_experiments([at(4.0), at(0.5)], about="b", n_select=3, replicates=True)
    assert ranking.selected.count("x=4") >= 2
    with pytest.raises(ValueError, match="n_select"):
        problem().rank_experiments([at(4.0), at(0.5)], n_select=3)


def test_after_gives_the_standard_errors_to_expect() -> None:
    ranking = problem().rank_experiments([at(x) for x in CANDIDATES], about="b")
    expected = np.sqrt(np.diag(np.linalg.inv(information(*DATA, 4.0))))
    errors = ranking.after("x=4").standard_errors()
    np.testing.assert_allclose([errors["a"], errors["b"]], expected, rtol=1e-5)
    # The gain about one value is the log of how much its standard error shrinks.
    now = ranking.after([]).standard_errors()["b"]
    assert np.log(now / errors["b"]) == pytest.approx(ranking.gains[3], rel=1e-5)
    with pytest.raises(ValueError, match="no candidate"):
        ranking.after("x=7")


def test_a_candidate_that_identifies_a_loose_direction_comes_first() -> None:
    # At x = 1 alone only a + b is seen. More precise data at x = 1 do not help.
    ranking = problem(data=(1.0,)).rank_experiments([at(1.0, sigma=1e-3), at(1.2)])
    assert ranking.selected == ("x=1.2",)
    assert ranking.after([]).unidentified() and not ranking.after().unidentified()
    assert "Not identified yet" in ranking.summary()


def test_inferred_noise_and_several_grids() -> None:
    noise = {"y": hm.Parameter(SIGMA, bounds=(1e-3, 1.0), warp="log10")}
    inferred = problem(data=(0.0, 1.0, 2.0), noise_sd=noise)
    candidates = [at(4.0, times=1), at(3.0, times=3), at(-1.0, times=2)]
    ranking = inferred.rank_experiments(candidates)
    whole = make_problem(line_model(), candidates, noise_sd=noise)
    coordinates = whole._coordinates()
    everything = whole._gauss_newton(coordinates.flat, coordinates.unravel)
    np.testing.assert_allclose(ranking.information.sum(axis=0), everything, rtol=1e-8, atol=1e-6)
    # Each cell gives 2 / sigma^2 about the noise, whichever run it is in.
    i = coordinates.names.index("noise.y")
    slope = coordinates.slopes[i]
    np.testing.assert_allclose(
        ranking.information[:, i, i] / slope**2, 2 * np.array([1, 3, 2]) / SIGMA**2, rtol=1e-6
    )


def test_a_candidate_that_does_not_solve_is_left_out() -> None:
    with pytest.warns(RuntimeWarning, match="does not solve"):
        ranking = problem().rank_experiments([at(float("inf"), value=0.0), at(4.0)])
    assert np.isnan(ranking.gains[0]) and ranking.selected == ("x=4",)


def test_bad_questions_are_refused() -> None:
    candidates = [at(4.0)]
    with pytest.raises(ValueError, match="no free value 'c'"):
        problem().rank_experiments(candidates, about="c")
    with pytest.raises(ValueError, match="must depend"):
        problem().rank_experiments(candidates, about=lambda values: jnp.asarray(1.0))
    with pytest.raises(ValueError, match="repeat each other"):
        problem().rank_experiments(candidates, about=["a", "a"])
    custom = make_problem(
        line_model(), [at(0.0)], noise_sd="data", log_likelihood=lambda p, bp, noise: -jnp.sum(p**2)
    )
    with pytest.raises(ValueError, match="Gaussian"):
        custom.rank_experiments(candidates)
