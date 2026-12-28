"""How the library calls the user's functions around the solve.

``observe`` and ``observe_bucket`` call ``state_to_output`` with whichever of
``predictors``, ``covariates`` and ``ts`` it asks for. ``InitialStateSimulation``
puts an ``initial_state_fn`` in front of a ``simulate_fn``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from jaxhybridmodels._state import user_function
from jaxhybridmodels.data import BucketPayload

_CONTEXT = ("predictors", "covariates", "ts")


def _requested_context(state_to_output: Callable[..., Array]) -> tuple[str, ...]:
    """Which context keywords ``state_to_output`` declares.

    The first parameter always takes the state, whatever its name. A callable
    without a readable signature gets the state alone.
    """
    try:
        parameters = list(inspect.signature(user_function(state_to_output)).parameters.values())
    except (TypeError, ValueError):
        return ()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return _CONTEXT
    keyword = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    named = {p.name for p in parameters[1:] if p.kind in keyword}
    return tuple(name for name in _CONTEXT if name in named)


def observe(
    state_to_output: Callable[..., Array],
    state: Array,
    *,
    predictors: Any,
    covariates: Mapping[str, Array],
    ts: Array,
) -> Array:
    """One trajectory's observed channels, ``[T, S] -> [T, D]``."""
    context = {"predictors": predictors, "covariates": covariates, "ts": ts}
    wanted = _requested_context(state_to_output)
    return state_to_output(state, **{name: context[name] for name in wanted})


def observe_bucket(
    state_to_output: Callable[..., Array], full_state: Array, predictors: Any, bp: BucketPayload
) -> Array:
    """:func:`observe` over a bucket, ``[N, T, S] -> [N, T, D]``."""

    def one(state: Array, ts: Array, covariates: Mapping[str, Array]) -> Array:
        return observe(state_to_output, state, predictors=predictors, covariates=covariates, ts=ts)

    return jax.vmap(one)(full_state, bp.ts, bp.covariates)


@dataclass(frozen=True)
class InitialStateSimulation:
    """A ``simulate_fn`` whose ``y0`` first goes through ``initial_state_fn``.

    One callable, so every trainer and kernel that takes a ``simulate_fn``
    gets the initial state with no further argument. Multiple shooting is the
    exception: its later segments start from their own trained states, which
    ``initial_state_fn`` must not touch, so it splits the pair with
    :func:`split_initial_state`.
    """

    simulate_fn: Callable[..., Any]
    initial_state_fn: Callable[..., Array]

    def __call__(
        self, predictors: Any, ts: Array, covariates: dict[str, Array], y0: Array, solver: Any
    ) -> Any:
        start = self.start(predictors, covariates, y0)
        return self.simulate_fn(predictors, ts, covariates, start, solver)

    def start(self, predictors: Any, covariates: dict[str, Array], y0: Array) -> Array:
        """The state the solve starts from, checked against ``y0``'s shape."""
        start = jnp.asarray(self.initial_state_fn(y0, predictors, covariates))
        if start.shape != y0.shape:
            raise ValueError(
                f"initial_state_fn returned shape {start.shape} for a y0 of shape {y0.shape}; "
                "it must return the full state, one entry per entry of y0"
            )
        return start


def split_initial_state(
    simulate_fn: Callable[..., Any],
) -> tuple[Callable[[Any, dict[str, Array], Array], Array], Callable[..., Any]]:
    """``(start, simulate_fn)``: where a trajectory starts, and the solve from any state."""
    if isinstance(simulate_fn, InitialStateSimulation):
        return simulate_fn.start, simulate_fn.simulate_fn
    return (lambda predictors, covariates, y0: y0), simulate_fn
