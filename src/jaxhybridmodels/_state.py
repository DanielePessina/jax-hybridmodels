"""States with named parts, stored flat.

A model may write its state as a pytree, such as ``{"biomass": x, "moments": m}``.
Everything the library does with a state (stacking experiments, padding,
multiple-shooting nodes, finite checks) works on one ``[S]`` vector, so the pytree
exists only inside the user's functions. A :class:`StateLayout` converts between
the two, and the classes below put that conversion around each function.

They are frozen dataclasses, so models built twice from the same functions compare
equal and share compiled kernels.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Number
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array


def is_structured(state: Any) -> bool:
    """Whether ``state`` is a pytree of parts, not one vector.

    Lists and plain tuples of numbers are vectors, as they always were.
    """
    if state is None or isinstance(state, jax.Array | np.ndarray | Number | list):
        return False
    return type(state) is not tuple and not jtu.all_leaves([state])


def float_leaves(state: Any) -> Any:
    """``state`` with every leaf a floating-point array."""
    return jax.tree.map(
        lambda x: jnp.asarray(x, dtype=jnp.result_type(jnp.asarray(x).dtype, float)), state
    )


@dataclass(frozen=True)
class StateLayout:
    """The structure of a state and the shape of each part, in flat order.

    The order is JAX's own leaf order: dict keys sorted, module fields as declared.
    """

    structure: Any
    shapes: tuple[tuple[int, ...], ...]
    names: tuple[str, ...]

    @classmethod
    def of(cls, state: Any) -> StateLayout:
        leaves, structure = jtu.tree_flatten_with_path(state)
        if not leaves:
            raise ValueError("a state needs at least one array")
        return cls(
            structure,
            tuple(tuple(np.shape(leaf)) for _, leaf in leaves),
            tuple(jtu.keystr(path) for path, _ in leaves),
        )

    @property
    def size(self) -> int:
        """``S``, the length of the flat state."""
        return sum(math.prod(shape) for shape in self.shapes)

    def __str__(self) -> str:
        return ", ".join(
            f"{name} {shape}" for name, shape in zip(self.names, self.shapes, strict=True)
        )

    def ravel(self, state: Any, batch: tuple[int, ...] = (), *, what: str) -> Array:
        """``state``, whose leaves are ``[*batch, *shape]``, as one ``[*batch, S]`` array.

        ``what`` names the function or argument it came from, for the error.
        """
        leaves, structure = jtu.tree_flatten(state)
        shapes = tuple(tuple(np.shape(leaf)) for leaf in leaves)
        expected = tuple(batch + shape for shape in self.shapes)
        if structure != self.structure or shapes != expected:
            got = str(StateLayout.of(state)) if leaves else repr(state)
            wanted = ", ".join(
                f"{name} {shape}" for name, shape in zip(self.names, expected, strict=True)
            )
            raise ValueError(f"{what} does not match state_like: expected {wanted}; got {got}")
        flat = [jnp.reshape(jnp.asarray(leaf), (*batch, -1)) for leaf in leaves]
        return jnp.concatenate(flat, axis=-1)

    def unravel(self, flat: Array) -> Any:
        """A ``[..., S]`` array as the pytree, each leaf ``[..., *shape]``."""
        ends = np.cumsum([math.prod(shape) for shape in self.shapes])[:-1]
        parts = jnp.split(flat, ends, axis=-1)
        batch = flat.shape[:-1]
        return self.structure.unflatten(
            [part.reshape(batch + shape) for part, shape in zip(parts, self.shapes, strict=True)]
        )


@dataclass(frozen=True)
class StructuredField:
    """A flat vector field around ``vector_field(t, state, predictors, covariates)``."""

    fn: Callable[..., Any]
    layout: StateLayout

    def __call__(self, t: Any, y: Array, predictors: Any, covariates: Any) -> Array:
        rates = self.fn(t, self.layout.unravel(y), predictors, covariates)
        return self.layout.ravel(rates, what="the return value of vector_field").astype(y.dtype)


@dataclass(frozen=True)
class StructuredSimulation:
    """A flat ``simulate_fn`` around one that takes and returns the pytree."""

    fn: Callable[..., Any]
    layout: StateLayout

    def __call__(self, predictors: Any, ts: Array, covariates: Any, y0: Array, solver: Any) -> Any:
        result = self.fn(predictors, ts, covariates, self.layout.unravel(y0), solver)
        if isinstance(result, diffrax.Solution):
            if result.ys is None:
                return result  # simulation_state explains this one
            result = result.ys
        return self.layout.ravel(result, (ts.shape[0],), what="the state simulate_fn returned")


@dataclass(frozen=True)
class StructuredStart:
    """A flat ``initial_state_fn`` around one that takes and returns the pytree."""

    fn: Callable[..., Any]
    layout: StateLayout

    def __call__(self, y0: Array, predictors: Any, covariates: Any) -> Array:
        start = self.fn(self.layout.unravel(y0), predictors, covariates)
        return self.layout.ravel(start, what="the return value of initial_state_fn")


@dataclass(frozen=True)
class StructuredReader:
    """A function of the flat state around one of the pytree.

    ``state_to_output`` gets ``[T, *shape]`` leaves and ``trajectory_penalty_fn``
    ``[N, T, *shape]`` ones. A pytree passed directly goes through as it is, so
    ``model.state_to_output(trajectory.state)`` works.
    """

    fn: Callable[..., Any]
    layout: StateLayout

    def __call__(self, state: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(state, jax.Array | np.ndarray):
            state = self.layout.unravel(jnp.asarray(state))
        return self.fn(state, *args, **kwargs)


STRUCTURED = (StructuredField, StructuredSimulation, StructuredStart, StructuredReader)


def structured(wrapper: type, fn: Callable[..., Any], layout: StateLayout | None) -> Any:
    """``fn`` inside ``wrapper``, unless there is no layout or it is wrapped already."""
    return fn if layout is None or isinstance(fn, STRUCTURED) else wrapper(fn, layout)


def user_function(fn: Any) -> Any:
    """The function the user wrote, out of any wrapper from this module."""
    return fn.fn if isinstance(fn, STRUCTURED) else fn
