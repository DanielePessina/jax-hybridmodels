"""``KANPredictor``, a Kolmogorov-Arnold network written in Equinox.

A Kolmogorov-Arnold network (KAN) puts the learnable nonlinearity on the
*edges*, as a B-spline expansion per connection, where an MLP uses a fixed
activation on the nodes and learns a weight matrix. Each edge from input
``i`` to output ``o`` computes::

    c_spl[o, i] * sum_j c_basis[o, i, j] * B_j(x_i) + c_res[o, i] * silu(x_i)

and a layer sums its edges over ``i`` and adds a ``bias``. The ``B_j`` are
cubic B-splines on a uniform grid. The grid is fixed by the static fields, so
only the four coefficient arrays are pytree leaves.

The layer equations, default initialisation and parameter names follow the
spline layer of jaxkan (https://github.com/srigas/jaxkan), which is
distributed under this licence:

    MIT License

    Copyright (c) 2024 Spyros Rigas, Michalis Papachristou

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

# ruff: noqa: F722

from __future__ import annotations

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float

from jaxhybridmodels.predictors.base import Predictor

# Two names for one function. jaxkan's "base" and "spline" layers differ only in
# how they store the coefficients, so both are accepted and computed the same way.
_SUPPORTED_BASES: tuple[str, ...] = ("spline", "base")
_SPLINE_ORDER_K: int = 3


def _bspline_basis(
    x: Float[Array, " n"], grid_size: int, grid_range: tuple[float, float]
) -> Float[Array, "n G+k"]:
    """The ``grid_size + k`` cubic B-splines at each ``x``, by the Cox-de Boor recursion.

    The knots are uniform and run ``k`` cells past ``grid_range`` on either
    side, so the basis sums to 1 inside the range and is 0 more than ``k``
    cells outside it. They are a NumPy constant, built from Python numbers
    only, so nothing here is traced or trained.
    """
    k = _SPLINE_ORDER_K
    lower, upper = grid_range
    cells = np.arange(-k, grid_size + k + 1)
    # ``float`` is weak, so a float32 input keeps float32 knots under x64.
    x = jnp.asarray(x, dtype=jnp.result_type(x, float))
    knots = jnp.asarray(cells * ((upper - lower) / grid_size) + lower, dtype=x.dtype)
    x = x[:, None]
    basis = ((x >= knots[:-1]) & (x < knots[1:])).astype(x.dtype)
    for order in range(1, k + 1):
        left = (x - knots[: -(order + 1)]) / (knots[order:-1] - knots[: -(order + 1)])
        right = (knots[order + 1 :] - x) / (knots[order + 1 :] - knots[1:-order])
        basis = left * basis[:, :-1] + right * basis[:, 1:]
    return basis


class _SplineLayer(eqx.Module):
    """One KAN layer, ``[n_in] -> [n_out]``. The module docstring has the equation."""

    # Alphabetical, the order jaxkan's state flattened to, so a file that
    # ``save_predictors`` wrote for the earlier jaxkan-backed "spline" KAN still reads.
    bias: Float[Array, " n_out"]
    c_basis: Float[Array, "n_out n_in G+k"]
    c_res: Float[Array, "n_out n_in"]
    c_spl: Float[Array, "n_out n_in"]
    grid_size: int = eqx.field(static=True)
    grid_range: tuple[float, float] = eqx.field(static=True)

    def __init__(
        self,
        n_in: int,
        n_out: int,
        *,
        grid_size: int,
        grid_range: tuple[float, float],
        key: Array,
    ) -> None:
        k_res, k_basis = jr.split(key)
        self.bias = jnp.zeros(n_out)
        self.c_basis = 0.1 * jr.normal(k_basis, (n_out, n_in, grid_size + _SPLINE_ORDER_K))
        glorot = jax.nn.initializers.glorot_uniform(in_axis=-1, out_axis=-2)
        self.c_res = glorot(k_res, (n_out, n_in), jnp.result_type(float))
        self.c_spl = jnp.ones((n_out, n_in))
        self.grid_size = grid_size
        self.grid_range = grid_range

    def __call__(self, x: Float[Array, " n_in"]) -> Float[Array, " n_out"]:
        basis = _bspline_basis(x, self.grid_size, self.grid_range)
        spline = jnp.einsum("oij,oi,ij->o", self.c_basis, self.c_spl, basis)
        return spline + self.c_res @ jax.nn.silu(x) + self.bias


class KANPredictor(Predictor):
    """Kolmogorov-Arnold network ``Float[Array, "in_size"] -> Float[Array, "out_size"]``.

    A KAN learns a B-spline expansion on each edge instead of a weight matrix
    per layer. Only ``layers`` carries trainable weights; the rest is metadata.

    Attributes
    ----------
    layers : tuple
        One spline layer per consecutive pair of widths, holding the arrays
        ``bias``, ``c_basis``, ``c_res`` and ``c_spl``.
    in_size, out_size : int
        Input / output dimensionality (static).
    hidden_widths : tuple[int, ...]
        Widths of the hidden KAN layers in order (static). Empty for a single
        layer from ``in_size`` to ``out_size``.
    grid_size : int
        Number of spline grid intervals (static).
    basis : str
        ``"spline"`` or ``"base"`` (static). Both compute the same function;
        the second name is kept so existing code still runs.
    grid_range : tuple[float, float]
        The input interval the spline grid covers (static).
        The basis sums to 1 inside it and fades to 0 a few grid cells
        outside, leaving only the silu residual. Inside a
        ``BoundedPredictor`` a boxed input arrives as a logit, which reaches
        about +-2.9 for the inner 90% of the box, and the default ``(-3, 3)``
        covers that. A KAN fed inputs already in ``[-1, 1]``, outside a
        ``BoundedPredictor``, fits better with ``(-1, 1)``, where its grid
        cells are three times finer.
    """

    layers: tuple[_SplineLayer, ...]
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    hidden_widths: tuple[int, ...] = eqx.field(static=True)
    grid_size: int = eqx.field(static=True)
    basis: str = eqx.field(static=True)
    grid_range: tuple[float, float] = eqx.field(static=True)

    def __init__(
        self,
        *,
        in_size: int,
        out_size: int,
        hidden_widths: tuple[int, ...] = (8,),
        grid_size: int = 5,
        basis: str = "spline",
        grid_range: tuple[float, float] = (-3.0, 3.0),
        key: Array,
    ) -> None:
        """Build the layers, one key each.

        ``key`` is required, not defaulted, so reproducibility never rests on
        a hidden global RNG. Spline coefficients start normal with sd 0.1,
        spline scales at one, residual weights Glorot-uniform and biases at
        zero.
        """
        if basis not in _SUPPORTED_BASES:
            raise ValueError(f"Basis {basis!r} not supported. Available: {list(_SUPPORTED_BASES)}")
        self.in_size = int(in_size)
        self.out_size = int(out_size)
        self.hidden_widths = tuple(int(w) for w in hidden_widths)
        self.grid_size = int(grid_size)
        if self.grid_size < 1:
            raise ValueError(f"KANPredictor grid_size must be at least 1; got {grid_size}")
        self.basis = basis
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))
        if not self.grid_range[0] < self.grid_range[1]:
            raise ValueError(f"KANPredictor grid_range must be increasing; got {grid_range}")
        widths = (self.in_size, *self.hidden_widths, self.out_size)
        keys = jr.split(key, len(widths) - 1)
        self.layers = tuple(
            _SplineLayer(
                n_in, n_out, grid_size=self.grid_size, grid_range=self.grid_range, key=layer_key
            )
            for (n_in, n_out), layer_key in zip(itertools.pairwise(widths), keys, strict=True)
        )

    def __call__(self, x: Float[Array, " in_size"]) -> Float[Array, " out_size"]:
        """Forward pass: ``[in_size] -> [out_size]``."""
        for layer in self.layers:
            x = layer(x)
        return x

    def reinitialized(self, *, key: Array) -> KANPredictor:
        """Return a same-architecture KANPredictor with freshly initialised parameters.

        The re-init protocol used by the tournament. Building a new
        ``KANPredictor`` keeps the per-layer init of ``__init__``, which
        leaf-level normal sampling would replace with a badly scaled scheme.
        """
        return KANPredictor(
            in_size=self.in_size,
            out_size=self.out_size,
            hidden_widths=self.hidden_widths,
            grid_size=self.grid_size,
            basis=self.basis,
            grid_range=self.grid_range,
            key=key,
        )

    def with_zero_final_head(self) -> KANPredictor:
        """Return a copy whose final KAN layer's parameters are all zero.

        Zeroing the readout layer's four trainable arrays makes it produce
        ``zeros(out_size)`` for any input, which inside a
        ``BoundedPredictor`` maps to the midpoint of the box in warped space:
        the geometric mean under a ``log`` warp, and ``edge + log 2`` for a
        one-sided bound under a linear warp (see
        :meth:`MLPPredictor.with_zero_final_head`).

        Earlier layers keep their init, so the feature transformation stays
        non-degenerate. Same intent as
        :meth:`MLPPredictor.with_zero_final_head` over a different
        parameterisation.
        """
        zeroed = jax.tree.map(jnp.zeros_like, self.layers[-1])
        return eqx.tree_at(lambda kp: kp.layers[-1], self, zeroed)
