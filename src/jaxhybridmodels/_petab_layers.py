"""The PyTorch layers a PEtab SciML network file may name, beyond ``Linear``.

Weights keep PyTorch's names and shapes, and every option its PyTorch meaning.
A layer that acts on channels and space takes ``[C, *space]``, or ``[N, C, *space]``
for a batch, as PyTorch's do.

Left out on purpose: batch normalisation, whose output for one experiment would
depend on which others are solved with it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array

Args = Mapping[str, Any]
_AXES = {"1d": 1, "2d": 2, "3d": 3}


def _each(value: Any, n: int) -> tuple[int, ...]:
    """One number per axis from a number or a sequence, as PyTorch accepts either."""
    if isinstance(value, str):
        raise ValueError(f"padding {value!r} is not read; give numbers")
    given = tuple(value) if isinstance(value, tuple | list) else (value,) * n
    return tuple(int(v) for v in (given * n if len(given) == 1 else given))


def _same_dtype(x: Array, kernel: Array) -> tuple[Array, Array]:
    """Both in the wider precision, which ``lax`` convolutions ask for."""
    dtype = jnp.result_type(x, kernel)
    return x.astype(dtype), kernel.astype(dtype)


def _batched(fn: Callable[[Array], Array], x: Array, n: int) -> Array:
    """``fn`` on ``[N, C, *space]``, adding and removing the batch axis if ``x`` has none."""
    return fn(x) if x.ndim == n + 2 else fn(x[None])[0]


def _add_bias(y: Array, weights: Mapping[str, Array], n: int) -> Array:
    return y + weights["bias"].reshape(-1, *(1,) * n) if "bias" in weights else y


def _convolve(x: Array, weights: Mapping[str, Array], args: Args, n: int) -> Array:
    x, kernel = _same_dtype(x, weights["weight"])
    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=_each(args.get("stride", 1), n),
        padding=[(p, p) for p in _each(args.get("padding", 0), n)],
        rhs_dilation=_each(args.get("dilation", 1), n),
        feature_group_count=int(args.get("groups", 1)),
    )
    return _add_bias(y, weights, n)


def _convolve_transposed(x: Array, weights: Mapping[str, Array], args: Args, n: int) -> Array:
    """PyTorch's ConvTranspose: the gradient of a convolution with respect to its input."""
    x, kernel = _same_dtype(x, weights["weight"])  # [in, out / groups, *k]
    groups = int(args.get("groups", 1))
    size, space = kernel.shape[2:], tuple(range(2, 2 + n))
    dilation = _each(args.get("dilation", 1), n)
    extra = _each(args.get("output_padding", 0), n)
    edges = [
        d * (k - 1) - p
        for d, k, p in zip(dilation, size, _each(args.get("padding", 0), n), strict=True)
    ]
    # The kernel mirrored, with input and output channels swapped inside each group.
    split = kernel.reshape(groups, kernel.shape[0] // groups, *kernel.shape[1:])
    mirrored = jnp.flip(jnp.swapaxes(split, 1, 2), axis=tuple(a + 1 for a in space))
    y = jax.lax.conv_general_dilated(
        x,
        mirrored.reshape(-1, *mirrored.shape[2:]),
        window_strides=(1,) * n,
        padding=[(e, e + o) for e, o in zip(edges, extra, strict=True)],
        lhs_dilation=_each(args.get("stride", 1), n),
        rhs_dilation=dilation,
        feature_group_count=groups,
    )
    return _add_bias(y, weights, n)


def _pool(kind: str) -> Callable[[Array, Mapping[str, Array], Args, int], Array]:
    def pool(x: Array, weights: Mapping[str, Array], args: Args, n: int) -> Array:
        if args.get("ceil_mode", False):
            raise ValueError("ceil_mode is not read")
        size = _each(args["kernel_size"], n)
        stride = args.get("stride")
        padding = _each(args.get("padding", 0), n)
        window: dict[str, Any] = dict(
            window_dimensions=(1, 1, *size),
            window_strides=(1, 1, *(size if stride is None else _each(stride, n))),
            padding=((0, 0), (0, 0), *((p, p) for p in padding)),
            window_dilation=(1, 1, *_each(args.get("dilation", 1), n)),
        )
        if kind == "max":
            return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, **window)
        if kind == "lp":
            power = float(args["norm_type"])
            return jax.lax.reduce_window(x**power, 0.0, jax.lax.add, **window) ** (1 / power)
        total = jax.lax.reduce_window(x, 0.0, jax.lax.add, **window)
        if args.get("divisor_override"):
            return total / args["divisor_override"]
        if args.get("count_include_pad", True):
            return total / math.prod(size)
        return total / jax.lax.reduce_window(jnp.ones_like(x), 0.0, jax.lax.add, **window)

    return pool


def _pool_to_size(
    reduce: Callable[..., Array],
) -> Callable[[Array, Mapping[str, Array], Args, int], Array]:
    """An adaptive pool. Its windows are boxes, so each axis is reduced on its own."""

    def pool(x: Array, weights: Mapping[str, Array], args: Args, n: int) -> Array:
        given = args["output_size"]
        wanted = tuple(given) if isinstance(given, tuple | list) else (given,) * n
        for axis, count in enumerate(wanted, start=2):
            if count is None:
                continue
            length = x.shape[axis]
            parts = [
                reduce(
                    jax.lax.slice_in_dim(
                        x, i * length // count, -(-(i + 1) * length // count), axis=axis
                    ),
                    axis=axis,
                )
                for i in range(count)
            ]
            x = jnp.stack(parts, axis=axis)
        return x

    return pool


def _normalise(x: Array, axes: tuple[int, ...], args: Args) -> Array:
    centred = x - x.mean(axis=axes, keepdims=True)
    variance = (centred**2).mean(axis=axes, keepdims=True)
    return centred / jnp.sqrt(variance + float(args.get("eps", 1e-5)))


def _instance_norm(x: Array, weights: Mapping[str, Array], args: Args, n: int) -> Array:
    y = _normalise(x, tuple(range(2, 2 + n)), args)
    if "weight" in weights:
        y = y * weights["weight"].reshape(-1, *(1,) * n)
    return _add_bias(y, weights, n)


def _layer_norm(x: Array, weights: Mapping[str, Array], args: Args) -> Array:
    shape = args["normalized_shape"]
    count = len(shape) if isinstance(shape, tuple | list) else 1
    y = _normalise(x, tuple(range(x.ndim - count, x.ndim)), args)
    return y * weights.get("weight", 1.0) + weights.get("bias", 0.0)


def _bilinear(x: Array, z: Array, weights: Mapping[str, Array], args: Args) -> Array:
    y = jnp.einsum("...i,oij,...j->...o", x, weights["weight"], z)
    return y + weights["bias"] if "bias" in weights else y


def flatten(x: Array, start_dim: int = 0, end_dim: int = -1) -> Array:
    """``torch.flatten``."""
    start, end = start_dim % x.ndim, end_dim % x.ndim
    return x.reshape(*x.shape[:start], -1, *x.shape[end + 1 :])


_SPATIAL: dict[str, Callable[[Array, Mapping[str, Array], Args, int], Array]] = {
    "Conv": _convolve,
    "ConvTranspose": _convolve_transposed,
    "MaxPool": _pool("max"),
    "AvgPool": _pool("avg"),
    "LPPool": _pool("lp"),
    "AdaptiveMaxPool": _pool_to_size(jnp.max),
    "AdaptiveAvgPool": _pool_to_size(jnp.mean),
    "InstanceNorm": _instance_norm,
}
_OTHER = ("Bilinear", "LayerNorm", "Flatten")
DROPOUT = ("Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout")
"""Layers that do nothing once a network is trained, which is how they are read."""


def known(kind: str) -> bool:
    return kind in _OTHER or kind in DROPOUT or (kind[:-2] in _SPATIAL and kind[-2:] in _AXES)


def refused_option(kind: str, args: Args) -> str | None:
    """An option of this layer that is not read, as text, or None."""
    options: dict[str, tuple[Any, ...]] = {
        "padding_mode": ("zeros",),
        "ceil_mode": (False,),
        "return_indices": (False,),
        "track_running_stats": (False,),
    }
    for name, allowed in options.items():
        if name in args and args[name] not in allowed:
            return f"{name}={args[name]!r}"
    return f"padding={args['padding']!r}" if isinstance(args.get("padding"), str) else None


def weight_shapes(kind: str, args: Args) -> dict[str, tuple[int, ...]]:
    """The arrays a layer needs, by PyTorch's names and shapes."""
    bias = bool(args.get("bias", True))
    if kind[:-2] in ("Conv", "ConvTranspose"):
        n, groups = _AXES[kind[-2:]], int(args.get("groups", 1))
        inside, outside = int(args["in_channels"]), int(args["out_channels"])
        first, second = (inside, outside) if "Transpose" in kind else (outside, inside)
        weight = (first, second // groups, *_each(args["kernel_size"], n))
        size = outside
    elif kind == "Bilinear":
        size = int(args["out_features"])
        weight = (size, int(args["in1_features"]), int(args["in2_features"]))
    elif kind == "LayerNorm" and args.get("elementwise_affine", True):
        shape = args["normalized_shape"]
        weight = tuple(shape) if isinstance(shape, tuple | list) else (int(shape),)
        return {"weight": weight, **({"bias": weight} if bias else {})}
    elif kind.startswith("InstanceNorm") and args.get("affine", False):
        size = int(args["num_features"])
        weight = (size,)
    else:
        return {}
    return {"weight": weight, **({"bias": (size,)} if bias else {})}


class TorchLayer(eqx.Module):
    """One layer of a PEtab SciML network, with its weights under PyTorch's names."""

    weights: dict[str, Array]
    kind: str = eqx.field(static=True)
    args: tuple[tuple[str, Any], ...] = eqx.field(static=True)

    def __call__(self, *inputs: Array) -> Array:
        x, args = inputs[0], dict(self.args)
        if self.kind in DROPOUT:
            return x
        if self.kind == "Flatten":
            return flatten(x, args.get("start_dim", 1), args.get("end_dim", -1))
        if self.kind == "LayerNorm":
            return _layer_norm(x, self.weights, args)
        if self.kind == "Bilinear":
            return _bilinear(x, inputs[1], self.weights, args)
        n = _AXES[self.kind[-2:]]
        layer = _SPATIAL[self.kind[:-2]]
        return _batched(lambda batch: layer(batch, self.weights, args, n), x, n)

    def reinitialized(self, *, key: Array) -> TorchLayer:
        """Fresh weights on PyTorch's scale: ones and zeros for a normalisation layer,
        otherwise uniform within ``1 / sqrt(fan_in)``."""
        if not self.weights:
            return self
        weight = self.weights["weight"]
        if "Norm" in self.kind:
            fresh = {"weight": jnp.ones_like(weight), "bias": jnp.zeros_like(weight)}
            return eqx.tree_at(lambda m: m.weights, self, {n: fresh[n] for n in self.weights})
        limit = 1 / math.sqrt(
            weight.shape[1] * (1 if self.kind == "Bilinear" else math.prod(weight.shape[2:]))
        )
        keys = jr.split(key, len(self.weights))
        drawn = {
            name: jr.uniform(k, value.shape, value.dtype, -limit, limit)
            for k, (name, value) in zip(keys, self.weights.items(), strict=True)
        }
        return eqx.tree_at(lambda m: m.weights, self, drawn)
