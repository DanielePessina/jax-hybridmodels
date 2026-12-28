"""The PEtab SciML layers against their definitions, written out with loops."""

from __future__ import annotations

import itertools
from typing import Any

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from jaxhybridmodels._petab_layers import TorchLayer, refused_option, weight_shapes

RNG = np.random.default_rng(0)


def _layer(kind: str, **args: Any) -> Any:
    weights = {
        name: jnp.asarray(RNG.normal(size=s)) for name, s in weight_shapes(kind, args).items()
    }
    return TorchLayer(weights, kind, tuple(sorted(args.items())))


def _windows(
    x: np.ndarray, size: int, stride: int, padding: int, dilation: int, fill: float
) -> Any:
    """Every ``size x size`` window of ``[C, H, W]``: ``{(i, j): [C, size, size]}``."""
    x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), constant_values=fill)
    reach = dilation * (size - 1) + 1
    counts = [(n - reach) // stride + 1 for n in x.shape[1:]]
    return counts, {
        (i, j): x[
            :,
            i * stride : i * stride + reach : dilation,
            j * stride : j * stride + reach : dilation,
        ]
        for i, j in itertools.product(*map(range, counts))
    }


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 0, 1), (2, 1, 1), (1, 2, 2)])
def test_a_convolution_is_a_sum_over_each_window(stride, padding, dilation, groups):
    args = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)
    layer = _layer("Conv2d", in_channels=4, out_channels=6, kernel_size=3, **args)
    x = RNG.normal(size=(4, 9, 8))
    counts, windows = _windows(x, 3, stride, padding, dilation, 0.0)
    want = np.zeros((6, *counts))
    for (i, j), window in windows.items():
        for out in range(6):
            group = out // (6 // groups)
            inside = window[group * (4 // groups) : (group + 1) * (4 // groups)]
            want[out, i, j] = np.sum(inside * layer.weights["weight"][out])
            want[out, i, j] += layer.weights["bias"][out]
    np.testing.assert_allclose(layer(x), want, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(layer(np.stack([x, 2 * x]))[0], want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 0, 1), (2, 1, 1), (1, 2, 2)])
def test_a_transposed_convolution_is_the_adjoint(stride, padding, dilation, groups):
    """``<conv(x), y> == <x, transposed(y)>`` with the same weights, which defines it."""
    args = dict(kernel_size=3, stride=stride, padding=padding, dilation=dilation, groups=groups)
    down = _layer("Conv2d", in_channels=4, out_channels=6, bias=False, **args)
    options = dict(args, in_channels=6, out_channels=4, bias=False)
    up = TorchLayer(down.weights, "ConvTranspose2d", tuple(sorted(options.items())))
    x = RNG.normal(size=(4, 9, 9))
    y = RNG.normal(size=down(x).shape)
    assert up(y).shape == x.shape
    np.testing.assert_allclose(np.sum(down(x) * y), np.sum(x * up(y)), rtol=1e-3)


@pytest.mark.parametrize(("stride", "padding"), [(None, 0), (1, 1)])
def test_pools_reduce_each_window(stride, padding):
    x = np.abs(RNG.normal(size=(2, 7, 6)))
    size = dict(kernel_size=3, stride=stride, padding=padding)

    def expected(reduce: Any, fill: float = 0.0) -> np.ndarray:
        counts, windows = _windows(x, 3, stride or 3, padding, 1, fill)
        out = np.zeros((2, *counts))
        for at, window in windows.items():
            out[(slice(None), *at)] = [reduce(channel) for channel in window]
        return out

    np.testing.assert_allclose(_layer("MaxPool2d", **size)(x), expected(np.max, -np.inf), rtol=1e-5)
    np.testing.assert_allclose(_layer("AvgPool2d", **size)(x), expected(np.mean), rtol=1e-5)
    inside = _layer("AvgPool2d", count_include_pad=False, **size)(x)
    np.testing.assert_allclose(inside, expected(np.nanmean, np.nan), rtol=1e-5)
    if not padding:
        got = _layer("LPPool2d", norm_type=2, kernel_size=3, stride=stride)(x)
        np.testing.assert_allclose(got, expected(lambda w: np.sqrt(np.sum(w**2))), rtol=1e-5)


def test_adaptive_pools_give_the_size_asked_for():
    x = RNG.normal(size=(2, 7))
    # PyTorch's windows for 7 -> 3: they overlap.
    windows = [x[:, 0:3], x[:, 2:5], x[:, 4:7]]
    mean, high = (np.stack([f(w, axis=1) for w in windows], axis=1) for f in (np.mean, np.max))
    np.testing.assert_allclose(_layer("AdaptiveAvgPool1d", output_size=3)(x), mean, rtol=1e-5)
    np.testing.assert_allclose(_layer("AdaptiveMaxPool1d", output_size=3)(x), high, rtol=1e-6)


def test_normalisation_uses_each_samples_own_mean_and_spread():
    x = RNG.normal(3.0, 2.0, size=(2, 4, 50))
    y = np.asarray(_layer("InstanceNorm1d", num_features=4, eps=0.0)(x))
    np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-5)
    np.testing.assert_allclose(y.std(axis=-1), 1.0, rtol=1e-4)
    layer = _layer("LayerNorm", normalized_shape=(4, 50), eps=0.0)
    plain = (x - x.mean(axis=(1, 2), keepdims=True)) / x.std(axis=(1, 2), keepdims=True)
    want = plain * layer.weights["weight"] + layer.weights["bias"]
    np.testing.assert_allclose(layer(x), want, rtol=1e-3, atol=1e-4)


def test_bilinear_and_flatten():
    layer = _layer("Bilinear", in1_features=2, in2_features=3, out_features=4)
    a, b = RNG.normal(size=2), RNG.normal(size=3)
    weight, bias = (np.asarray(layer.weights[name]) for name in ("weight", "bias"))
    want = np.einsum("oij,i,j->o", weight, a, b) + bias
    np.testing.assert_allclose(layer(a, b), want, rtol=1e-4, atol=1e-5)
    x = np.arange(24.0).reshape(2, 3, 4)
    np.testing.assert_array_equal(_layer("Flatten")(x), x.reshape(2, 12))
    np.testing.assert_array_equal(_layer("Flatten", start_dim=0, end_dim=1)(x), x.reshape(6, 4))


def test_a_fresh_start_follows_pytorchs_scale():
    conv = _layer("Conv1d", in_channels=4, out_channels=300, kernel_size=25)
    fresh = conv.reinitialized(key=jr.key(0))
    limit = 1 / np.sqrt(4 * 25)
    for value in fresh.weights.values():
        assert 0.9 * limit < np.abs(value).max() <= limit
    norm = _layer("LayerNorm", normalized_shape=5).reinitialized(key=jr.key(0))
    np.testing.assert_array_equal(norm.weights["weight"], np.ones(5))
    np.testing.assert_array_equal(norm.weights["bias"], np.zeros(5))
    assert not _layer("MaxPool1d", kernel_size=2).reinitialized(key=jr.key(0)).weights


@pytest.mark.parametrize(
    ("kind", "option"),
    [
        ("Conv1d", {"padding_mode": "circular"}),
        ("Conv1d", {"padding": "same"}),
        ("MaxPool1d", {"ceil_mode": True}),
        ("InstanceNorm1d", {"track_running_stats": True}),
    ],
)
def test_options_that_change_the_result_are_refused(kind, option):
    assert refused_option(kind, option) == "{}={!r}".format(*next(iter(option.items())))
