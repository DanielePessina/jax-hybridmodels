"""Multiple shooting: solve each trajectory as segments that start from trainable nodes.

Single shooting solves each experiment once, from ``y0`` to its last sample.
With a poor starting guess, an oscillating or stiff system, or a long
horizon, that trajectory drifts away from the data early, and the loss stops
measuring how wrong the parameters are. Multiple shooting splits each
trajectory into segments. Segment 0 starts from ``y0``, or from the model's
``initial_state_fn`` of it; every later segment
starts from its own state at its first sample, a **node**, which is trained
alongside the predictors. A penalty on the **gap** where one segment ends
and the next begins pulls the segments back into one trajectory.

A ``TrainingPhase(shooting_segments=K)`` turns it on for one phase, and the schedule
must end in single shooting. Without validation the returned model comes from
that final phase, so it has been fitted as one solve. With ``validation=``
the step with the best validation score wins, which can be in a segmented
phase; its parameters still predict by single shooting, which is what the
validation score measured. The nodes belong to the run and are dropped when
it ends.

Layout
------
Segments are counted in samples. A bucket's ``T`` union timestamps are split
into ``K = min(segments, T-1)`` segments that overlap by one sample: segment
``k`` starts at index ``floor(k(T-1)/K)`` and ends where the next starts, so
their lengths differ by at most one step. Every experiment in a bucket has
the same ``T``, so the layout is fixed when the step compiles. Each segment
is padded to the longest, ``L``, by repeating its end time, which diffrax
accepts, so all of them solve as one ``vmap``.

The **assembled** trajectory takes each index from the segment that starts
at or before it: a node's own sample is scored at the node value. The result
is an ordinary ``[N, T, S]`` state, so ``state_to_output``, the loss, the
horizon mask and trajectory penalties run unchanged.

Nodes
-----
A node is the full state, measured or not. When a segmented phase starts,
the bucket is solved once at the current predictors (``throw=False``) and
each node is read off that solve at its time, so the segments start joined
and the first loss equals the single-shooting one. An experiment whose solve
fails falls back to its starting state at every node.

The optimiser trains ``z`` with ``node = scale * z``. ``scale`` is, per
experiment and state, the largest absolute value along that starting solve,
floored at a thousandth of the bucket's largest for that state, and 1 for a
state that is zero everywhere. Adam then moves each node by a fraction of
its own size whatever its units. The same scale divides the gaps, so the
continuity term ``weight * mean((gap / scale)^2)`` has no units.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from jaxhybridmodels._hooks import observe_bucket, split_initial_state
from jaxhybridmodels.data import BucketPayload, Dataset, horizon_rows
from jaxhybridmodels.solver import SolverConfig, map_rows, simulation_state
from jaxhybridmodels.training.kernels import apply_length_mask, share_pair, split_share

__all__ = [
    "Nodes",
    "SegmentLayout",
    "ShootingKernels",
    "bucket_nodes",
    "build_checked_simulation",
    "build_shooting_kernels",
    "initial_nodes",
    "segment_layout",
    "shoot_bucket",
]


class SegmentLayout(NamedTuple):
    """Where each segment starts and which segment supplies each sample.

    ``segments`` is fewer than asked for only when a bucket has fewer than
    ``segments + 1`` samples, since each segment spans at least one step.
    ``samples[k, j]`` is the union index of segment ``k``'s ``j``-th sample,
    clamped at the segment's own end so a shorter segment repeats its last
    time. ``segment[i]`` and
    ``position[i]`` say which segment supplies union index ``i``, and where in
    it. ``boundaries`` are the union indices of the nodes.
    """

    segments: int
    length: int
    samples: np.ndarray
    segment: np.ndarray
    position: np.ndarray
    boundaries: np.ndarray


def segment_layout(n_times: int, segments: int) -> SegmentLayout:
    """Split ``n_times`` samples into at most ``segments`` overlapping segments.

    Segment ``k`` starts at union index ``floor(k (T-1) / K)``, so the
    ``K = min(segments, T-1)`` segments differ in length by at most one step
    and each holds at least two distinct times. Each segment's last sample is
    the next one's first. All are padded to the longest, ``L``, by repeating
    their end time, so they solve together in one ``vmap``. One sample, or
    one segment, is single shooting.
    """
    if n_times < 2 or segments < 2:
        index = np.arange(n_times)[None, :]
        zeros = np.zeros(n_times, dtype=np.int32)
        return SegmentLayout(
            1, n_times, index, zeros, np.arange(n_times), np.zeros(0, dtype=np.int32)
        )
    steps = n_times - 1
    count = min(segments, steps)
    starts = (np.arange(count) * steps) // count
    ends = np.append(starts[1:], steps)
    length = int(np.max(ends - starts)) + 1
    index = np.minimum(starts[:, None] + np.arange(length)[None, :], ends[:, None])
    # The segment that starts at or before each sample; the final sample
    # belongs to the last segment, whose end it is.
    segment = np.searchsorted(starts, np.arange(n_times), side="right") - 1
    position = np.arange(n_times) - starts[segment]
    return SegmentLayout(count, length, index, segment, position, starts[1:])


def shoot_bucket(
    predictors: Any,
    bp: BucketPayload,
    nodes: Array,
    layout: SegmentLayout,
    *,
    simulate_fn: Callable[..., Any],
    solver: SolverConfig,
) -> tuple[Array, Array]:
    """Solve every segment of every experiment and assemble the trajectory.

    ``nodes`` are physical, ``[N, K-1, S]``. Returns the assembled state
    ``[N, T, S]`` and the gaps ``[N, K-1, S]``, each segment's end state minus
    the next node.
    """
    samples = jnp.asarray(layout.samples)
    segment, position = jnp.asarray(layout.segment), jnp.asarray(layout.position)
    first_state, solve = split_initial_state(simulate_fn)

    def per_experiment(ts: Array, covariates: Any, y0: Array, own: Array) -> tuple[Array, Array]:
        first = first_state(predictors, covariates, y0)
        starts = jnp.concatenate([first[None, :], own.astype(first.dtype)], axis=0)

        def one_segment(seg_ts: Array, start: Array) -> Array:
            return simulation_state(solve(predictors, seg_ts, covariates, start, solver))

        states = jax.vmap(one_segment)(ts[samples], starts)  # [K, L, S]
        gaps = states[:-1, layout.length - 1] - own
        return states[segment, position], gaps

    return map_rows(per_experiment, (bp.ts, bp.covariates, bp.y0, nodes), solver.batch_size)


class ShootingKernels(NamedTuple):
    """The jitted pieces of one segment count.

    ``step(predictors, z, scale, bp, horizon, weight, share)`` returns
    ``((total, (data, continuity)), (predictor_grads, z_grads))``. ``value``
    takes the same arguments and returns ``(data, continuity)`` with no
    backward pass. ``data`` is the loss plus any trajectory penalty on the
    assembled trajectory, and ``continuity`` the weighted gap term, both
    scaled by the bucket's pooling ``share``, a ``(data, penalty)`` pair (see
    :func:`~jaxhybridmodels.training.kernels.build_bucket_step`).
    """

    segments: int
    step: Callable[..., tuple[tuple[Array, tuple[Array, Array]], Any]]
    value: Callable[..., tuple[Array, Array]]


def build_shooting_kernels(
    *,
    segments: int,
    simulate_fn: Callable[..., Any],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    loss_fn: Callable[[Array, BucketPayload], Array],
    trainable: Any,
    trajectory_penalty_fn: Callable[[Array, BucketPayload], Array] | None = None,
    trajectory_penalty_weight: float = 0.0,
) -> ShootingKernels:
    """Build the step and the forward-only value for ``segments`` segments.

    One trace per bucket shape, as for ``build_bucket_step``: the layout is
    read from the bucket's static ``T`` at trace time. ``horizon`` and the
    continuity ``weight`` are traced, so a phase that changes either does
    not recompile.
    """

    def terms(
        predictors: Any,
        z: Array,
        scale: Array,
        bp: BucketPayload,
        horizon: Array,
        weight: Array,
        share: Array,
    ) -> tuple[Array, Array]:
        n_times = int(bp.ts.shape[1])
        layout = segment_layout(n_times, segments)
        full, gaps = shoot_bucket(
            predictors, bp, z * scale, layout, simulate_fn=simulate_fn, solver=solver
        )
        scored = apply_length_mask(bp, horizon)
        data_share, penalty_share = split_share(share)
        pred_obs = observe_bucket(state_to_output, full, predictors, bp)
        data = data_share * loss_fn(pred_obs, scored)
        if trajectory_penalty_fn is not None and trajectory_penalty_weight != 0.0:
            penalty = trajectory_penalty_fn(full, scored)
            data = data + penalty_share * trajectory_penalty_weight * penalty
        if layout.segments == 1:
            return data, jnp.zeros_like(data)
        # A join past the horizon is as unscored as the data there: it would
        # otherwise pull the predictors toward a stretch the phase leaves out.
        # Each experiment is cut at its own horizon, as its data are.
        in_horizon = horizon_rows(bp.ts, bp.mask.any(axis=-1), horizon)
        joined = in_horizon[:, jnp.asarray(layout.boundaries)]  # [N, K-1]
        squared = jnp.where(joined[:, :, None], (gaps / scale) ** 2, 0.0)
        count = jnp.maximum(joined.sum() * gaps.shape[2], 1)
        return data, penalty_share * weight * squared.sum() / count

    def objective(
        diff: tuple[Any, Array],
        static: Any,
        scale: Array,
        bp: BucketPayload,
        horizon: Array,
        weight: Array,
        share: Array,
    ) -> tuple[Array, tuple[Array, Array]]:
        predictors = eqx.combine(diff[0], static)
        data, continuity = terms(predictors, diff[1], scale, bp, horizon, weight, share)
        return data + continuity, (data, continuity)

    grad_fn = eqx.filter_value_and_grad(objective, has_aux=True)

    @eqx.filter_jit
    def jitted_step(
        predictors: Any,
        z: Array,
        scale: Array,
        bp: BucketPayload,
        horizon: Array,
        weight: Array,
        share: Array,
    ) -> tuple[tuple[Array, tuple[Array, Array]], Any]:
        diff, static = eqx.partition(predictors, trainable)
        return grad_fn((diff, z), static, scale, bp, horizon, weight, share)

    @eqx.filter_jit
    def jitted_value(
        predictors: Any,
        z: Array,
        scale: Array,
        bp: BucketPayload,
        horizon: Array,
        weight: Array,
        share: Array,
    ) -> tuple[Array, Array]:
        return terms(predictors, z, scale, bp, horizon, weight, share)

    def step(
        predictors: Any,
        z: Array,
        scale: Array,
        bp: BucketPayload,
        horizon: ArrayLike = 1.0,
        weight: ArrayLike = 1.0,
        share: ArrayLike = 1.0,
    ) -> tuple[tuple[Array, tuple[Array, Array]], Any]:
        # Arrays, because filter_jit treats a Python float as static.
        return jitted_step(predictors, z, scale, bp, *_traced(horizon, weight), share_pair(share))

    def value(
        predictors: Any,
        z: Array,
        scale: Array,
        bp: BucketPayload,
        horizon: ArrayLike = 1.0,
        weight: ArrayLike = 1.0,
        share: ArrayLike = 1.0,
    ) -> tuple[Array, Array]:
        return jitted_value(predictors, z, scale, bp, *_traced(horizon, weight), share_pair(share))

    return ShootingKernels(segments, step, value)


def _traced(*values: ArrayLike) -> tuple[Array, ...]:
    return tuple(jnp.asarray(value, float) for value in values)


def build_checked_simulation(
    *, simulate_fn: Callable[..., Any], solver: SolverConfig
) -> Callable[[Any, BucketPayload], tuple[Array, Array]]:
    """``simulate(predictors, bp) -> (states [N, T, S], solved [N])``, never raising.

    The nodes start on this solve. It runs with ``throw=False``, so an
    experiment whose solve fails comes back unsolved instead of ending the
    run. Its states are then its starting state at every time, so its nodes
    fall back to that.
    """
    quiet = dataclasses.replace(solver, throw=False)
    first_state, solve = split_initial_state(simulate_fn)

    @eqx.filter_jit
    def simulate(predictors: Any, bp: BucketPayload) -> tuple[Array, Array]:
        def one(ts: Array, covariates: Any, y0: Array) -> tuple[Array, Array]:
            first = first_state(predictors, covariates, y0)
            states = simulation_state(solve(predictors, ts, covariates, first, quiet))
            solved = jnp.all(jnp.isfinite(states))
            return jnp.where(solved, states, first[None, :].astype(states.dtype)), solved

        return map_rows(one, (bp.ts, bp.covariates, bp.y0), solver.batch_size)

    return simulate


class Nodes(NamedTuple):
    """Per-bucket node latents and their scales: ``z [N, K-1, S]``, ``scale [N, 1, S]``."""

    z: tuple[Array, ...]
    scale: tuple[Array, ...]


def bucket_nodes(
    predictors: Any,
    bp: BucketPayload,
    segments: int,
    simulate: Callable[[Any, BucketPayload], tuple[Array, Array]],
) -> tuple[Array, Array]:
    """One bucket's ``(z, scale)``, on a solve at ``predictors``, or at the start where it fails."""
    states, _ = simulate(predictors, bp)
    own = jnp.max(jnp.abs(states), axis=1)  # [N, S]
    floor = 1e-3 * jnp.max(own, axis=0, keepdims=True)
    scale = jnp.maximum(own, floor)
    scale = jnp.where(scale > 0, scale, 1.0)[:, None, :]
    layout = segment_layout(int(bp.ts.shape[1]), segments)
    nodes = states[:, jnp.asarray(layout.boundaries, dtype=jnp.int32)]
    return nodes / scale, scale


def initial_nodes(
    predictors: Any,
    dataset: Dataset,
    segments: int,
    simulate: Callable[[Any, BucketPayload], tuple[Array, Array]],
) -> Nodes:
    """Every bucket's nodes, from :func:`bucket_nodes`."""
    pairs = [bucket_nodes(predictors, bp, segments, simulate) for bp in dataset.bucket_payloads]
    return Nodes(tuple(z for z, _ in pairs), tuple(scale for _, scale in pairs))
