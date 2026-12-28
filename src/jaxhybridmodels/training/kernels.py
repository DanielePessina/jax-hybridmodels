"""Public gradient-kernel builders for writing your own training loop.

The stock trainers (:func:`jaxhybridmodels.training.train_with_optax`,
:func:`jaxhybridmodels.training.train_with_evosax`) are assembled from
these pieces. They are public so that a custom loop (different accumulation, a custom
regulariser, per-bucket weighting, a custom schedule) can compose the same
kernels the framework uses instead of forking the trainer.

Unlike the trainers, the kernels take a model's pieces (``simulate_fn``,
``state_to_output``, ``solver``) rather than a ``HybridModel``, so a loop
can swap any of them. Every builder takes keyword arguments only, except
:func:`build_dataset_score`, which wraps a scorer built here around a
dataset.

A training *step* in this library is one full pass over every bucket,
accumulating per-bucket gradients, then a single optimiser update. The
kernels here are the compiled pieces that step makes:

- :func:`build_bucket_step`: one jitted ``bucket_step(predictors, bp,
  horizon, share) -> (loss, grads)`` per bucket shape. The **bound** penalty is
  *not* here; a configured **trajectory** penalty is, added to the loss
  inside the same forward pass (one charge per bucket, since each bucket's
  trajectories differ).
- :func:`build_score_bucket`: a forward-only scorer (no backward pass),
  for sweeps like the tournament where gradients would be wasted.
- :func:`build_dataset_score`: that scorer combined over a whole dataset,
  which is how a ``validation=`` set is scored.
- :func:`build_penalty_step`: one jitted ``penalty_step(predictors,
  weight, points=()) -> (penalty, weighted_grads)`` per step, evaluated
  outside the bucket loop because it reads only the predictors tree and
  its point arrays. This is the bound penalty's slot: once per step, not
  once per bucket, at the per-leaf point arrays selected host-side by
  :func:`jaxhybridmodels.penalties.select_penalty_points`.
- :func:`build_apply_update`: one jitted ``apply_update(predictors,
  grads, opt_state)``; the single optimiser update per step.

``bucket_step`` is ``eqx.filter_jit``-decorated and closed over the
``trainable`` mask, so ``eqx.partition`` and ``eqx.filter_value_and_grad``
never leak into the caller. The pieces compose over any pytree shape that
``eqx.partition`` can walk.

One trace per bucket shape (R-T5): the caller loops over
``dataset.bucket_payloads`` in Python, calling ``bucket_step`` once per
bucket, so each distinct shape compiles exactly once. Keep that Python
loop *outside* any jit.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, ArrayLike

from jaxhybridmodels._hooks import observe_bucket
from jaxhybridmodels.data import BucketPayload, Dataset, horizon_rows
from jaxhybridmodels.losses import Pooling
from jaxhybridmodels.solver import SolverConfig, map_rows, simulation_state

# What counts as a fit failing rather than a bug: a solver error and a
# non-finite loss. Narrow on purpose. Catching everything would also swallow
# shape bugs in the user's simulate_fn and framework bugs, and report them as
# a run that merely stopped early.
FIT_FAILURES: tuple[type[BaseException], ...] = (
    FloatingPointError,
    jax.errors.JaxRuntimeError,
    eqx.EquinoxRuntimeError,
)


def failure_summary(exc: BaseException) -> str:
    """One line saying why a fit failed, for a warning or a UI message.

    An Equinox runtime error opens with a stack listing and a long explanation
    of how to debug under JIT. The line the user needs, such as "The maximum
    number of solver steps was reached", follows the error's own class name.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    marker = "EquinoxRuntimeError: "
    for line in lines:
        if marker in line:
            return line.split(marker, 1)[1]
    return lines[0] if lines else type(exc).__name__


# Four times the ``SolverConfig`` default. Past this, more steps rarely fix a
# solve that keeps running out: the problem is stiffness, not the budget.
_LARGE_STEP_BUDGET = 16384
_MAX_NAMED_EXPERIMENTS = 5


def _step_budget_advice(exc: BaseException, solver: SolverConfig) -> str:
    """What to try for an exhausted step budget, since "increase it" is not always right."""
    if "maximum number of solver steps" not in str(exc):
        return ""
    if solver.max_steps < _LARGE_STEP_BUDGET:
        return f"max_steps is {solver.max_steps}; a stiff or long solve may need more."
    if isinstance(solver.solver, diffrax.AbstractImplicitSolver):
        return (
            f"max_steps is already {solver.max_steps} with an implicit solver, so more steps "
            "are unlikely to help. Try another implicit solver such as diffrax.Kvaerno3, and "
            "tighter bounds on rates."
        )
    return (
        f"max_steps is already {solver.max_steps}, so more steps are unlikely to help. This "
        "usually means a stiff system: try an implicit solver such as diffrax.Kvaerno3, and "
        "tighter bounds on rates."
    )


def _where_solves_fail(
    predictors: Any,
    dataset: Dataset,
    *,
    simulate_fn: Callable[..., Array],
    solver: SolverConfig,
) -> str:
    """Re-solve every bucket without raising, and say which experiments fail.

    The error from inside ``vmap`` cannot name a row, but a row whose solve
    failed comes back non-finite once ``throw`` is off. A ``simulate_fn`` that
    ignores ``solver.throw`` raises again, and only its bucket can be named.
    """
    quiet = dataclasses.replace(solver, throw=False)
    solve = eqx.filter_jit(simulate_bucket)
    failed: list[str] = []
    for b, bp in enumerate(dataset.bucket_payloads):
        try:
            state = solve(predictors, bp, simulate_fn=simulate_fn, solver=quiet)
        except FIT_FAILURES:
            failed.append(f"bucket {b} (shape {tuple(bp.ts.shape)})")
            continue
        rows = np.asarray(jnp.isfinite(state).reshape(state.shape[0], -1).all(axis=1))
        failed += [
            exp.exp_id
            for exp, (bucket, row) in zip(dataset.experiments, dataset._locations, strict=True)
            if bucket == b and not rows[row]
        ]
    if not failed:
        return ""
    shown = ", ".join(failed[:_MAX_NAMED_EXPERIMENTS])
    more = len(failed) - _MAX_NAMED_EXPERIMENTS
    return f"Failing: {shown}{f' and {more} more' if more > 0 else ''}."


def failure_details(
    exc: BaseException,
    predictors: Any,
    *,
    dataset: Dataset,
    simulate_fn: Callable[..., Array],
    solver: SolverConfig,
) -> str:
    """Where a fit failed and what to try, to follow :func:`failure_summary`.

    ``predictors`` are the values that failed, or None when no single set of
    values is known, as in a population. Runs only once a fit has failed. It
    explains an error that is already on its way to the user, so a problem in
    here must not replace that error.
    """
    parts = [_step_budget_advice(exc, solver)]
    if predictors is not None:
        try:
            parts.insert(
                0, _where_solves_fail(predictors, dataset, simulate_fn=simulate_fn, solver=solver)
            )
        except Exception:  # noqa: BLE001
            pass
    return " ".join(part for part in parts if part)


def share_pair(share: ArrayLike) -> Array:
    """A bucket's ``(data, penalty)`` multipliers as one ``[2]`` array.

    A scalar applies to both. Always the same shape, so a kernel called with
    a scalar and with a pair compiles once.
    """
    return jnp.broadcast_to(jnp.asarray(share, dtype=float), (2,))


def split_share(share: Array) -> tuple[Array, Array]:
    """A bucket's ``(data, penalty)`` multipliers, from a pair or one scalar for both."""
    pair = share_pair(share)
    return pair[0], pair[1]


def apply_length_mask(bp: BucketPayload, horizon: Array) -> BucketPayload:
    """Narrow the bucket's mask to the first ``horizon`` of each experiment's timeline.

    This masks the **loss**, never the integration: the solver still runs the
    full trajectory, and only the measurements in the first ``horizon`` of
    each experiment's time span are scored (see
    :func:`~jaxhybridmodels.data.horizon_rows`). That is what keeps a
    long-horizon divergence from drowning the gradient early in a run.

    ``horizon`` stays traced rather than becoming a Python branch, so a
    phase that changes it costs no recompile. Each experiment's first
    measurement, in any channel, is always kept. A loss that reads only
    channels first measured later can still score nothing at a small horizon.
    """
    keep = horizon_rows(bp.ts, bp.mask.any(axis=-1), horizon)
    mask = bp.mask & keep[:, :, None]
    return bp._replace(mask=mask, n_obs=mask.sum().astype(bp.n_obs.dtype))


def simulate_bucket(
    predictors: Any,
    bp: BucketPayload,
    *,
    simulate_fn: Callable[..., Array],
    solver: SolverConfig,
) -> Array:
    """Simulate every experiment in the bucket, returning the **full state**.

    ``[N, T, S]``, the state *before* ``state_to_output``. Needed by
    trajectory-aware penalties, which read extra ODE components (see
    :mod:`jaxhybridmodels.penalties`). Uncompiled, like :func:`predict_bucket_obs`;
    each caller traces it into its own kernel. ``simulate_fn`` may return the
    ``[T, S]`` array or a ``diffrax.Solution``, whose ``ys`` is taken.
    """

    def per_experiment(ts: Array, covariates: dict[str, Array], y0: Array) -> Array:
        return simulation_state(simulate_fn(predictors, ts, covariates, y0, solver))

    return map_rows(per_experiment, (bp.ts, bp.covariates, bp.y0), solver.batch_size)


def predict_bucket_obs(
    predictors: Any,
    bp: BucketPayload,
    *,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
) -> Array:
    """Simulate every experiment in the bucket and project to ``[N, T, D]``.

    The uncompiled shared core behind both ``HybridModel.predict`` and the
    training kernels.
    Each caller wraps it in its own ``eqx.filter_jit``, which is what keeps
    the training and prediction jit caches separate (R-J1): this body is
    traced into whichever kernel calls it.
    """
    full = simulate_bucket(predictors, bp, simulate_fn=simulate_fn, solver=solver)
    return observe_bucket(state_to_output, full, predictors, bp)


def build_bucket_step(
    *,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    loss_fn: Callable[[Array, BucketPayload], Array],
    trainable: Any,
    trajectory_penalty_fn: Callable[[Array, BucketPayload], Array] | None = None,
    trajectory_penalty_weight: float = 0.0,
) -> Callable[..., tuple[Array, Any]]:
    """Return ``bucket_step(predictors, bp, horizon=1.0, share=1.0) -> (loss, grads)``.

    ``horizon`` is the leading fraction of each experiment's timeline that
    the loss scores. ``share`` weights the bucket in the dataset loss: a
    ``(data, penalty)`` pair from :meth:`~jaxhybridmodels.losses.Pooling.shares`
    multiplies the data loss and the trajectory penalty, and a scalar
    multiplies both. With the pooling shares, the plain sum over buckets is
    the loss over the whole dataset. One
    trace per bucket shape (R-T5): a new horizon or share does not retrace.

    Takes no ``opt_state``: the optimiser update lives in a separate jitted
    ``apply_update``, and the **bound** penalty is charged once per step by
    :func:`build_penalty_step`, outside the bucket loop. This kernel
    charges the data loss (plus any configured trajectory penalty, below).

    ``trajectory_penalty_fn`` is the trajectory-aware counterpart, and the
    exception to that: it reads the **full state** ``[N, T, S]`` (penalty
    accumulators included) and the bucket payload, and returns a scalar
    added to the data loss inside the same forward pass. Because it reads
    per-bucket trajectories, it is charged **per bucket**: every bucket
    in a step contributes its own trajectory penalty, unlike the bound
    penalty's once-per-step charge. When it is ``None`` (the default) the loss
    is the data term alone.
    """

    def loss_eval(
        diff_predictors: Any,
        static_predictors: Any,
        bp_masked: BucketPayload,
        share: Array,
    ) -> Array:
        # ``eqx.combine`` walks any pytree shape, so the container is never
        # inspected before the recombined tree goes to simulate_fn.
        predictors = eqx.combine(diff_predictors, static_predictors)
        full_state = simulate_bucket(
            predictors,
            bp_masked,
            simulate_fn=simulate_fn,
            solver=solver,
        )
        pred_obs = observe_bucket(state_to_output, full_state, predictors, bp_masked)
        return _shared_terms(loss_fn(pred_obs, bp_masked), full_state, bp_masked, share)

    def _shared_terms(
        data: Array, full_state: Array, bp_masked: BucketPayload, share: Array
    ) -> Array:
        data_share, penalty_share = split_share(share)
        loss = data_share * data
        if trajectory_penalty_fn is not None and trajectory_penalty_weight != 0.0:
            penalty = trajectory_penalty_fn(full_state, bp_masked)
            loss = loss + penalty_share * trajectory_penalty_weight * penalty
        return loss

    grad_fn = eqx.filter_value_and_grad(loss_eval)

    @eqx.filter_jit
    def jitted_step(
        predictors: Any, bp: BucketPayload, horizon: Array, share: Array
    ) -> tuple[Array, Any]:
        bp_masked = apply_length_mask(bp, horizon)
        diff_part, static_part = eqx.partition(predictors, trainable)
        return grad_fn(diff_part, static_part, bp_masked, share)

    def bucket_step(
        predictors: Any, bp: BucketPayload, horizon: ArrayLike = 1.0, share: ArrayLike = 1.0
    ) -> tuple[Array, Any]:
        # Arrays, because filter_jit treats a Python float as static and
        # would recompile for each new value.
        return jitted_step(predictors, bp, jnp.asarray(horizon, dtype=float), share_pair(share))

    return bucket_step


def build_score_bucket(
    *,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    loss_fn: Callable[[Array, BucketPayload], Array],
    trajectory_penalty_fn: Callable[[Array, BucketPayload], Array] | None = None,
    trajectory_penalty_weight: float = 0.0,
) -> Callable[..., Array]:
    """Return a forward-only ``score_bucket(predictors, bp, horizon=1.0, share=1.0) -> loss``.

    Scoring through ``bucket_step`` would run a full ``value_and_grad`` and
    discard the gradients, roughly tripling the cost of a scoring sweep.
    This costs one extra compile per bucket shape and pays for itself above
    two attempts. The returned score includes the data loss and, when
    configured, the trajectory penalty; the bound penalty remains
    outside this per-bucket scorer.
    """

    @eqx.filter_jit
    def jitted_score(predictors: Any, bp: BucketPayload, horizon: Array, share: Array) -> Array:
        bp_masked = apply_length_mask(bp, horizon)
        full_state = simulate_bucket(predictors, bp_masked, simulate_fn=simulate_fn, solver=solver)
        pred_obs = observe_bucket(state_to_output, full_state, predictors, bp_masked)
        data_share, penalty_share = split_share(share)
        loss = data_share * loss_fn(pred_obs, bp_masked)
        if trajectory_penalty_fn is not None and trajectory_penalty_weight != 0.0:
            penalty = trajectory_penalty_fn(full_state, bp_masked)
            loss = loss + penalty_share * trajectory_penalty_weight * penalty
        return loss

    def score_bucket(
        predictors: Any, bp: BucketPayload, horizon: ArrayLike = 1.0, share: ArrayLike = 1.0
    ) -> Array:
        # Arrays for the same reason as in ``build_bucket_step``.
        return jitted_score(predictors, bp, jnp.asarray(horizon, dtype=float), share_pair(share))

    return score_bucket


def build_dataset_score(
    score_bucket: Callable[..., Array],
    dataset: Dataset,
    *,
    pooling: Pooling,
    output_channel_names: tuple[str, ...] | None = None,
) -> Callable[[Any], float]:
    """Return ``score(predictors) -> float``, the full-horizon loss over ``dataset``.

    Wraps a :func:`build_score_bucket` kernel over every bucket of
    ``dataset``, combined with ``pooling``'s shares as the trainers combine
    their own loss, so the score is the pooled loss the trainers report.
    ``Objective.pooling(dataset.output_channel_names)`` gives it. The stock
    trainers use it to score a
    ``validation=`` set with the training objective; reusing the trainer's
    own ``score_bucket`` means a bucket shape the two datasets share
    compiles once.

    ``output_channel_names``, when given, must equal the dataset's own,
    since the scorer's loss was resolved against those channels. A
    non-finite score raises ``FloatingPointError``, as it would otherwise
    win or lose every comparison silently. Each call blocks on the result.
    """
    if output_channel_names is not None and dataset.output_channel_names != output_channel_names:
        raise ValueError(
            f"validation channels {dataset.output_channel_names} do not match the "
            f"training channels {output_channel_names}"
        )
    buckets = dataset.bucket_payloads
    if not buckets:
        raise ValueError("validation dataset has no bucket payloads")
    full_horizon = jnp.asarray(1.0)
    shares = pooling.shares(buckets, full_horizon)

    def score(predictors: Any) -> float:
        # Summed on the device and read once: a host read per bucket would
        # serialise the sweep, which runs every step with validation.
        total = sum(
            (
                score_bucket(predictors, bp, full_horizon, share)
                for bp, share in zip(buckets, shares, strict=True)
            ),
            start=jnp.asarray(0.0),
        )
        value = float(total)
        if not math.isfinite(value):
            raise FloatingPointError("validation loss is not finite")
        return value

    return score


def build_penalty_step(
    *,
    bound_penalty_fn: Callable[[Any, tuple[Array, ...]], Array],
    trainable: Any,
) -> Callable[[Any, Array, tuple[Array, ...]], tuple[Array, Any]]:
    """Return ``penalty_step(predictors, weight, points=()) -> (penalty, weighted_grads)``.

    Evaluated once per training step, outside the bucket loop: the penalty
    reads only the predictors tree and its point arrays, so computing it
    inside ``bucket_step`` would repeat one identical evaluation per
    bucket.

    ``points`` are the per-leaf point arrays the penalty is evaluated at
    (the output of :func:`jaxhybridmodels.penalties.select_penalty_points`),
    passed as traced arrays, so a shape change (a phase boundary) retraces
    this small kernel and nothing else. The default ``()`` suits a custom
    ``bound_penalty_fn`` that ignores points.

    ``bound_penalty_fn`` is the regulariser, required here and defaulted to
    :func:`jaxhybridmodels.penalties.bound_penalty` by the stock trainers.
    Passing a different callable (weight decay on inner weights, a
    monotonicity term, ...) is how a custom regulariser composes with the
    loop. It must take ``(predictors, points)`` and return a scalar; a
    custom term that does not need points just ignores them.

    Returns the gradient of ``weight * penalty``, to add straight onto the
    pooled data gradient. ``penalty`` comes back unweighted, since that
    is what gets reported.
    """

    @eqx.filter_jit
    def penalty_step(
        predictors: Any, weight: Array, points: tuple[Array, ...] = ()
    ) -> tuple[Array, Any]:
        diff_part, static_part = eqx.partition(predictors, trainable)

        def weighted(diff: Any, static: Any, w: Array) -> Array:
            preds = eqx.combine(diff, static)
            return w * bound_penalty_fn(preds, points)

        weighted_value, grads = eqx.filter_value_and_grad(weighted)(diff_part, static_part, weight)
        # Report the raw penalty; the weight is a scheduling choice and
        # folding it into the number would make phases incomparable.
        unweighted = jnp.where(weight > 0.0, weighted_value / jnp.maximum(weight, 1e-30), 0.0)
        return unweighted, grads

    return penalty_step


def build_apply_update(
    *, optimizer: optax.GradientTransformation, trainable: Any
) -> Callable[[Any, Any, Any], tuple[Any, Any]]:
    """Return a jitted ``apply_update(predictors, grads, opt_state)``.

    The single optimiser update per training step. Build once per
    optimiser; reuse its returned state across steps, rebuilding only at a
    reset/phase boundary.
    """

    @eqx.filter_jit
    def apply_update(predictors: Any, grads: Any, opt_state: Any) -> tuple[Any, Any]:
        params = eqx.filter(predictors, trainable)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_predictors = eqx.apply_updates(predictors, updates)
        return new_predictors, new_opt_state

    return apply_update
