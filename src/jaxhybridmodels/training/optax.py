"""Gradient training loop for hybrid mechanistic models, driven by Optax.

One training **step** is one full pass over every bucket: per-bucket
gradients from ``bucket_step`` (jitted, one trace per bucket shape),
each weighted by its pooling share and summed, then a single
``optimizer.update``. A bucket is
not a step, and there is no minibatching.

What is minimised (loss, channel weights, penalties) is an
:class:`~jaxhybridmodels.Objective`, passed as ``objective=``; the config
here holds only how to minimise it.

A run is a sequence of **phases**, contiguous blocks of steps sharing
hyperparameters. Each is a ``TrainingPhase`` with its own step count,
learning rate (a float or an optax schedule), optimizer, loss horizon,
reset flag, shooting segments and optional bound-penalty override, held in
``OptaxTrainingConfig.phases``. Phases are how a run
changes strategy partway through, say a coarse pass at a high learning
rate followed by a slow refinement.

Before the phases the loop can try **restarts**: re-initialise the
predictors several times from different keys, train each candidate and the
starting values briefly, and keep the one with the lowest tracked loss (data
plus any trajectory penalty). Internally this is called the tournament. It
escapes an unlucky
initial draw, which matters because a hybrid ODE model can be
unrecoverable from a bad start. It reuses the main loop's compiled
kernels, so it adds no compilation cost.
"""

# ruff: noqa: F722

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, InitVar, dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array

from jaxhybridmodels._fit_summary import _tournament_line
from jaxhybridmodels.data import (
    BucketPayload,
    Data,
    Dataset,
    make_bootstrap_dataset,
)
from jaxhybridmodels.losses import Pooling
from jaxhybridmodels.objective import Objective, ResolvedObjective, resolve_objective
from jaxhybridmodels.penalties import (
    PenaltyPointSource,
    data_penalty_points,
    select_penalty_points,
)
from jaxhybridmodels.predictors.base import reinitialize_pytree
from jaxhybridmodels.results import FitHistory, FitResult, StopReason
from jaxhybridmodels.rng import fold
from jaxhybridmodels.solver import SolverConfig
from jaxhybridmodels.trainable import FreezeSpec, trainable_mask
from jaxhybridmodels.training.kernels import (
    FIT_FAILURES,
    build_apply_update,
    build_bucket_step,
    build_dataset_score,
    build_penalty_step,
    build_score_bucket,
    failure_details,
    failure_summary,
)
from jaxhybridmodels.training.shooting import (
    Nodes,
    ShootingKernels,
    bucket_nodes,
    build_checked_simulation,
    build_shooting_kernels,
    initial_nodes,
)
from jaxhybridmodels.ui.base import SilentUI, TrainingUI, close_run_on_error
from jaxhybridmodels.ui.optax import RichTrainingUI
from jaxhybridmodels.ui.plain import PlainTrainingUI, live_display_available

if TYPE_CHECKING:
    from jaxhybridmodels.model import HybridModel

# An optimizer entry may be a registered name ("adamw"), a factory taking
# ``learning_rate`` and returning an ``optax.GradientTransformation``, or a
# ready-made transformation instance. Names and factories are wrapped in
# ``optax.inject_hyperparams`` so a phase boundary can move the learning
# rate; a raw instance has its own state and cannot be re-hyperparametrised.
OptimizerSpec = str | Callable[[float], optax.GradientTransformation] | optax.GradientTransformation


# R-T7 allows a tournament attempt to fail on a diffrax error or a
# non-finite loss. Anything else is a bug in user or framework code and
# must reach the user instead of being retried with a different seed.
@dataclass(frozen=True)
class TrainingPhase:
    """One contiguous block of Optax steps with its own schedule settings.

    Attributes
    ----------
    steps : int
        Step budget for the phase. At least 1.
    lr : float | optax.Schedule
        Learning rate: a finite non-negative float, or an optax schedule
        ``step -> lr`` whose step count starts at 0 at the start of this
        phase, whatever ran before it. Chain several curves inside one
        phase with ``optax.join_schedules``. Any callable works: one JAX
        cannot trace, such as ``lambda s: 0.1 if s < 2 else 0.01``, is
        evaluated step by step on the host. A float is applied to the live
        optimiser state unless the phase also sets ``reset_optimizer``. A
        schedule needs an optimiser name or factory; a ready-made
        ``optax.GradientTransformation`` owns its learning rate, so pairing
        one with a schedule raises.
    optimizer : OptimizerSpec
        A registered name (``"adamw"``, ``"adabelief"``), a factory taking
        ``learning_rate`` and returning an ``optax.GradientTransformation``
        (e.g. ``optax.adamw``, or ``lambda learning_rate: optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(learning_rate))``), or
        a ready-made transformation instance. Names and factories are
        wrapped in ``optax.inject_hyperparams``, so a phase boundary or a
        schedule can move the learning rate without a rebuild. A ready-made
        instance owns its learning rate: the first phase and the tournament
        run at the rate it was built with, whatever ``lr`` says. Built with
        ``optax.inject_hyperparams``, a later phase that changes ``lr``
        writes the new rate into it. On a plain instance such a change
        raises: pass a new instance, built at the new rate, with
        ``reset_optimizer``. A phase that
        changes the optimiser must set ``reset_optimizer``, because
        optimiser state belongs to the optimiser that built it.
    loss_horizon : float
        Fraction of each experiment's timeline the loss scores, in
        ``(0, 1]``. It masks the **loss**, never the integration: the
        solver still runs the full trajectory, and only measurements in
        the first ``loss_horizon`` of each experiment's own span (from ``t0`` or
        its first measurement to its last measurement) are scored, which
        stops a long-horizon divergence from drowning the gradient. Each
        experiment's first measurement is always scored. Being a
        runtime mask rather than a shape change, a phase boundary costs no
        recompile.
    reset_optimizer : bool
        Rebuild the optimiser and discard its state at the start of this
        phase. Set it when switching optimiser, and when a ``loss_horizon``
        change has made the accumulated momentum wrong.
    bound_penalty_weight : float | None
        Override of ``Objective.bound_penalty_weight`` for this phase. ``None``
        (the default) uses the objective's weight; ``0.0`` switches the
        bound penalty off for the phase.
    shooting_segments : int
        Multiple shooting: split each trajectory into this many segments,
        counted in samples, each started from a trainable state (a node).
        ``1``, the default, is single shooting. The last phase of a schedule
        must be single shooting, and a change in ``shooting_segments`` resets
        the optimiser, because the nodes change shape. A bucket with fewer
        than ``shooting_segments + 1`` samples uses fewer segments. See
        :mod:`jaxhybridmodels.training.shooting`.
    continuity_weight : float
        Weight of the gap term, ``mean((gap / scale)^2)`` over every join and
        state, in a segmented phase. The gap term has no units; a plain
        ``"mse"`` loss is in the units of the data, so the balance between
        the two depends on the data's scale. Ignored when ``shooting_segments=1``.
    """

    # Every field is keyword-only, ``steps`` included, as on the configs.
    _: KW_ONLY
    steps: int
    lr: float | optax.Schedule = 1e-3
    optimizer: OptimizerSpec = "adamw"
    loss_horizon: float = 1.0
    reset_optimizer: bool = False
    bound_penalty_weight: float | None = None
    shooting_segments: int = 1
    continuity_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"TrainingPhase.steps must be at least 1; got {self.steps}")
        segments = self.shooting_segments
        if isinstance(segments, bool) or not isinstance(segments, int):
            raise TypeError(f"TrainingPhase.shooting_segments must be an int; got {segments!r}")
        if segments < 1:
            raise ValueError(f"TrainingPhase.shooting_segments must be at least 1; got {segments}")
        weight = float(self.continuity_weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"TrainingPhase.continuity_weight must be finite and non-negative; got {weight}"
            )
        if callable(self.lr):
            if isinstance(self.optimizer, optax.GradientTransformation):
                raise ValueError(
                    "TrainingPhase.lr is a schedule but optimizer is a ready-made "
                    "optax.GradientTransformation, which owns its learning rate. Pass an "
                    "optimizer name or a factory taking learning_rate instead."
                )
        elif not math.isfinite(float(self.lr)) or float(self.lr) < 0.0:
            raise ValueError(
                f"TrainingPhase.lr must be a finite non-negative float or an optax "
                f"schedule; got {self.lr}"
            )
        if not 0.0 < float(self.loss_horizon) <= 1.0:
            raise ValueError(
                f"TrainingPhase.loss_horizon must lie in (0, 1]; got {self.loss_horizon}"
            )
        if self.bound_penalty_weight is not None:
            weight = float(self.bound_penalty_weight)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    "TrainingPhase.bound_penalty_weight must be finite and non-negative; "
                    f"got {weight}"
                )


@dataclass(frozen=True, kw_only=True)
class OptaxTrainingConfig:
    """Search settings for :func:`train_with_optax` and Optax ``HybridModel.fit``.

    What is minimised (loss, channel weights, penalties) lives in
    :class:`~jaxhybridmodels.Objective`, passed separately as
    ``objective=``. This config says how to minimise it.

    A single phase is spelled with ``steps=`` (plus optional ``lr=`` and
    ``optimizer=``). A schedule is spelled with ``phases=``, a tuple of
    :class:`TrainingPhase`. The two forms do not mix; either way the config
    stores ``phases``::

        OptaxTrainingConfig(steps=500, lr=1e-3)
        OptaxTrainingConfig(steps=500, lr=optax.cosine_decay_schedule(1e-2, 500))
        OptaxTrainingConfig(
            phases=(
                TrainingPhase(steps=200, lr=3e-2, loss_horizon=0.5),
                TrainingPhase(steps=200, lr=5e-3, reset_optimizer=True),
            )
        )

    Attributes
    ----------
    phases : tuple[TrainingPhase, ...]
        The schedule, run in order. See :class:`TrainingPhase` for the
        per-phase settings.
    restarts : int
        Fresh starts to try before the phases, besides your own values.
        ``0``, the default, trains from your values alone. With
        ``restarts=3`` four candidates compete: your starting predictors
        and three redrawn with ``reinitialize_pytree`` (a ``Parameter``
        without two finite bounds keeps its value). Each trains
        ``restart_steps`` steps with the first phase's optimiser,
        ``loss_horizon``, ``shooting_segments`` and bound penalty, and is
        scored on the data term plus any trajectory penalty (plus the gap
        term if segmented) by a forward-only pass. The lowest score wins,
        and ``history.restart_scores`` keeps every candidate's, yours first.
        A candidate that raises a diffrax error or a non-finite loss scores
        ``inf``. If all fail, your predictors are used and a
        ``RuntimeWarning`` is raised. ``restarts > 0`` needs
        ``restart_steps > 0``.
    restart_steps : int
        Steps each candidate trains before scoring.
    restart_lr : float or None
        Learning rate for those short bursts. None, the default, uses the
        first phase's starting learning rate. A much smaller rate barely
        moves the candidates, so the comparison would rank the random draws
        rather than where each one is heading.
    patience_steps : int
        Consecutive steps without a new best tracked loss before the current
        phase stops early. The tracked loss is the data term plus any
        trajectory penalty, excluding the fixed-point bound penalty. Counted
        within a phase and reset at every phase boundary, so a plateau at the
        end of one phase cannot kill the next before its new learning rate
        acts. ``0`` disables early stopping.
    restore_best : bool
        Return the predictors from the lowest tracked-loss step instead of
        the last one. Without validation, the running minimum resets
        whenever ``loss_horizon``, ``shooting_segments`` or (in a segmented phase)
        ``continuity_weight`` changes, since the tracked losses either side
        are not comparable. With ``validation=``, the minimum runs across
        all phases on the validation score, which is always single shooting
        at the full horizon, so the returned step can be in an earlier
        horizon or a segmented phase.
    """

    # Single-phase shorthand. Init-only: after construction the schedule
    # lives in ``phases`` alone, so these class attributes read as None.
    steps: InitVar[int | None] = None
    lr: InitVar[float | optax.Schedule | None] = None
    optimizer: InitVar[OptimizerSpec | None] = None
    phases: tuple[TrainingPhase, ...] = ()
    restarts: int = 0
    restart_steps: int = 0
    restart_lr: float | None = None
    patience_steps: int = 0
    restore_best: bool = True

    def __post_init__(
        self,
        steps: int | None,
        lr: float | optax.Schedule | None,
        optimizer: OptimizerSpec | None,
    ) -> None:
        if steps is not None:
            if self.phases:
                raise ValueError("Use steps= or phases=, not both")
            # None means "not given"; fall back to the TrainingPhase defaults.
            default = TrainingPhase(steps=steps)
            phase = TrainingPhase(
                steps=steps,
                lr=default.lr if lr is None else lr,
                optimizer=default.optimizer if optimizer is None else optimizer,
            )
            object.__setattr__(self, "phases", (phase,))
        elif lr is not None or optimizer is not None:
            if self.phases:
                raise ValueError("With phases=, set lr and optimizer per TrainingPhase")
            raise ValueError("lr= and optimizer= need steps=, or use phases= for a schedule")
        object.__setattr__(self, "phases", tuple(self.phases))
        if not self.phases:
            raise ValueError("Supply steps= for one phase or phases= for a schedule")
        _validate_optimizer_transitions(self)
        _validate_tournament(self)
        if self.phases[-1].shooting_segments != 1:
            raise ValueError(
                "the last TrainingPhase has "
                f"shooting_segments={self.phases[-1].shooting_segments}; a schedule must end "
                "in single shooting (shooting_segments=1). The nodes are dropped when the run "
                "ends, so a model last fitted in segments has never been fitted as the single "
                "solve predict() runs. Add a final phase without shooting_segments."
            )

    @property
    def total_steps(self) -> int:
        """Step budget summed over every phase."""
        return sum(phase.steps for phase in self.phases)


def _validate_optimizer_transitions(config: OptaxTrainingConfig) -> None:
    """A phase that changes the optimiser must also reset its state.

    Without a reset only the learning rate is pushed into the existing
    ``opt_state``, so a changed optimiser would be accepted and then
    ignored, leaving the previous optimiser running for the rest of the
    run. This check fires only when the two phase specs are actually
    different. ``optax.GradientTransformation`` is a NamedTuple of
    closures, so equality is identity: two separately-built raw
    transformations are always unequal (and a raw optimiser's baked-in lr
    is fixed anyway, so a raw spec across an lr change needs a reset
    regardless).
    """
    for idx, (before, phase) in enumerate(itertools.pairwise(config.phases), start=1):
        if phase.optimizer != before.optimizer and not phase.reset_optimizer:
            raise ValueError(
                f"OptaxTrainingConfig: phase {idx} changes optimizer from "
                f"{before.optimizer!r} to {phase.optimizer!r} without reset_optimizer=True. "
                "Optimiser state is specific to the optimiser that built it, so switching "
                "without a reset would keep running the previous one."
            )
        # A raw transformation's learning rate is baked in, and neither its
        # state nor a reset of the same instance has anywhere to write a new
        # one. Refused here, before any training, rather than ignored.
        if (
            not callable(phase.lr)
            and phase.lr != before.lr
            and phase.optimizer is before.optimizer
            and isinstance(phase.optimizer, optax.GradientTransformation)
            and not _optimiser_state_supports_lr(phase.optimizer.init(jnp.zeros(())))
        ):
            raise ValueError(
                f"OptaxTrainingConfig: phase {idx} changes lr with the same raw "
                "optax.GradientTransformation, which keeps the learning rate it was "
                "built with. Pass a new instance built at the new rate (with "
                "reset_optimizer=True), or an optimiser name or factory so the "
                "learning rate stays injectable."
            )


def _validate_tournament(config: OptaxTrainingConfig) -> None:
    """Validate the optional restart budget and its learning rate."""
    if config.restarts < 0:
        raise ValueError("OptaxTrainingConfig.restarts must be non-negative")
    if config.restart_steps < 0:
        raise ValueError("OptaxTrainingConfig.restart_steps must be non-negative")
    if config.restarts > 0 and config.restart_steps == 0:
        raise ValueError(
            f"restarts={config.restarts} does nothing with "
            "restart_steps=0: no candidate gets trained. Set restart_steps."
        )
    lr = config.restart_lr
    if lr is not None and (not math.isfinite(lr) or lr < 0.0):
        raise ValueError("OptaxTrainingConfig.restart_lr must be finite and non-negative")
    if config.patience_steps < 0:
        raise ValueError("OptaxTrainingConfig.patience_steps must be non-negative")


def _build_optimizer(spec: OptimizerSpec, lr: float) -> optax.GradientTransformation:
    """Build the per-phase optimiser, honouring names, factories, and raw instances.

    A name string (``"adamw"``/``"adabelief"``) and a factory taking
    ``learning_rate`` are both wrapped in ``optax.inject_hyperparams``, so
    ``_begin_phase`` and a scheduled phase can move the learning rate in the
    live optimiser state without a rebuild. ``lr`` is the starting value.
    A raw ``optax.GradientTransformation`` instance is returned as-is: its
    state is not re-hyperparametrisable, so a phase that changes ``lr`` with
    a raw instance must also reset the optimiser.
    """
    if isinstance(spec, str):
        norm = spec.lower().strip()
        factory = {
            "adamw": optax.adamw,
            "adabelief": optax.adabelief,
        }.get(norm)
        if factory is None:
            raise ValueError(
                f"OptaxTrainingConfig.optimizer={spec!r} is not a supported name; "
                "expected 'adamw' or 'adabelief'. Pass a factory taking "
                "learning_rate (e.g. optax.adamw) or a ready-made "
                "optax.GradientTransformation for anything else."
            )
        return optax.inject_hyperparams(factory)(learning_rate=lr)
    if isinstance(spec, optax.GradientTransformation):
        return spec
    if callable(spec):
        try:
            return optax.inject_hyperparams(spec)(learning_rate=lr)
        except TypeError as exc:
            raise ValueError(
                f"OptaxTrainingConfig.optimizer factory {spec!r} failed when "
                "called with learning_rate=. A factory must accept a keyword "
                "parameter named 'learning_rate' (or use optax's own "
                "`inject_hyperparams` conventions)."
            ) from exc
    raise ValueError(
        f"OptaxTrainingConfig.optimizer={spec!r} is not a name, a factory "
        "taking learning_rate, or an optax.GradientTransformation."
    )


def _optimiser_state_supports_lr(opt_state: Any) -> bool:
    """Does this optimiser state carry injectable hyperparams?

    ``optax.inject_hyperparams`` builds a state whose top-level
    ``hyperparams`` mapping holds the learning rate; a raw transformation's
    state (a plain optax tuple) has no such attribute. The check is
    structural, so the loop never pokes a ``hyperparams`` key that a raw
    optimiser does not have.
    """
    return hasattr(opt_state, "hyperparams")


def _start_lr(lr: float | optax.Schedule) -> float:
    """The learning rate a phase starts at: the float, or the schedule at step 0."""
    if callable(lr):
        return float(jnp.asarray(cast(optax.Schedule, lr)(0)))
    return float(lr)


def _scheduled_lrs(phase: TrainingPhase) -> Array | None:
    """Every step's learning rate for a scheduled phase, ``None`` for a float one.

    The schedule is evaluated once per phase, vectorised over the phase's
    own step indices (0 at the phase start), rather than once per step on
    the host. The loop then writes one entry into the optimiser state before
    each step.
    """
    if not callable(phase.lr):
        return None
    schedule = cast(optax.Schedule, phase.lr)
    try:
        return jax.vmap(schedule)(jnp.arange(phase.steps))
    except TypeError:
        # A plain Python schedule cannot take a traced step: one that branches
        # on it (``lambda s: 0.1 if s < 2 else 0.01``), calls NumPy on it or
        # indexes a dict with it. JAX's tracer errors are all TypeErrors.
        # Evaluate it on the host instead, once per step.
        return jnp.stack([jnp.asarray(schedule(i)) for i in range(phase.steps)])


def _running_lr(opt_state: Any, phase: TrainingPhase) -> float:
    """The rate this phase actually starts at, for the display.

    Read from the optimiser state where it is injectable. A plain ready-made
    instance runs at the rate it was built with, which nothing can read, so
    the display shows ``nan`` instead of the phase's unused ``lr``.
    """
    if _optimiser_state_supports_lr(opt_state):
        return float(opt_state.hyperparams["learning_rate"])
    if isinstance(phase.optimizer, optax.GradientTransformation):
        return math.nan
    return _start_lr(phase.lr)


def _set_lr(opt_state: Any, value: Any) -> None:
    """Write ``value`` into an injectable optimiser state's learning rate, in place.

    The new value takes the dtype of the one it replaces. ``inject_hyperparams``
    stores a strong-typed float32, and a weak-typed replacement (what
    ``jnp.asarray(0.1)`` gives) would change the jit cache key and retrace
    the fused update kernel.
    """
    current = opt_state.hyperparams["learning_rate"]
    opt_state.hyperparams["learning_rate"] = jnp.asarray(value, dtype=current.dtype)


def _build_step_update(
    *,
    optimizer: optax.GradientTransformation,
    trainable: Any,
) -> Callable[..., tuple[Any, Any]]:
    """Fused per-step tail: merge the bound penalty, and optimise.

    One jitted ``step_update(predictors, acc_grads, penalty_grads,
    opt_state) -> (predictors, opt_state)`` that adds the penalty grads to
    the pooled data gradient and applies the optimiser update.
    Each eager per-leaf tree operation dispatches one compiled kernel per
    parameter leaf. On CPU that measured ~2 ms per tree walk for a small
    MLP, several times the ODE solve itself, so folding them into the
    optimiser kernel removes most of the Python-side step cost.

    The bucket gradients arrive already weighted by their pooling shares
    (:meth:`~jaxhybridmodels.losses.Pooling.shares`), so their sum is the
    gradient of the dataset loss and nothing is divided here.
    """

    @eqx.filter_jit
    def step_update(
        predictors: Any,
        acc_grads: Any,
        penalty_grads: Any,
        opt_state: Any,
    ) -> tuple[Any, Any]:
        grads = jax.tree.map(jnp.add, acc_grads, penalty_grads)
        params = eqx.filter(predictors, trainable)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        return eqx.apply_updates(predictors, updates), new_opt_state

    return step_update


def _training_step(
    predictors: Any,
    dataset: Dataset,
    bucket_step: Callable[..., tuple[Array, Any]],
    horizon: Array,
    trainable: Any,
    shares: tuple[Array, ...],
) -> tuple[Array, Any]:
    """One training step: every bucket, gradients accumulated.

    Returns ``(total_loss, acc_grads)``, the sums over buckets of each
    bucket's loss and gradient scaled by its pooling share, which are the
    loss over the whole dataset and its gradient. The caller merges the
    bound-penalty gradients inside the fused ``step_update`` kernel
    (:func:`_build_step_update`), so the per-step
    Python side never walks the parameter tree. The first bucket's
    gradients seed the accumulator directly instead of adding to a
    ``zeros_like`` tree, which saves one per-leaf pass per step.

    ``total_loss`` is the data term plus any configured trajectory penalty
    (charged inside ``bucket_step``'s forward pass). The bound penalty is
    bucket-independent and added once per step by the caller.
    """
    acc_grads: Any = None
    total_loss = jnp.asarray(0.0)
    for bp, share in zip(dataset.bucket_payloads, shares, strict=True):
        loss, grads = bucket_step(predictors, bp, horizon, share)
        if acc_grads is None:
            acc_grads = grads
        else:
            acc_grads = jax.tree.map(jnp.add, acc_grads, grads)
        total_loss = total_loss + loss
    if acc_grads is None:  # defensive; callers validate a non-empty dataset
        acc_grads = jax.tree.map(jnp.zeros_like, eqx.filter(predictors, trainable))
    return total_loss, acc_grads


def _shooting_training_step(
    predictors: Any,
    nodes: Nodes,
    dataset: Dataset,
    shooting: ShootingKernels,
    horizon: Array,
    weight: Array,
    shares: tuple[Array, ...],
) -> tuple[Array, Array, Any, tuple[Array, ...]]:
    """:func:`_training_step` for a segmented phase.

    Returns ``(data_sum, continuity_sum, predictor_grads, node_grads)``,
    each bucket scaled by its pooling share: the predictor gradients are
    summed over buckets as in :func:`_training_step`, while each bucket's
    node gradient belongs to that bucket's nodes alone.
    """
    acc_grads: Any = None
    node_grads: list[Array] = []
    data_sum, gap_sum = jnp.asarray(0.0), jnp.asarray(0.0)
    buckets = zip(dataset.bucket_payloads, nodes.z, nodes.scale, shares, strict=True)
    for bp, z, scale, share in buckets:
        (_, (data, gap)), (grads, z_grads) = shooting.step(
            predictors, z, scale, bp, horizon, weight, share
        )
        acc_grads = grads if acc_grads is None else jax.tree.map(jnp.add, acc_grads, grads)
        node_grads.append(z_grads)
        data_sum, gap_sum = data_sum + data, gap_sum + gap
    return data_sum, gap_sum, acc_grads, tuple(node_grads)


def _build_shooting_update(
    *, optimizer: optax.GradientTransformation, trainable: Any
) -> Callable[..., tuple[Any, tuple[Array, ...], Any]]:
    """:func:`_build_step_update` for a segmented phase, which also moves the nodes.

    ``update(predictors, z, acc_grads, node_grads, penalty_grads,
    opt_state) -> (predictors, z, opt_state)``. The optimiser state covers
    ``(trainable predictors, z)``, so it is initialised afresh whenever a
    phase starts new nodes.
    """

    @eqx.filter_jit
    def update(
        predictors: Any,
        z: tuple[Array, ...],
        acc_grads: Any,
        node_grads: tuple[Array, ...],
        penalty_grads: Any,
        opt_state: Any,
    ) -> tuple[Any, tuple[Array, ...], Any]:
        grads = (jax.tree.map(jnp.add, acc_grads, penalty_grads), node_grads)
        params = (eqx.filter(predictors, trainable), z)
        updates, new_state = optimizer.update(grads, opt_state, params)
        predictor_updates, node_updates = cast(tuple[Any, Any], updates)
        return (
            eqx.apply_updates(predictors, predictor_updates),
            cast(tuple[Array, ...], eqx.apply_updates(z, node_updates)),
            new_state,
        )

    return update


def _init_shooting_state(
    optimizer: optax.GradientTransformation,
    predictors: Any,
    nodes: Nodes,
    trainable: Any,
    lr: float | None,
) -> Any:
    """A fresh optimiser state over ``(trainable predictors, nodes)``, at ``lr``.

    ``None`` keeps the rate the optimiser was built with, as a ready-made
    instance's own rate must be kept unless the phase changed it.
    """
    opt_state = optimizer.init((eqx.filter(predictors, trainable), nodes.z))
    if lr is not None and _optimiser_state_supports_lr(opt_state):
        _set_lr(opt_state, lr)
    return opt_state


def _phase_lr(config: OptaxTrainingConfig, phase_idx: int) -> float | None:
    """The rate to write into a fresh optimiser state for this phase, or None.

    A name or factory is built at the phase's ``lr``, so writing it is a no-op
    kept for clarity. A ready-made instance owns its rate: the phase's ``lr``
    is written only when this phase changed it, so the ``TrainingPhase``
    default never overrides the rate the instance was built with.
    """
    phase = config.phases[phase_idx]
    if not isinstance(phase.optimizer, optax.GradientTransformation):
        return _start_lr(phase.lr)
    # Walk back over the phases that run this same instance. Once one of them
    # changed lr, the user has set a rate, and it holds for every later phase
    # on the instance, a fresh state included. A switch from another optimiser
    # starts at the instance's own rate.
    for idx in range(phase_idx, 0, -1):
        current, before = config.phases[idx], config.phases[idx - 1]
        if before.optimizer is not current.optimizer:
            return None
        if current.lr != before.lr:
            return _start_lr(phase.lr)
    return None


def _shared_tournament(
    predictors: Any,
    dataset: Dataset,
    *,
    bucket_step: Callable[..., tuple[Array, Any]],
    score_bucket: Callable[..., Array],
    apply_update: Callable[..., tuple[Any, Any]],
    optimizer: optax.GradientTransformation,
    trainable: Any,
    attempts: int,
    restart_steps: int,
    restart_lr: float | None,
    key: Array,
    horizon: Array,
    top_k: int,
    pooling: Pooling,
    ui: TrainingUI | None = None,
    segmented: _Segmented | None = None,
    keep_start: bool = True,
    penalty_grads: Callable[[Any], Any] | None = None,
) -> _Tournament:
    """Warm-start selection: train several fresh inits briefly, keep the best ``top_k``.

    Each candidate is re-initialised from its own subkey, trained for
    ``restart_steps`` steps at ``restart_lr`` over the first
    ``horizon`` of each trajectory, then scored with a forward-only pass
    over the same horizon, so it is judged on what it was trained on.

    The score is the data term, including any configured trajectory
    penalty (the phases charge it too) and *excluding* the bound penalty:
    that regulariser is charged once per step regardless of the data, so
    scoring on it too would let a candidate win by drifting where the
    penalty likes rather than by fitting. ``penalty_grads`` still charges it
    while an attempt trains, as the first phase will.

    Returns the ``top_k`` candidates ranked ascending by score, and every
    attempt's score in attempt order. Ties keep the earlier attempt (stable
    sort), so the result stays a deterministic function of ``key``.
    ``top_k=1`` reproduces the single-best behaviour the main loop uses.

    With ``keep_start``, attempt 0 starts from ``predictors`` as given and the
    others redraw, so a fit never loses a good starting guess. An ensemble
    passes ``False``, so every member starts from a fresh draw, as its
    spread needs.

    An attempt that raises a diffrax error or a non-finite score is dropped,
    scored ``inf``, and the next key tried. If every attempt fails, the
    original ``predictors`` come back with score ``inf`` and a
    ``RuntimeWarning``. ``ui`` gets one line naming the attempt kept.

    With ``segmented``, the first phase's multiple shooting: each attempt
    starts its own nodes on its own solve, trains them with the predictors,
    and is scored on the data term plus the gap term.
    """
    last_error: BaseException | None = None
    scored: list[tuple[float, Any]] = []
    scores: list[float] = []
    shares = pooling.shares(dataset.bucket_payloads, horizon)
    for attempt in range(attempts):
        attempt_key = fold(key, f"tournament_attempt_{attempt}")
        try:
            # Attempt 0 trains from the values given, so a good starting
            # guess is always a candidate and is never thrown away. The others
            # redraw, one subkey per Module leaf, so identical-shape sibling
            # predictors get genuinely different fresh weights.
            fresh = (
                predictors
                if attempt == 0 and keep_start
                else reinitialize_pytree(predictors, key=attempt_key)
            )
            # Re-init draws every Module leaf, frozen ones included. Put the
            # frozen leaves back, so a frozen pre-trained subtree (or a
            # default-frozen BoundScaler) keeps its values instead of being
            # held fixed at random ones.
            candidate: Any = eqx.combine(
                eqx.filter(fresh, trainable),
                eqx.filter(predictors, trainable, inverse=True),
            )
            if segmented is None:
                candidate, score = _single_attempt(
                    candidate,
                    dataset,
                    bucket_step=bucket_step,
                    score_bucket=score_bucket,
                    apply_update=apply_update,
                    optimizer=optimizer,
                    trainable=trainable,
                    steps=restart_steps,
                    lr=restart_lr,
                    horizon=horizon,
                    shares=shares,
                    penalty_grads=penalty_grads,
                )
            else:
                candidate, score = _segmented_attempt(
                    candidate,
                    dataset,
                    segmented,
                    optimizer=optimizer,
                    trainable=trainable,
                    steps=restart_steps,
                    lr=restart_lr,
                    horizon=horizon,
                    shares=shares,
                    penalty_grads=penalty_grads,
                )
            score_value = float(score)
            if not math.isfinite(score_value):
                raise FloatingPointError(f"non-finite restart loss: {score_value}")
            scored.append((score_value, candidate))
            scores.append(score_value)
        except FIT_FAILURES as exc:
            last_error = exc
            scores.append(math.inf)
            continue

    if not scored:
        fallback = (
            "falling back to initial predictors"
            if keep_start
            else "this ensemble member is left out"
        )
        warnings.warn(
            f"restarts: all candidates failed; {fallback}. Last failure: {last_error!r}",
            RuntimeWarning,
            stacklevel=2,
        )
        return _Tournament([(math.inf, predictors)], tuple(scores))

    scored.sort(key=lambda pair: pair[0])  # stable, so ties keep the earlier attempt
    if ui is not None and attempts > 1:
        ui.on_message(level="info", text=_tournament_line(scores, kept=min(top_k, len(scored))))
    return _Tournament(scored[:top_k], tuple(scores))


def _set_tournament_lr(opt_state: Any, lr: float | None) -> None:
    """Set the tournament's rate where the optimiser can take it.

    A raw optimiser keeps its own baked-in rate. ``_tournament_settings`` warns
    about that once, and only when ``restart_lr`` was set. ``None`` keeps a
    ready-made instance's own rate.
    """
    if lr is not None and _optimiser_state_supports_lr(opt_state):
        _set_lr(opt_state, lr)


def _single_attempt(
    candidate: Any,
    dataset: Dataset,
    *,
    bucket_step: Callable[..., tuple[Array, Any]],
    score_bucket: Callable[..., Array],
    apply_update: Callable[..., tuple[Any, Any]],
    optimizer: optax.GradientTransformation,
    trainable: Any,
    steps: int,
    lr: float | None,
    horizon: Array,
    shares: tuple[Array, ...],
    penalty_grads: Callable[[Any], Any] | None = None,
) -> tuple[Any, Array]:
    """Train one tournament attempt by single shooting, and score it.

    ``penalty_grads(predictors)`` is the bound penalty's gradient, charged as
    the first phase charges it, so an attempt cannot drift into saturation
    during its burst; the score leaves the penalty out.
    """
    opt_state = optimizer.init(eqx.filter(candidate, trainable))
    _set_tournament_lr(opt_state, lr)
    for _ in range(steps):
        _loss, acc_grads = _training_step(
            candidate, dataset, bucket_step, horizon, trainable, shares
        )
        if penalty_grads is not None:
            acc_grads = jax.tree.map(jnp.add, acc_grads, penalty_grads(candidate))
        candidate, opt_state = apply_update(candidate, acc_grads, opt_state)

    # Forward-only scorer, not bucket_step, whose discarded backward pass
    # roughly tripled the cost of a scoring sweep. Scores the data term
    # (including any configured trajectory penalty, as the phases charge it),
    # so a candidate wins on fit.
    score = jnp.asarray(0.0)
    for bp, share in zip(dataset.bucket_payloads, shares, strict=True):
        score = score + score_bucket(candidate, bp, horizon, share)
    return candidate, score


class _Segmented(NamedTuple):
    """What a segmented first phase hands the tournament."""

    kernels: ShootingKernels
    simulate: Callable[..., tuple[Array, Array]]
    update: Callable[..., tuple[Any, tuple[Array, ...], Any]]
    weight: Array


def _segmented_attempt(
    candidate: Any,
    dataset: Dataset,
    segmented: _Segmented,
    *,
    optimizer: optax.GradientTransformation,
    trainable: Any,
    steps: int,
    lr: float | None,
    horizon: Array,
    shares: tuple[Array, ...],
    penalty_grads: Callable[[Any], Any] | None = None,
) -> tuple[Any, Array]:
    """Train one tournament attempt with segments, and score it on data plus gaps.

    ``penalty_grads`` as for :func:`_single_attempt`.
    """
    nodes = initial_nodes(candidate, dataset, segmented.kernels.segments, segmented.simulate)
    opt_state = optimizer.init((eqx.filter(candidate, trainable), nodes.z))
    _set_tournament_lr(opt_state, lr)
    for _ in range(steps):
        _, _, acc_grads, node_grads = _shooting_training_step(
            candidate, nodes, dataset, segmented.kernels, horizon, segmented.weight, shares
        )
        penalty = (
            jax.tree.map(jnp.zeros_like, acc_grads)
            if penalty_grads is None
            else penalty_grads(candidate)
        )
        candidate, z, opt_state = segmented.update(
            candidate,
            nodes.z,
            acc_grads,
            node_grads,
            penalty,
            opt_state,
        )
        nodes = nodes._replace(z=z)
    score = jnp.asarray(0.0)
    buckets = zip(dataset.bucket_payloads, nodes.z, nodes.scale, shares, strict=True)
    for bp, z, scale, share in buckets:
        data, gap = segmented.kernels.value(
            candidate, z, scale, bp, horizon, segmented.weight, share
        )
        score = score + data + gap
    return candidate, score


class _Tournament(NamedTuple):
    """What :func:`_shared_tournament` returns: the kept candidates, and every score."""

    ranked: list[tuple[float, Any]]
    scores: tuple[float, ...]


def _tournament_settings(config: OptaxTrainingConfig) -> tuple[float | None, Array]:
    """The tournament's learning rate and horizon, both from the first phase by default.

    The winner goes on to train in the first phase, so the attempts train
    and are scored on its horizon. A curriculum that starts on a short
    horizon exists because the full one is hard from a fresh start, which
    is exactly the state every attempt is in.
    """
    first = config.phases[0]
    if (
        config.restart_lr is not None
        and config.restarts > 0
        and isinstance(first.optimizer, optax.GradientTransformation)
        and not _optimiser_state_supports_lr(first.optimizer.init(jnp.zeros(())))
    ):
        warnings.warn(
            "restart_lr has no effect: a raw optax.GradientTransformation keeps "
            "its own learning rate. Wrap it in optax.inject_hyperparams, or pass an "
            "optimiser name or factory, to make restart_lr apply.",
            RuntimeWarning,
            stacklevel=3,
        )
    # A ready-made instance trains its attempts at its own rate unless
    # restart_lr says otherwise.
    lr = _phase_lr(config, 0) if config.restart_lr is None else config.restart_lr
    return lr, jnp.asarray(first.loss_horizon)


def _tournament_penalty(
    config: OptaxTrainingConfig,
    kernels: _Kernels,
    sources: tuple[PenaltyPointSource | None, ...],
) -> Callable[[Any], Any] | None:
    """The first phase's bound-penalty gradient, for training tournament attempts.

    ``None`` when that phase does not charge the penalty, so attempts skip
    the kernel.
    """
    first = config.phases[0]
    weight = _phase_penalty_weight(first, kernels.objective)
    if weight == 0.0:
        return None
    points = select_penalty_points(sources, kernels.extras, first.loss_horizon)
    weight_ = jnp.asarray(weight)

    def grads(predictors: Any) -> Any:
        return kernels.penalty_step(predictors, weight_, points)[1]

    return grads


def _first_phase_segments(config: OptaxTrainingConfig, kernels: _Kernels) -> _Segmented | None:
    """The tournament's multiple shooting, when the first phase is segmented."""
    first = config.phases[0]
    if first.shooting_segments == 1:
        return None
    return _Segmented(
        kernels=kernels.shooting[first.shooting_segments],
        simulate=kernels.simulate,
        update=kernels.shooting_update,
        weight=jnp.asarray(float(first.continuity_weight)),
    )


def _tournament_enabled(config: OptaxTrainingConfig) -> bool:
    """The tournament is enabled implicitly, never by its own flag.

    One attempt has nothing to choose between, and zero steps trains no
    candidate, so either alone makes it a no-op.
    """
    return config.restarts > 0 and config.restart_steps > 0


def _objective_changed(config: OptaxTrainingConfig, phase_idx: int) -> bool:
    """Does this phase's loss measure something different from the last one's?

    ``TrainingPhase.loss_horizon`` masks the loss to a prefix, and ``shooting_segments``
    replaces the single solve with segments started from nodes, so a change in
    either means the losses either side of the boundary are not comparable. A
    segmented phase's score includes the gap term weighted by
    ``continuity_weight``, so a change of weight there counts too.
    Phase 0 has no predecessor and so never counts as a change.
    """
    if phase_idx == 0:
        return False
    phase, before = config.phases[phase_idx], config.phases[phase_idx - 1]
    reweighted = phase.shooting_segments > 1 and phase.continuity_weight != before.continuity_weight
    return (
        phase.loss_horizon != before.loss_horizon
        or phase.shooting_segments != before.shooting_segments
        or reweighted
    )


def _has_weak_scalar_trainable(predictors: Any, trainable: Any) -> bool:
    """Does the trainable partition hold a weak-typed 0-d array leaf?

    JAX's compiled cache keys 0-d array leaves by value *and* weak type,
    so the first optimiser update flips a weak scalar leaf
    (``jnp.asarray(1.0)``, the default-constructed
    ``BoundScaler.temperature``) to strong-typed and invalidates every
    kernel that reads the predictor once. Strong-typed or frozen scalars
    never flip and never retrace. This is the predicate that decides whether
    :func:`_warmup_compile`'s settle cycle is worth paying.
    """
    for leaf in jax.tree.leaves(eqx.filter(predictors, trainable)):
        if isinstance(leaf, jax.Array) and leaf.ndim == 0 and jax.typeof(leaf).weak_type:
            return True
    return False


def _warmup_compile(
    predictors: Any,
    bucket_payloads: tuple[BucketPayload, ...],
    *,
    bucket_step: Callable[..., tuple[Array, Any]],
    ui: TrainingUI,
    horizon: Array,
    penalty_step: Callable[..., tuple[Array, Any]] | None = None,
    optimizer: optax.GradientTransformation | None = None,
    step_update: Callable[..., tuple[Any, Any]] | None = None,
    trainable: Any = None,
    bound_penalty_points: tuple[Array, ...] = (),
    score_bucket: Callable[..., Array] | None = None,
    settle: bool = False,
    per_bucket: Callable[[BucketPayload], None] | None = None,
) -> None:
    """Force one trace per kernel before the run proper starts.

    Compilation dominates the first steps and can take tens of seconds per
    shape. Paying it here, bracketed by the compile events, is what stops a
    progress bar sitting at zero and making the run look hung. The warm-up
    loss is discarded; only the populated jit cache matters.

    With the trainer's ``optimizer``/``step_update``/``penalty_step``
    supplied, the non-bucket kernels are compiled here too, so the run
    starts with every kernel warm.

    ``settle=true`` additionally runs one update-and-re-evaluate round on
    the updated predictors. This is the weak-scalar safety net: JAX's
    compiled cache keys 0-d array leaves by value *and* weak type, so the
    first optimiser update flips a weak-typed scalar leaf in the user's own
    tree (``jnp.asarray(1.0)``) to strong-typed and would retrace every
    kernel once, costing seconds of ODE recompile mid-run. The framework's own
    scalars are strong-typed at construction
    (:class:`~jaxhybridmodels.predictors.BoundScaler`), so the stock trainer
    requests the settle only when :func:`_has_weak_scalar_trainable` finds
    a weak trainable scalar in the supplied tree; strong-typed or frozen
    trees keep the one-trace-per-shape contract exactly. Discovered and
    verified empirically; see ``scripts/bench_hotpath.py``.

    ``per_bucket`` compiles any further per-bucket kernels inside the same
    compile bracket; the trainer passes the multiple-shooting kernels here.
    """
    total_buckets = len(bucket_payloads)
    last_grads: Any = None

    def run(kernel: Callable[..., Any], *args: Any) -> Any:
        """Call a kernel for its compile, tolerating a solve that fails.

        The compile has happened by the time a solve raises, which is all the
        warm-up is for. A starting point that does not solve is the tournament's
        and the ensemble's to replace, and a plain fit's first step reports it.
        """
        try:
            out = kernel(*args)
            jax.block_until_ready(out)  # type: ignore[no-untyped-call]
        except FIT_FAILURES:
            return None
        return out

    for idx, bp in enumerate(bucket_payloads):
        bucket_shape = (int(bp.ts.shape[0]), int(bp.ts.shape[1]))
        ui.on_compile_start(bucket_idx=idx, bucket_shape=bucket_shape)
        warm = run(bucket_step, predictors, bp, horizon)
        if warm is not None:
            last_grads = warm[1]
        if per_bucket is not None:
            run(per_bucket, bp)
        ui.on_compile_progress(bucket_idx=idx, total_buckets=total_buckets)
        ui.on_compile_done(bucket_idx=idx)

    if step_update is None or optimizer is None or trainable is None or penalty_step is None:
        return

    if last_grads is None:
        # Every bucket failed to solve at the start: zeros have the shapes.
        last_grads = jax.tree.map(jnp.zeros_like, eqx.filter(predictors, trainable))
    opt_state = optimizer.init(eqx.filter(predictors, trainable))
    zero_weight = jnp.asarray(0.0)
    # Compile the loop's non-bucket kernels here (one call each) so the run
    # starts with every kernel warm. ``last_grads`` is a real gradient from
    # the warm-up pass; the values are irrelevant, only the shapes.
    warm_penalty, _ = penalty_step(predictors, zero_weight, bound_penalty_points)
    jax.block_until_ready(warm_penalty)  # type: ignore[no-untyped-call]
    updated, opt_state = step_update(predictors, last_grads, last_grads, opt_state)
    jax.block_until_ready(updated)  # type: ignore[no-untyped-call]
    # The tournament's forward-only scorer gets its first trace here too.
    if score_bucket is not None:
        for bp in bucket_payloads:
            run(score_bucket, predictors, bp, horizon)

    if not settle:
        return

    # One update round, then re-trace every kernel on the updated (strong)
    # tree, absorbing the weak→strong retrace into the compile bracket.
    for bp in bucket_payloads:
        run(bucket_step, updated, bp, horizon)
    warm_penalty, _ = penalty_step(updated, zero_weight, bound_penalty_points)
    jax.block_until_ready(warm_penalty)  # type: ignore[no-untyped-call]
    updated, opt_state = step_update(updated, last_grads, last_grads, opt_state)
    jax.block_until_ready(updated)  # type: ignore[no-untyped-call]
    # The tournament's forward-only scorer reads the same post-update
    # predictors; settle it too so a scoring sweep never re-traces.
    if score_bucket is not None:
        for bp in bucket_payloads:
            run(score_bucket, updated, bp, horizon)
    ui.on_compile_progress(bucket_idx=total_buckets, total_buckets=total_buckets)


def _begin_phase(
    phase_idx: int,
    predictors: Any,
    optimizer: optax.GradientTransformation,
    opt_state: Any,
    *,
    config: OptaxTrainingConfig,
    trainable: Any,
) -> tuple[optax.GradientTransformation, Any]:
    """Apply the phase-boundary optimiser policy and return the pair to run with.

    A change in ``shooting_segments`` resets as ``reset_optimizer`` does: the nodes
    change shape, so the old state no longer fits the parameters.

    A phase either rebuilds the optimiser and discards its state, or keeps the
    live state and pushes the new learning rate into it. Phase 0 passes
    through untouched: its optimiser was built by the caller, and the
    tournament may already have trained against it.

    Both ``(optimizer, opt_state)`` come back together because a reset
    invalidates them jointly; :func:`_run_phases` rebuilds the fused
    ``step_update`` whenever the returned optimiser is a new instance.
    """
    if phase_idx == 0:
        return optimizer, opt_state

    phase = config.phases[phase_idx]
    if (
        phase.reset_optimizer
        or phase.shooting_segments != config.phases[phase_idx - 1].shooting_segments
    ):
        optimizer = _build_optimizer(phase.optimizer, _start_lr(phase.lr))
        opt_state = optimizer.init(eqx.filter(predictors, trainable))
        # A ready-made instance built with inject_hyperparams starts at its own
        # rate; _phase_lr writes this phase's only when the phase changed it.
        lr = _phase_lr(config, phase_idx)
        if lr is not None and _optimiser_state_supports_lr(opt_state):
            _set_lr(opt_state, lr)
        return optimizer, opt_state
    if callable(phase.lr):
        # A scheduled phase writes its learning rate before every step, and
        # TrainingPhase has refused a schedule on a raw optimiser.
        return optimizer, opt_state

    # No reset, so only the learning rate moves. ``__post_init__`` has already
    # refused a phase that changes the optimiser without a reset, so the live
    # state still belongs to the optimiser this phase names. A raw
    # ``optax.GradientTransformation`` has no injectable ``hyperparams``, so
    # an lr change on one is refused here rather than silently ignored.
    if phase.lr != config.phases[phase_idx - 1].lr:
        if not _optimiser_state_supports_lr(opt_state):
            raise ValueError(
                "OptaxTrainingConfig: phase "
                f"{phase_idx} changes lr with a raw optax.GradientTransformation "
                "that cannot be re-hyperparametrised. Pass a new instance built at "
                "the new rate with reset_optimizer=True, or an optimiser name or "
                "factory so the learning rate stays injectable."
            )
        _set_lr(opt_state, phase.lr)
    return optimizer, opt_state


class _BestTracker:
    """Lowest-data-loss snapshot and the patience counter, held together.

    Host-side only. Never pass this into a jitted function: ``eqx.filter_jit``
    would treat it as a static argument and hash it by identity, retracing
    once per instance.

    Two invariants hold between the fields: the snapshot is the parameters
    the loss was measured at, and both the minimum and the counter are
    scoped to a horizon rather than to the whole run.
    """

    def __init__(self, predictors: Any) -> None:
        self.best_loss = float("inf")
        self.best_predictors = predictors
        self.best_step: int | None = None
        self.steps_since_improvement = 0

    def begin_phase(self, predictors: Any, *, objective_changed: bool) -> None:
        """Phase-boundary bookkeeping for both pieces of state.

        The patience counter always resets. A plateau at the end of one phase
        would otherwise carry over and kill the next after a single step,
        before its fresh learning rate had any chance to act.

        The running minimum resets only when the loss changed meaning: a new
        horizon, or a new segment count. Losses over a prefix and losses over
        the full window are not comparable, and a single minimum across both
        lands in the shortest phase, so ``restore_best`` would hand back the
        least-trained model in the run. A segmented loss is not the model's
        own loss at all, since segments restart from nodes.
        """
        self.steps_since_improvement = 0
        if objective_changed:
            self.best_loss = float("inf")
            self.best_predictors = predictors
            self.best_step = None

    def update(self, loss: float, predictors: Any, step: int) -> None:
        """Record ``loss``, which must have been measured at ``predictors``.

        Pass the **pre-update** parameters. Passing the ones the optimiser
        just produced hands back a model whose loss is not the reported
        minimum, and ``loss_history`` then describes a different model.
        ``step`` is the run-wide index of this step in the loss history.
        """
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_predictors = predictors
            self.best_step = step
            self.steps_since_improvement = 0
        else:
            self.steps_since_improvement += 1

    def out_of_patience(self, patience: int) -> bool:
        """``patience_steps`` consecutive steps with no new minimum. ``0`` disables it."""
        return patience > 0 and self.steps_since_improvement >= patience


@dataclass
class _PhaseRun:
    """What one pass of :func:`_run_phases` produced, step by step.

    ``loss`` is the tracked loss (data term plus any trajectory penalty)
    and ``penalty`` the weighted bound penalty, so their sum is the
    objective the optimiser minimised. ``selection`` holds the
    ``select_score`` values and is empty when selection follows ``loss``.
    ``best_step`` indexes these lists. ``stopped_early`` is set when
    patience ended the final phase before its step budget. ``failure`` says
    why the run ended early on a solver error or a non-finite loss, and is
    ``None`` otherwise. ``restart_scores`` holds each tournament
    attempt's score, ``inf`` for one that failed, and is empty when no
    tournament ran. ``gap_term`` is the weighted gap term per step, 0 in
    single-shooting steps, and ``None`` when no phase is segmented.
    ``final_selection`` is the selection score at the returned parameters
    when they are not a recorded step, and ``None`` otherwise.
    """

    predictors: Any
    returned_loss: float
    loss: list[float]
    penalty: list[float]
    phase: list[int]
    selection: list[float]
    best_step: int | None
    stopped_early: bool
    failure: str | None = None
    restart_scores: tuple[float, ...] = ()
    gap_term: list[float] | None = None
    final_selection: float | None = None


def _select_ui(ui: TrainingUI | None, verbose: bool) -> TrainingUI:
    # An explicit ``ui=`` always wins, so a caller can swap in a custom UI
    # (a TensorBoard logger, say) without changing the loop.
    if ui is not None:
        return ui
    if not verbose:
        return SilentUI()
    return RichTrainingUI() if live_display_available() else PlainTrainingUI()


def train_with_optax(
    model: HybridModel,
    data: Data,
    config: OptaxTrainingConfig,
    *,
    key: Array,
    objective: Objective | None = None,
    freeze: Sequence[FreezeSpec] | FreezeSpec | None = None,
    trainable: Any = None,
    ui: TrainingUI | None = None,
    verbose: bool = True,
    validation: Data | None = None,
) -> FitResult:
    """Train ``model``'s predictors with Optax; what ``model.fit`` runs for an Optax config.

    Runs the phases described by ``config``, optionally preceded by a
    tournament. See the module docstring for what a step, a phase, and the
    tournament are, and :class:`OptaxTrainingConfig` for the fields. Every
    keyword means what it does for :meth:`HybridModel.fit
    <jaxhybridmodels.HybridModel.fit>`, and ``data`` and ``validation`` may
    be a ``Dataset`` or a list of experiments.

    ``history.loss`` is the raw per-step loss, measured before that step's
    update, concatenated across phases. It can go up. It is the data term
    plus any trajectory penalty; the bound penalty is in
    ``history.penalty``, so a ramping bound weight does not move the loss
    series. Evosax records best-so-far instead, so the two series mean
    different things.

    The returned model comes from the lowest-loss step when
    ``config.restore_best=True``, else the final step. Without validation
    that minimum resets whenever the phase horizon or segment count changes,
    so the returned model comes from the last horizon trained on. With
    ``validation=`` it runs across all phases on the validation score,
    single shooting at the full horizon, so the returned step can be in an
    earlier horizon or a segmented phase.

    A solver error or a non-finite loss after the first step ends the run: it
    warns and returns the best parameters so far, with ``stop_reason``
    ``"diverged"``. On the first step there is nothing to return, so it raises.
    """
    if not isinstance(config, OptaxTrainingConfig):
        raise TypeError(
            f"train_with_optax takes an OptaxTrainingConfig; got {type(config).__name__}"
        )
    if config.restart_steps > 0 and config.restarts == 0:
        # Not refused by the config, because fit_ensemble reads restart_steps
        # and takes the attempt count from n_seeds.
        warnings.warn(
            f"restart_steps={config.restart_steps} does nothing with "
            "restarts=0: one candidate has nothing to compete with.",
            RuntimeWarning,
            stacklevel=2,
        )
    dataset, validation_set, mask = model._prepare_fit(
        data, key=key, validation=validation, freeze=freeze, trainable=trainable, caller="fit"
    )
    try:
        run = _train_with_optax(
            model.predictors,
            dataset,
            config,
            objective=model._own_objective(objective),
            simulate_fn=model.simulate_fn,
            state_to_output=model.state_to_output,
            solver=model.solver,
            trainable=mask,
            key=key,
            ui=ui,
            verbose=verbose,
            validation=validation_set,
        )
    except FIT_FAILURES as exc:
        # The first step failed, so the error goes to the user. A note keeps its type.
        details = failure_details(
            exc,
            model.predictors,
            dataset=dataset,
            simulate_fn=model.simulate_fn,
            solver=model.solver,
        )
        if details:
            exc.add_note(details)
        raise
    return _fit_result(model, run)


def _fit_result(model: HybridModel, run: _PhaseRun) -> FitResult:
    """Wrap one phase run as the user-facing :class:`FitResult`."""
    return FitResult(
        model=model.with_predictors(run.predictors),
        history=FitHistory(
            loss=tuple(run.loss),
            penalty=tuple(run.penalty),
            phase=tuple(run.phase),
            validation_loss=tuple(run.selection),
            restart_scores=run.restart_scores,
            gap_term=tuple(run.gap_term or ()),
        ),
        best_step=run.best_step,
        stop_reason=_stop_reason(run),
        # Measured at the returned parameters, on the final phase's terms.
        measured_loss=run.returned_loss,
        measured_validation=run.final_selection,
    )


def _stop_reason(run: _PhaseRun) -> StopReason:
    if run.failure is not None:
        return "diverged"
    return "patience" if run.stopped_early else "budget_exhausted"


def _train_with_optax(
    predictors: Any,
    dataset: Dataset,
    config: OptaxTrainingConfig,
    *,
    objective: Objective | None = None,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    trainable: Any = None,
    key: Array,
    ui: TrainingUI | None = None,
    verbose: bool = True,
    validation: Dataset | None = None,
) -> _PhaseRun:
    """Train loose predictors and return the full per-step record.

    The engine behind :func:`train_with_optax`, on the pieces of a model
    rather than the model, after its checks have run.
    """
    if trainable is None:
        trainable = trainable_mask(predictors)

    if not dataset.bucket_payloads:
        raise ValueError("train_with_optax: dataset has no bucket payloads")
    # Checked before the warm-up compile, which a mismatch would waste.
    if validation is not None and validation.output_channel_names != dataset.output_channel_names:
        raise ValueError(
            f"validation channels {validation.output_channel_names} do not match the "
            f"training channels {dataset.output_channel_names}"
        )

    # Resolved before the dashboard opens, so a bad channel name or penalty
    # path raises without leaving a Rich Live display on the terminal.
    resolved = _resolve_objective(objective, predictors, dataset, config)
    ui_ = _select_ui(ui, verbose)
    ui_.on_run_start(total_steps=config.total_steps, num_phases=len(config.phases))
    with close_run_on_error(ui_):
        kernels = _build_training_kernels(
            predictors=predictors,
            dataset=dataset,
            config=config,
            resolved=resolved,
            simulate_fn=simulate_fn,
            state_to_output=state_to_output,
            solver=solver,
            trainable=trainable,
            ui=ui_,
        )
        select_score = (
            None
            if validation is None
            else build_dataset_score(kernels.score_bucket, validation, pooling=kernels.pooling)
        )

        tournament: tuple[float, ...] = ()
        if _tournament_enabled(config):
            lr, horizon = _tournament_settings(config)
            penalty = _tournament_penalty(config, kernels, kernels.sources)
            ranked, tournament = _shared_tournament(
                predictors,
                dataset,
                bucket_step=kernels.bucket_step,
                score_bucket=kernels.score_bucket,
                apply_update=kernels.apply_update,
                optimizer=kernels.optimizer,
                trainable=trainable,
                attempts=config.restarts + 1,
                restart_steps=config.restart_steps,
                restart_lr=lr,
                key=fold(key, "tournament"),
                horizon=horizon,
                top_k=1,
                pooling=kernels.pooling,
                ui=ui_,
                segmented=_first_phase_segments(config, kernels),
                penalty_grads=penalty,
            )
            predictors = ranked[0][1]

        run = _run_phases(
            predictors,
            dataset,
            config,
            kernels=kernels,
            sources=kernels.sources,
            trainable=trainable,
            ui=ui_,
            select_score=select_score,
            describe_failure=partial(
                failure_details, dataset=dataset, simulate_fn=simulate_fn, solver=solver
            ),
        )
        return replace(run, restart_scores=tournament)


def _phase_penalty_weight(phase: TrainingPhase, objective: Objective) -> float:
    """The phase's bound-penalty weight: its own override, else the objective's."""
    return float(
        objective.bound_penalty_weight
        if phase.bound_penalty_weight is None
        else phase.bound_penalty_weight
    )


def _resolve_objective(
    objective: Objective | None, predictors: Any, dataset: Dataset, config: OptaxTrainingConfig
) -> ResolvedObjective:
    """:func:`resolve_objective` with the bound penalty on when any phase weights it."""
    objective = Objective() if objective is None else objective
    penalty_on = any(_phase_penalty_weight(p, objective) > 0.0 for p in config.phases)
    return resolve_objective(objective, predictors, dataset, penalty_on=penalty_on)


def _run_phases(
    predictors: Any,
    dataset: Dataset,
    config: OptaxTrainingConfig,
    *,
    kernels: _Kernels,
    sources: tuple[PenaltyPointSource | None, ...],
    trainable: Any,
    ui: TrainingUI,
    select_score: Callable[[Any], float] | None = None,
    describe_failure: Callable[[BaseException, Any], str],
) -> _PhaseRun:
    """Run the phase schedule from a starting ``predictors``.

    The shared main-loop body behind :func:`train_with_optax` and the
    ensemble entry points. Takes the pre-built kernels and starts a fresh
    optimiser state; the caller owns warm-up compilation and any tournament
    selection. ``sources`` are the measured penalty points for ``dataset``,
    passed separately because a bootstrap resample gathers its own.

    The caller is responsible for the ``on_run_start`` side of the UI
    bracket; this function fires ``on_run_end``. A caller that runs this
    body several times (the ensembles, once per member) fires
    ``on_run_start`` before each call, so every member is its own UI run.

    Returns a :class:`_PhaseRun`. Its ``returned_loss`` is measured at the
    returned predictors: the best step's loss when ``config.restore_best``
    is set, else one more forward pass at the parameters after the last
    update. ``final_selection`` is the selection score there in the second
    case. The ensembles rank members on these, so no member is reported at
    a loss it never had.

    The fused ``step_update`` kernel comes from ``kernels`` and is reused
    while the optimiser is; a phase reset that rebuilds the optimiser
    rebuilds it too.

    ``select_score``, when given, replaces the tracked loss for picking the
    best step and for patience. It scores a fixed full-horizon target, so
    the running minimum then survives horizon changes.
    """
    optimizer = kernels.optimizer
    opt_state = optimizer.init(eqx.filter(predictors, trainable))
    step_update = kernels.step_update
    step_update_optimizer = optimizer

    losses_history: list[float] = []
    penalties: list[float] = []
    phases: list[int] = []
    selection: list[float] = []
    stopped_early = False
    best = _BestTracker(predictors)
    # The parameters the last recorded loss was measured at: where a failed run
    # falls back to, since the step that failed may have poisoned ``predictors``.
    last_measured = predictors
    failure: str | None = None
    # Multiple shooting: the nodes of the current segmented phase, and the
    # gap term per step, recorded only when some phase is segmented.
    nodes: Nodes | None = None
    shooting_update = kernels.shooting_update
    shooting_update_optimizer = optimizer
    continuity: list[float] | None = (
        [] if any(phase.shooting_segments > 1 for phase in config.phases) else None
    )

    for phase_idx, phase in enumerate(config.phases):
        optimizer, opt_state = _begin_phase(
            phase_idx,
            predictors,
            optimizer,
            opt_state,
            config=config,
            trainable=trainable,
        )
        if optimizer is not step_update_optimizer:
            # A reset built a fresh optimiser; its fused kernel must too.
            step_update = _build_step_update(optimizer=optimizer, trainable=trainable)
            step_update_optimizer = optimizer

        shooting = kernels.shooting.get(phase.shooting_segments)
        if shooting is None:
            nodes = None
        else:
            if optimizer is not shooting_update_optimizer:
                shooting_update = _build_shooting_update(optimizer=optimizer, trainable=trainable)
                shooting_update_optimizer = optimizer
            fresh = (
                phase_idx == 0
                or phase.shooting_segments != config.phases[phase_idx - 1].shooting_segments
            )
            if fresh:
                # New segments start on a solve at the current predictors, so
                # the phase opens with closed gaps at the loss it inherited.
                nodes = initial_nodes(
                    predictors, dataset, phase.shooting_segments, kernels.simulate
                )
            if fresh or phase.reset_optimizer:
                assert nodes is not None
                opt_state = _init_shooting_state(
                    optimizer, predictors, nodes, trainable, _phase_lr(config, phase_idx)
                )
        continuity_weight = jnp.asarray(float(phase.continuity_weight))

        horizon = jnp.asarray(phase.loss_horizon)
        # What each bucket's loss counts for in the dataset loss. Depends on
        # the horizon, so it is recomputed per phase, on the host.
        shares = kernels.pooling.shares(dataset.bucket_payloads, horizon)
        weight = _phase_penalty_weight(phase, kernels.objective)
        # Traced, not closed over: a Python float that changed per phase
        # would retrace ``bucket_step`` at every phase boundary. Same reason
        # ``horizon`` is passed rather than baked in.
        bound_penalty_weight = jnp.asarray(weight)
        # Host-side per phase: the keep-mask must be concrete to index the
        # gathered points. A shape change across phases retraces only the
        # small penalty kernel, never ``bucket_step``.
        phase_points = select_penalty_points(sources, kernels.extras, phase.loss_horizon)
        lrs = _scheduled_lrs(phase)

        best.begin_phase(
            predictors,
            objective_changed=select_score is None and _objective_changed(config, phase_idx),
        )
        # Only the last phase decides the reported stop reason.
        stopped_early = False

        ui.on_phase_start(
            phase_idx=phase_idx,
            phase_steps=phase.steps,
            lr=_running_lr(opt_state, phase),
            optimizer=phase.optimizer,
        )

        for step in range(phase.steps):
            if lrs is not None:
                _set_lr(opt_state, lrs[step])
            # The parameters this step evaluates. The update is dispatched before
            # the loss is read, so a non-finite loss surfaces after ``predictors``
            # already holds the next values; the diagnosis must re-solve these.
            step_start = predictors
            try:
                gap_total = jnp.asarray(0.0)
                if shooting is None:
                    total_loss, acc_grads = _training_step(
                        predictors, dataset, kernels.bucket_step, horizon, trainable, shares
                    )
                else:
                    assert nodes is not None
                    total_loss, gap_total, acc_grads, node_grads = _shooting_training_step(
                        predictors, nodes, dataset, shooting, horizon, continuity_weight, shares
                    )
                avg_penalty, penalty_grads = kernels.penalty_step(
                    predictors, bound_penalty_weight, phase_points
                )
                # Dispatch the update before blocking on the loss values. Both
                # float() calls are host syncs; reading them first left the
                # accelerator idle through the Python bookkeeping every step.
                # The fused kernel merges the penalty
                # grads (charged once per step, not once per bucket) and runs
                # the optimiser update in a single launch.
                previous_predictors = predictors
                if shooting is None:
                    predictors, opt_state = step_update(
                        predictors, acc_grads, penalty_grads, opt_state
                    )
                else:
                    assert nodes is not None
                    predictors, z, opt_state = shooting_update(
                        predictors,
                        nodes.z,
                        acc_grads,
                        node_grads,
                        penalty_grads,
                        opt_state,
                    )
                    nodes = nodes._replace(z=z)

                # History and early stopping follow the pooled dataset loss
                # (the data term plus any configured trajectory penalty):
                # tracking the bound-penalty weight too would let "best" move
                # when only the penalty weight changed.
                loss_value = float(total_loss)
                gap_value = float(gap_total)
                penalty_value = float(avg_penalty)
                if not all(map(math.isfinite, (loss_value, gap_value, penalty_value))):
                    # One bad step poisons the weights through its gradient, so
                    # every later step would be NaN too and burn the budget.
                    raise FloatingPointError(
                        f"non-finite loss {loss_value}, gap term {gap_value} or "
                        f"penalty {penalty_value}"
                    )
                # A segmented phase minimises data and gaps together, so its
                # patience follows both.
                score = loss_value + gap_value
                if select_score is not None:
                    score = _validation_score(select_score, previous_predictors)
            except FIT_FAILURES as exc:
                # Nothing was measured, so there is nothing to hand back.
                if not losses_history:
                    raise
                failure = f"{failure_summary(exc)} {describe_failure(exc, step_start)}".strip()
                break
            last_measured = previous_predictors
            losses_history.append(loss_value)
            penalties.append(weight * penalty_value)
            phases.append(phase_idx)
            if continuity is not None:
                continuity.append(gap_value)
            if select_score is not None:
                selection.append(score)
            # ``previous_predictors``, not ``predictors``: avg_data was
            # measured before the update was applied.
            best.update(score, previous_predictors, len(losses_history) - 1)

            ui.on_step_end(
                step_idx=step,
                phase_idx=phase_idx,
                loss=loss_value,
                penalty=penalty_value,
            )

            if best.out_of_patience(config.patience_steps):
                stopped_early = step < phase.steps - 1
                break

        ui.on_phase_end(phase_idx=phase_idx)
        if failure is not None:
            break

    if failure is not None:
        kept = "the best parameters so far" if config.restore_best else "the last measured step"
        text = (
            f"fit failed at step {len(losses_history)} and returned {kept} "
            f"(stop_reason='diverged'): {failure}"
        )
        ui.on_message(level="error", text=text)
        warnings.warn(text, RuntimeWarning, stacklevel=2)
        # The running minimum resets on a horizon change, so a failure right
        # after one has no measured best to return.
        if best.best_step is None:
            predictors = last_measured
        else:
            predictors = best.best_predictors if config.restore_best else last_measured

    final_predictors = (
        best.best_predictors if config.restore_best and failure is None else predictors
    )
    final_selection: float | None = None
    last = config.phases[-1]
    if not losses_history:
        returned_loss = float("nan")
    elif config.restore_best and best.best_step is not None:
        # The best step's training loss, measured at ``best.best_predictors``
        # (the pre-update parameters of that step), so it labels the model
        # that is about to come back. ``best.best_loss`` is the validation
        # score when there is a validation set, so read the history instead.
        returned_loss = losses_history[best.best_step]
        if not _same_terms(config.phases[phases[best.best_step]], last):
            # Chosen by validation from a phase with another horizon or with
            # segments, so that loss is on other terms: measure again.
            returned_loss, _ = _measure_returned(
                final_predictors, dataset, kernels, last.loss_horizon, None
            )
    elif failure is None:
        # The last recorded loss was measured one update before the returned
        # parameters, so measure them once more, on the last phase's terms.
        returned_loss, final_selection = _measure_returned(
            final_predictors, dataset, kernels, last.loss_horizon, select_score
        )
    else:
        returned_loss = losses_history[-1]
        if not _same_terms(config.phases[phases[-1]], last):
            returned_loss, _ = _measure_returned(
                final_predictors, dataset, kernels, last.loss_horizon, None
            )
    ui.on_run_end(returned_loss=returned_loss)
    return _PhaseRun(
        predictors=final_predictors,
        returned_loss=returned_loss,
        loss=losses_history,
        penalty=penalties,
        phase=phases,
        selection=selection,
        best_step=best.best_step if config.restore_best else None,
        stopped_early=stopped_early,
        failure=failure,
        gap_term=continuity,
        final_selection=final_selection,
    )


def _same_terms(phase: TrainingPhase, last: TrainingPhase) -> bool:
    """Does a step of ``phase`` measure the loss as the final phase does?"""
    return phase.loss_horizon == last.loss_horizon and phase.shooting_segments == 1


def _validation_score(select_score: Callable[[Any], float], predictors: Any) -> float:
    """The validation score, or ``inf`` when the validation set does not solve.

    Training is still healthy when only the validation solve fails, so the step
    is kept and simply cannot be chosen. A warning says so.
    """
    try:
        return select_score(predictors)
    except FIT_FAILURES as exc:
        warnings.warn(
            f"the validation set gives no finite loss at this step ({failure_summary(exc)}); "
            "the step is kept but cannot be selected",
            RuntimeWarning,
            stacklevel=3,
        )
        return math.inf


def _measure_returned(
    predictors: Any,
    dataset: Dataset,
    kernels: _Kernels,
    horizon: float,
    select_score: Callable[[Any], float] | None,
) -> tuple[float, float | None]:
    """The pooled loss, and the selection score, at the parameters a run returns.

    The last phase is single shooting, so its forward-only scorer is the
    loss the history recorded. A failure here keeps the run, reported as NaN.
    """
    horizon_ = jnp.asarray(horizon)
    shares = kernels.pooling.shares(dataset.bucket_payloads, horizon_)
    try:
        loss = sum(
            float(kernels.score_bucket(predictors, bp, horizon_, share))
            for bp, share in zip(dataset.bucket_payloads, shares, strict=True)
        )
    except FIT_FAILURES:
        loss = math.nan
    selection = None
    if select_score is not None:
        try:
            selection = select_score(predictors)
        except (*FIT_FAILURES, FloatingPointError):
            selection = math.nan
    if not math.isfinite(loss):
        warnings.warn(
            "the parameters after the last update do not give a finite training loss; "
            "returned_loss is NaN. restore_best=True returns the best measured step instead",
            RuntimeWarning,
            stacklevel=3,
        )
    return loss, selection


@dataclass(frozen=True)
class _Kernels:
    """The compiled pieces and resolved objective one run (or ensemble) shares.

    ``sources`` are the measured penalty points of the dataset the kernels
    were built against and ``extras`` the objective's extra points, one per
    ``BoundedPredictor`` in traversal order. Host-side only; never passed
    into a jitted function.

    ``shooting`` holds the multiple-shooting kernels for each segment count
    the schedule uses, ``simulate`` the never-raising solve the nodes start
    on, and ``shooting_update`` the segmented update for ``optimizer``.
    ``pooling`` weights each bucket's loss into the dataset loss.
    """

    objective: Objective
    pooling: Pooling
    bucket_step: Callable[..., tuple[Array, Any]]
    penalty_step: Callable[..., tuple[Array, Any]]
    score_bucket: Callable[..., Array]
    optimizer: optax.GradientTransformation
    apply_update: Callable[..., tuple[Any, Any]]
    step_update: Callable[..., tuple[Any, Any]]
    sources: tuple[PenaltyPointSource | None, ...]
    extras: tuple[Array, ...]
    shooting: dict[int, ShootingKernels]
    simulate: Callable[..., tuple[Array, Array]]
    shooting_update: Callable[..., tuple[Any, tuple[Array, ...], Any]]


def _build_training_kernels(
    *,
    predictors: Any,
    dataset: Dataset,
    config: OptaxTrainingConfig,
    resolved: ResolvedObjective,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    trainable: Any,
    ui: TrainingUI,
) -> _Kernels:
    """Build the compiled kernels and optimiser for a resolved objective, and warm the caches.

    Shared by :func:`train_with_optax` and the ensemble entry points so a
    seed/bootstrap ensemble reuses the exact same kernel construction. The
    jit caches come back already populated by a warm-up pass.

    The caller owns the ``on_run_start`` side of the UI bracket: the
    warm-up compile events below are meant to land inside a run, and the
    ensembles fire ``on_run_start`` before every member, of which this is
    the first.
    """
    if isinstance(solver.adjoint, diffrax.ForwardMode):
        # Optax steps take reverse-mode gradients, which diffrax's forward
        # mode refuses with an error about while loops that never names it.
        raise ValueError(
            "fit: SolverConfig(adjoint=ForwardMode()) supports forward-mode "
            "derivatives only, and training takes reverse-mode gradients. Use Direct, "
            "RecursiveCheckpoint or Backsolve for fitting; ForwardMode suits "
            'make_problem(ad_mode="forward").'
        )
    bucket_payloads = dataset.bucket_payloads
    objective, loss_fn = resolved.objective, resolved.loss_fn
    sources, extras = resolved.sources, resolved.extras

    bucket_step = build_bucket_step(
        simulate_fn=simulate_fn,
        state_to_output=state_to_output,
        solver=solver,
        loss_fn=loss_fn,
        trainable=trainable,
        trajectory_penalty_fn=objective.trajectory_penalty_fn,
        trajectory_penalty_weight=objective.trajectory_penalty_weight,
    )
    penalty_step = build_penalty_step(
        bound_penalty_fn=objective.resolved_bound_penalty_fn, trainable=trainable
    )
    score_bucket = build_score_bucket(
        simulate_fn=simulate_fn,
        state_to_output=state_to_output,
        solver=solver,
        loss_fn=loss_fn,
        trajectory_penalty_fn=objective.trajectory_penalty_fn,
        trajectory_penalty_weight=objective.trajectory_penalty_weight,
    )
    # Settle only when the run can hit the weak→strong scalar flip: a
    # custom masks may train weak-typed scalar leaves, and JAX's cache keys
    # 0-d leaves by value+weak_type, so the first update would retrace
    # every kernel once (seconds-to-minutes of ODE compile) mid-run.
    # Strong-typed or frozen scalars never flip, so skip the settle entirely
    # and keep the "one trace per bucket shape" contract untouched.
    settle = _has_weak_scalar_trainable(predictors, trainable)
    first = config.phases[0]
    optimizer = _build_optimizer(first.optimizer, _start_lr(first.lr))
    apply_update = build_apply_update(optimizer=optimizer, trainable=trainable)
    step_update = _build_step_update(optimizer=optimizer, trainable=trainable)
    shooting = {
        count: build_shooting_kernels(
            segments=count,
            simulate_fn=simulate_fn,
            state_to_output=state_to_output,
            solver=solver,
            loss_fn=loss_fn,
            trainable=trainable,
            trajectory_penalty_fn=objective.trajectory_penalty_fn,
            trajectory_penalty_weight=objective.trajectory_penalty_weight,
        )
        for count in sorted(
            {phase.shooting_segments for phase in config.phases if phase.shooting_segments > 1}
        )
    }
    simulate = build_checked_simulation(simulate_fn=simulate_fn, solver=solver)
    shooting_update = _build_shooting_update(optimizer=optimizer, trainable=trainable)
    warm_nodes: dict[int, list[tuple[Array, Array, Any]]] = {count: [] for count in shooting}

    def warm_shooting(bp: BucketPayload) -> None:
        """Trace each segment count's kernels, and the starting solve, for one bucket."""
        for count, kernels_ in shooting.items():
            z, scale = bucket_nodes(predictors, bp, count, simulate)
            # A start that does not solve still compiles; zeros keep the shapes.
            z_grads = jnp.zeros_like(z)
            try:
                (warm, _), (_, z_grads) = kernels_.step(predictors, z, scale, bp, 1.0, 1.0)
                jax.block_until_ready(warm)  # type: ignore[no-untyped-call]
                if _tournament_enabled(config) and first.shooting_segments == count:
                    jax.block_until_ready(kernels_.value(predictors, z, scale, bp, 1.0, 1.0))  # type: ignore[no-untyped-call]
            except FIT_FAILURES:
                pass
            warm_nodes[count].append((z, z_grads, scale))

    _warmup_compile(
        predictors,
        bucket_payloads,
        bucket_step=bucket_step,
        ui=ui,
        horizon=jnp.asarray(1.0),
        penalty_step=penalty_step,
        optimizer=optimizer,
        step_update=step_update,
        trainable=trainable,
        bound_penalty_points=select_penalty_points(sources, extras, 1.0),
        score_bucket=score_bucket if _tournament_enabled(config) else None,
        settle=settle,
        per_bucket=warm_shooting if shooting else None,
    )
    for per_bucket in warm_nodes.values():
        # The segmented update, traced once per segment count, since the
        # node shapes differ.
        nodes = Nodes(tuple(z for z, _, _ in per_bucket), tuple(s for *_, s in per_bucket))
        opt_state = _init_shooting_state(
            optimizer, predictors, nodes, trainable, _phase_lr(config, 0)
        )
        grads = eqx.filter(predictors, trainable)
        warm, _, _ = shooting_update(
            predictors,
            nodes.z,
            grads,
            tuple(g for _, g, _ in per_bucket),
            grads,
            opt_state,
        )
        jax.block_until_ready(warm)  # type: ignore[no-untyped-call]
    return _Kernels(
        objective=objective,
        pooling=resolved.pooling,
        bucket_step=bucket_step,
        penalty_step=penalty_step,
        score_bucket=score_bucket,
        optimizer=optimizer,
        apply_update=apply_update,
        step_update=step_update,
        sources=sources,
        extras=extras,
        shooting=shooting,
        simulate=simulate,
        shooting_update=shooting_update,
    )


def _fit_ensemble(
    model: HybridModel,
    data: Data,
    config: OptaxTrainingConfig,
    *,
    key: Array,
    n_members: int,
    n_seeds: int | None,
    bootstrap: bool,
    seeds_per_member: int = 1,
    objective: Objective | None = None,
    freeze: Sequence[FreezeSpec] | FreezeSpec | None = None,
    trainable: Any = None,
    ui: TrainingUI | None = None,
    verbose: bool = True,
    validation: Data | None = None,
) -> list[FitResult]:
    """The body of :meth:`HybridModel.fit_ensemble`; see there for the two modes.

    The kernels are built and warmed once and shared by every member. Each
    member is its own UI run: the warm-up compile and the first scoring
    sweep land inside the first member's bracket, and ``_run_phases`` fires
    each member's ``on_run_end``.
    """
    for name, value in (
        ("n_members", n_members),
        ("n_seeds", n_seeds),
        ("seeds_per_member", seeds_per_member),
    ):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError(f"fit_ensemble: {name} must be an int; got {value!r}")
    if n_members < 1:
        raise ValueError(f"fit_ensemble: n_members must be >= 1, got {n_members}")
    # Each mode has its own seed count, so neither keyword has a default that
    # silently means something else in the other mode.
    if bootstrap and n_seeds is not None:
        raise ValueError(
            "fit_ensemble: n_seeds is for the seed ensemble; with bootstrap=True set "
            "seeds_per_member, the seeds scored on each resample"
        )
    if not bootstrap and seeds_per_member != 1:
        raise ValueError(
            "fit_ensemble: seeds_per_member is for the bootstrap ensemble; without "
            "bootstrap set n_seeds, the seeds scored before the best n_members are trained"
        )
    if bootstrap:
        n_seeds = seeds_per_member
        if n_seeds < 1:
            raise ValueError(f"fit_ensemble: seeds_per_member must be >= 1, got {n_seeds}")
    else:
        n_seeds = n_members if n_seeds is None else n_seeds
        if n_seeds < 1:
            raise ValueError(f"fit_ensemble: n_seeds must be >= 1, got {n_seeds}")
    if not bootstrap and n_members > n_seeds:
        raise ValueError(
            f"fit_ensemble: n_members={n_members} exceeds n_seeds={n_seeds}; a seed "
            "ensemble trains the best n_members of n_seeds seeds"
        )
    dataset, validation_set, mask = model._prepare_fit(
        data,
        key=key,
        validation=validation,
        freeze=freeze,
        trainable=trainable,
        caller="fit_ensemble",
    )
    predictors = model.predictors

    # Resolved before the dashboard opens; see _train_with_optax.
    resolved = _resolve_objective(model._own_objective(objective), predictors, dataset, config)
    ui_ = _select_ui(ui, verbose)
    ui_.on_run_start(total_steps=config.total_steps, num_phases=len(config.phases))
    with close_run_on_error(ui_):
        kernels = _build_training_kernels(
            predictors=predictors,
            dataset=dataset,
            config=config,
            resolved=resolved,
            simulate_fn=model.simulate_fn,
            state_to_output=model.state_to_output,
            solver=model.solver,
            trainable=mask,
            ui=ui_,
        )
        select_score = (
            None
            if validation_set is None
            else build_dataset_score(kernels.score_bucket, validation_set, pooling=kernels.pooling)
        )

        lr, horizon = _tournament_settings(config)

        def rank(data_: Dataset, seed_key: Array, top_k: int) -> _Tournament:
            return _shared_tournament(
                predictors,
                data_,
                bucket_step=kernels.bucket_step,
                score_bucket=kernels.score_bucket,
                apply_update=kernels.apply_update,
                optimizer=kernels.optimizer,
                trainable=mask,
                attempts=n_seeds,
                # One seed has nothing to choose between, so it is only scored,
                # not trained for steps the history would not record.
                restart_steps=config.restart_steps if n_seeds > 1 else 0,
                restart_lr=lr,
                key=seed_key,
                horizon=horizon,
                top_k=top_k,
                pooling=kernels.pooling,
                ui=ui_,
                segmented=_first_phase_segments(config, kernels),
                keep_start=False,
                # A resample gathers its own measured penalty points.
                penalty_grads=_tournament_penalty(
                    config,
                    kernels,
                    data_penalty_points(predictors, data_) if bootstrap else kernels.sources,
                ),
            )

        # (training data, seed) per member. The key labels are the ones the
        # earlier train_seed_ensemble and train_bootstrap_ensemble used, so a
        # given key still draws the same members.
        # Each job carries its tournament's scores; a seed ensemble's members
        # share one tournament.
        jobs: list[tuple[Dataset, tuple[float, Any], tuple[float, ...]]]
        if bootstrap:
            jobs = []
            for s in range(n_members):
                boot = make_bootstrap_dataset(dataset, key=fold(key, f"bootstrap_{s}"))
                sample_key = fold(key, f"bootstrap_seeds_{s}")
                best, scores = rank(boot, fold(sample_key, "bootstrap_sample_tournament"), 1)
                jobs.append((boot, best[0], scores))
        else:
            ranked, scores = rank(dataset, fold(key, "seed_ensemble_tournament"), n_members)
            jobs = [(dataset, seed, scores) for seed in ranked]

        trained: list[tuple[float, FitResult]] = []
        # The first member's on_run_start is the one opened above.
        run_open = True
        for data_, (seed_score, candidate), scores in jobs:
            if not math.isfinite(seed_score):
                continue
            if not run_open:
                ui_.on_run_start(total_steps=config.total_steps, num_phases=len(config.phases))
            run_open = False
            try:
                run = _run_phases(
                    candidate,
                    data_,
                    config,
                    kernels=kernels,
                    # A resample changes the covariate values, so its measured
                    # penalty points are gathered from the resample itself.
                    sources=(
                        data_penalty_points(predictors, data_) if bootstrap else kernels.sources
                    ),
                    trainable=mask,
                    ui=ui_,
                    select_score=select_score,
                    describe_failure=partial(
                        failure_details,
                        dataset=data_,
                        simulate_fn=model.simulate_fn,
                        solver=model.solver,
                    ),
                )
            except FIT_FAILURES:
                # Failed on its first step, so it is dropped like a failed seed.
                ui_.on_run_end(returned_loss=math.nan)
                continue
            # One attempt chose nothing, so it records no tournament.
            tournament = scores if n_seeds > 1 else ()
            result = _fit_result(model, replace(run, restart_scores=tournament))
            trained.append((_member_score(run), result))

        if run_open:
            ui_.on_run_end(returned_loss=math.nan)

    if not trained:
        raise RuntimeError(
            "fit_ensemble: every seed failed (a solver error or a non-finite loss); "
            "no member was trained"
        )
    if len(trained) < n_members:
        warnings.warn(
            f"fit_ensemble: {n_members - len(trained)} of {n_members} members failed to "
            f"train and are left out, so {len(trained)} come back",
            RuntimeWarning,
            stacklevel=2,
        )
    # Stable, so a tie keeps the seed ranking. A bootstrap member's training
    # loss is on its own resample, so without validation its rank is only a
    # rough guide.
    return [result for _, result in sorted(trained, key=lambda pair: pair[0])]


def _member_score(run: _PhaseRun) -> float:
    """Sort key for an ensemble member, measured at its returned parameters.

    The validation loss when there is one, else the training loss. NaN would
    break the ordering of the whole sort, so it ranks as ``inf``.
    """
    if run.selection:
        if run.best_step is not None:
            loss = run.selection[run.best_step]
        else:
            loss = run.selection[-1] if run.final_selection is None else run.final_selection
    else:
        loss = run.returned_loss
    return loss if not math.isnan(loss) else math.inf
