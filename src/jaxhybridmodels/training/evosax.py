"""Gradient-free training loop for small-parameter predictors, driven by evosax.

Evolutionary search instead of gradient descent. Each generation samples
a *population* of candidate parameter vectors, scores them all, and lets
CMA-ES move its sampling distribution towards the good ones. No
derivative is ever taken, which is what makes it useful when the ODE
adjoint is unreliable or the loss surface is full of local minima.

The cost is that evaluations needed grow quickly with parameter count.
This loop targets small kinetic predictors, roughly 4 to 10 trainable
scalars. Use ``jaxhybridmodels.training.optax`` for network-sized fits, or
run this first and polish with Optax afterwards.

There are no phases. The run is ``generations`` generations over a population of
``population_size`` individuals; one generation is the Evosax step.

JIT boundary
------------
The trainable parameters are ravelled to one flat vector via
``jax.flatten_util.ravel_pytree``. The per-individual loss
``single_eval(flat) -> scalar`` unflattens it, glues it back to the
static part with ``eqx.combine`` (closed over, since callables and
static fields cannot pass through ``vmap``), and runs the bucket
dispatch loop inside the trace, so the whole multi-bucket forward pass
becomes one fused kernel. ``population_eval =
eqx.filter_jit(jax.vmap(single_eval))`` evaluates the population in
parallel.

Initial-population modes
------------------------
``"current"``
    CMA-ES starts with ``mean = flat`` and ``std = init_sigma``. Its
    first ``ask`` produces the initial population.
``"uniform_box"``
    A per-individual ``flat + Uniform(-extent, extent)`` is built
    host-side and **evaluated directly in generation 0**, bypassing
    CMA-ES's first ``ask``. The strategy is initialised with ``mean =
    flat`` and a step size of ``extent / sqrt(3)``, the standard deviation
    of that box, so the following ``tell`` reads the injected offsets as
    steps of their true size. With ``init_sigma`` there, a box wider than
    the step size reads as huge steps and the next generation spreads far
    past the box.
``"lhs_box"``
    Same shape as ``uniform_box`` with offsets from
    ``scipy.stats.qmc.LatinHypercube``, computed host-side (``scipy`` is
    a hard dependency). Skipping the first ``ask`` is required here: a
    prescribed LHS pattern reaches generation 0 only by direct injection.

Failed candidates
-----------------
The population is solved with ``SolverConfig.throw`` off, so a candidate
whose solve fails gets a non-finite fitness instead of raising for the
whole population. Host-side, those candidates are given a fitness just
above the generation's worst finite one, so CMA-ES ranks them last and the
search goes on. ``history.failed_candidates`` counts them per generation.
A generation where every candidate fails ends the run. A ``simulate_fn``
that calls ``diffrax.diffeqsolve`` itself must pass ``throw=solver.throw``
for this to apply; one that ignores it still fails the generation.

Best-ever tracking
------------------
Each generation's ``argmin(fitness)`` is compared host-side against the
running best. The winning flat vector is turned back into predictors only
at run end. CMA-ES's own ``state.best_solution`` is deliberately unused,
so the contract stays the same whichever strategy is plugged in. With a
``validation=`` set, each generation's best is also scored on it, and the
returned predictors are the generation best with the lowest validation
score.
"""

# ruff: noqa: F722

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.flatten_util as jfu
import jax.numpy as jnp
import jax.random as jr
from evosax.algorithms.distribution_based.cma_es import CMA_ES
from evosax.algorithms.distribution_based.sep_cma_es import Sep_CMA_ES
from evosax.algorithms.distribution_based.simple_es import SimpleES
from jax import Array
from scipy.stats import qmc

from jaxhybridmodels._hooks import observe_bucket
from jaxhybridmodels.data import BucketPayload, Data, Dataset
from jaxhybridmodels.objective import Objective, resolve_objective
from jaxhybridmodels.penalties import select_penalty_points
from jaxhybridmodels.results import FitHistory, FitResult
from jaxhybridmodels.rng import fold
from jaxhybridmodels.solver import SolverConfig, check_batch_size, map_rows
from jaxhybridmodels.trainable import FreezeSpec, trainable_mask
from jaxhybridmodels.training.kernels import (
    FIT_FAILURES,
    build_dataset_score,
    build_score_bucket,
    failure_details,
    failure_summary,
    simulate_bucket,
    split_share,
)
from jaxhybridmodels.ui.base import EvosaxUI, SilentUI, close_run_on_error
from jaxhybridmodels.ui.evosax import RichEvosaxUI
from jaxhybridmodels.ui.plain import PlainEvosaxUI, live_display_available

if TYPE_CHECKING:
    from jaxhybridmodels.model import HybridModel

_SUPPORTED_INIT_MODES: tuple[str, ...] = ("current", "uniform_box", "lhs_box")

ALGORITHM_REGISTRY: dict[str, type] = {
    "CMA_ES": CMA_ES,
    "Sep_CMA_ES": Sep_CMA_ES,
    "SimpleES": SimpleES,
}
"""Name → evosax strategy class. Extend via :func:`register_algorithm`.

Each strategy must construct as ``cls(population_size=..., solution=flat)``
and carry ``default_params`` with a ``std_init`` field (CMA-ES family).
The shipped set all do. ``SimpleES`` additionally accepts a default
``optimizer`` argument, which this loop leaves at evosax's default.
"""


def register_algorithm(name: str, cls: type) -> None:
    """Register an evosax strategy class under ``name`` for ``algorithm=``.

    After registration, ``EvosaxTrainingConfig(algorithm=name)`` builds that
    strategy. Re-registering an existing name overwrites without warning.
    Mirrors :func:`jaxhybridmodels.solver.register_solver`.
    """
    ALGORITHM_REGISTRY[name] = cls


@dataclass(frozen=True, kw_only=True)
class EvosaxTrainingConfig:
    """Search settings for :func:`train_with_evosax` and Evosax ``HybridModel.fit``.

    What is minimised lives in :class:`~jaxhybridmodels.Objective`, passed
    separately as ``objective=``. Unlike
    :class:`~jaxhybridmodels.training.optax.OptaxTrainingConfig` there are
    no phases: the run is a flat loop, so every field is a scalar.

    Attributes
    ----------
    algorithm
        Evosax strategy name, one of the keys of ``ALGORITHM_REGISTRY``:
        ``"CMA_ES"`` (default), ``"Sep_CMA_ES"``, ``"SimpleES"``. Add
        another strategy with :func:`register_algorithm`.
    population_size
        Individuals per generation, evaluated in parallel through ``vmap``.
    population_batch_size
        How many individuals to evaluate at once. ``None`` (default) evaluates
        the whole population together. A number evaluates that many at a time,
        for a population that does not fit in memory; the fitness values are the
        same. ``SolverConfig.batch_size`` splits the experiments in the same way,
        and the two combine.
    generations
        Number of generations, run in sequence. Each one solves the whole
        population once.
    init
        Initial-population scheme: ``"current"`` centres the search on the
        current values, ``"uniform_box"`` and ``"lhs_box"`` draw the first
        population in a box around them. The module docstring explains the
        difference.
    init_box_extent
        Half-width of the box for ``"uniform_box"`` and ``"lhs_box"``.
        Ignored by ``"current"``.
    init_sigma
        Initial CMA-ES step size for ``"current"``. The box-init modes start
        at the box's own standard deviation, ``init_box_extent / sqrt(3)``,
        instead. CMA-ES adapts it after the first ``tell``.
    log_every
        UI heartbeat cadence. Honoured only by the Rich UIs; the silent
        and recording UIs see every generation.
    """

    algorithm: str = "CMA_ES"
    population_size: int = 64
    population_batch_size: int | None = None
    generations: int = 100
    init: Literal["current", "uniform_box", "lhs_box"] = "current"
    init_box_extent: float = 2.0
    init_sigma: float = 0.1
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHM_REGISTRY:
            raise ValueError(
                f"EvosaxTrainingConfig.algorithm={self.algorithm!r} is not supported; "
                f"available: {sorted(ALGORITHM_REGISTRY)}"
            )
        if self.init not in _SUPPORTED_INIT_MODES:
            raise ValueError(
                f"EvosaxTrainingConfig.init={self.init!r} is not supported; "
                f"available: {list(_SUPPORTED_INIT_MODES)}"
            )
        if self.population_size <= 0:
            raise ValueError("EvosaxTrainingConfig.population_size must be > 0")
        check_batch_size(self.population_batch_size, "EvosaxTrainingConfig.population_batch_size")
        if self.generations <= 0:
            raise ValueError("EvosaxTrainingConfig.generations must be > 0")
        if not math.isfinite(self.init_box_extent) or self.init_box_extent < 0.0:
            raise ValueError("EvosaxTrainingConfig.init_box_extent must be finite and non-negative")
        if not math.isfinite(self.init_sigma) or self.init_sigma <= 0.0:
            raise ValueError("EvosaxTrainingConfig.init_sigma must be finite and positive")
        if self.log_every < 1:
            raise ValueError("EvosaxTrainingConfig.log_every must be at least 1")


def _build_single_eval(
    *,
    static_predictor: Any,
    unflatten: Callable[[Array], Any],
    bucket_payloads: tuple[BucketPayload, ...],
    shares: tuple[Array, ...],
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    loss_fn: Callable[[Array, BucketPayload], Array],
    bound_penalty_fn: Callable[[Any, tuple[Array, ...]], Array],
    bound_penalty_points: tuple[Array, ...] = (),
    bound_penalty_weight: float,
    trajectory_penalty_fn: Callable[[Array, BucketPayload], Array] | None = None,
    trajectory_penalty_weight: float = 0.0,
) -> Callable[[Array], Array]:
    """Return the per-individual loss closure ``single_eval(flat) -> scalar``.

    Closes over everything that cannot pass through ``vmap``: the static
    partition, the ``ravel_pytree`` unflatten closure, the bucket
    payloads, ``simulate_fn`` and ``state_to_output``, the solver config
    and the resolved loss. The bucket loop unrolls inside the trace, so
    the multi-bucket forward pass becomes one fused kernel.

    Each bucket's loss is weighted by its pooling share
    (:meth:`~jaxhybridmodels.losses.Pooling.shares`), as in the Optax
    training step, so the fitness is the loss over the whole dataset however
    the experiments were split into buckets.

    The bound penalty evaluates at ``bound_penalty_points``, the per-leaf point
    arrays selected host-side by the caller (the output of
    :func:`jaxhybridmodels.penalties.select_penalty_points`). Evosax has no
    length-mask curriculum, so every observed cell counts.

    ``trajectory_penalty_fn`` reads the full state ``[N, T, S]`` (penalty
    accumulators included) and is folded into the fitness alongside the
    bound penalty. ``None`` keeps the eval identical to a plain
    data+bound fit.
    """

    def single_eval(flat: Array) -> Array:
        params = unflatten(flat)
        predictor = eqx.combine(params, static_predictor)

        total = jnp.asarray(0.0)
        solved = jnp.asarray(True)
        for bp, share in zip(bucket_payloads, shares, strict=True):
            full_state = simulate_bucket(predictor, bp, simulate_fn=simulate_fn, solver=solver)
            # The loss reads measured cells only, so a solve that fails after the
            # last measurement could still score finite. Any non-finite state is a
            # failure, as it is for inference.
            solved = solved & jnp.all(jnp.isfinite(full_state))
            pred_obs = observe_bucket(state_to_output, full_state, predictor, bp)
            data_share, penalty_share = split_share(share)
            total = total + data_share * loss_fn(pred_obs, bp)
            if trajectory_penalty_fn is not None and trajectory_penalty_weight != 0.0:
                penalty = trajectory_penalty_fn(full_state, bp)
                total = total + penalty_share * trajectory_penalty_weight * penalty
        if bound_penalty_weight > 0.0:
            # The search roams the latent space with nothing holding it in
            # range, and the squash keeps the physical output legal however
            # far the latent drifts, so an individual parked deep in
            # saturation looks mediocre rather than broken. Charging the
            # penalty makes the search prefer individuals with gradient
            # left, which matters if optax polishes the result later.
            #
            # Folded into the fitness because evosax ranks by one scalar
            # with no aux channel. The weight is a closed-over Python float,
            # never traced, so it stays out of the vmap.
            total = total + bound_penalty_weight * bound_penalty_fn(predictor, bound_penalty_points)
        return jnp.where(solved, total, jnp.inf)

    return single_eval


def _build_strategy(
    *,
    config: EvosaxTrainingConfig,
    flat: Array,
) -> tuple[Any, Any]:
    """Instantiate the evosax strategy and return ``(strategy, params)``.

    The strategy class comes from ``ALGORITHM_REGISTRY``. The returned
    ``params`` are the strategy's frozen hyperparameters with ``std_init``
    set to ``config.init_sigma``, or to the box's standard deviation,
    ``init_box_extent / sqrt(3)``, for a box-init population.

    The ``init_sigma`` override is a property of the CMA-ES family. A
    strategy whose ``default_params`` lacks ``std_init`` (e.g. many of
    evosax's gradient-free search strategies) cannot take the override, so
    it is refused with a message pointing at ``register_algorithm`` rather
    than letting ``dataclasses.replace`` fail opaquely.
    """
    strategy_cls = ALGORITHM_REGISTRY[config.algorithm]
    strategy = strategy_cls(population_size=config.population_size, solution=flat)
    # A box-init population is told to the strategy as its first generation,
    # so the step size must match the box's spread, not init_sigma.
    sigma = (
        config.init_box_extent / math.sqrt(3.0)
        if config.init in ("uniform_box", "lhs_box") and config.init_box_extent > 0.0
        else config.init_sigma
    )
    try:
        params = dataclasses.replace(strategy.default_params, std_init=sigma)
    except TypeError as exc:
        raise ValueError(
            f"EvosaxTrainingConfig.algorithm={config.algorithm!r} does not carry a "
            "std_init hyperparameter, so config.init_sigma cannot be applied. "
            "Register a CMA-ES-family strategy (e.g. CMA_ES, Sep_CMA_ES, SimpleES) "
            "via register_algorithm(name, cls)."
        ) from exc
    return strategy, params


def _box_population(
    *,
    flat: Array,
    config: EvosaxTrainingConfig,
    key: Array,
) -> Array:
    """Build the gen-0 population for ``"uniform_box"`` / ``"lhs_box"`` init modes.

    Both modes return ``flat[None, :] + offsets`` of shape
    ``(population_size, n_params)``. ``"uniform_box"`` draws offsets
    i.i.d. from ``Uniform(-extent, +extent)``; ``"lhs_box"`` rescales
    ``scipy.stats.qmc.LatinHypercube`` samples to the same range,
    host-side because JAX has no LHS sampler. Its seed is derived from
    ``key``, so the same root key reproduces the same sample.
    """
    n_params = int(flat.shape[0])
    extent = float(config.init_box_extent)
    if config.init == "uniform_box":
        offsets = jr.uniform(
            key,
            shape=(config.population_size, n_params),
            minval=-extent,
            maxval=extent,
        )
        return flat[None, :] + offsets
    if config.init == "lhs_box":
        # SciPy QMC takes an int seed, so derive one host-side from the key.
        seed_arr = jr.bits(key, shape=(), dtype=jnp.uint32)
        sampler = qmc.LatinHypercube(d=n_params, seed=int(seed_arr))
        sample = sampler.random(n=config.population_size)  # shape [pop, n], [0, 1]
        scaled = (sample * 2.0 - 1.0) * extent
        return flat[None, :] + jnp.asarray(scaled, dtype=flat.dtype)
    # The "current" mode is handled by the caller (CMA-ES's own ask); we should
    # never be invoked with it.
    raise ValueError(f"_box_population called with non-box init {config.init!r}")


def _solver_error(
    predictors: Any, dataset: Dataset, *, simulate_fn: Callable[..., Array], solver: SolverConfig
) -> BaseException | None:
    """The error a solve of ``predictors`` raises with the user's own solver, if any.

    The population solves with ``throw`` off, so a failure shows only as a
    non-finite fitness. Re-solving one candidate with ``throw`` on recovers
    diffrax's message, such as an exhausted step budget, which
    ``failure_details`` turns into advice. ``None`` when it solves, so the
    non-finite value came from the loss or the penalty instead.
    """
    solve = eqx.filter_jit(simulate_bucket)
    try:
        for bp in dataset.bucket_payloads:
            jax.block_until_ready(solve(predictors, bp, simulate_fn=simulate_fn, solver=solver))  # type: ignore[no-untyped-call]
    except FIT_FAILURES as exc:
        return exc
    return None


def _rank_failures_last(fitness: Array, finite: Array) -> Array:
    """``fitness`` with each non-finite entry set just above the worst finite one.

    CMA-ES ranks by fitness, so a failed candidate then counts as the worst
    in its generation without an inf or NaN reaching the strategy's update.
    At least one entry must be finite.
    """
    worst = jnp.max(jnp.where(finite, fitness, -jnp.inf))
    return jnp.where(finite, fitness, worst + jnp.abs(worst) + 1.0)


def _select_ui(ui: EvosaxUI | None, verbose: bool, log_every: int) -> EvosaxUI:
    """Pick the concrete UI. An explicit ``ui`` always wins, and otherwise
    ``verbose`` shows ``RichEvosaxUI``, or plain lines if nothing can redraw,
    and otherwise ``SilentUI``. The config's ``log_every`` throttles the Rich
    UI's recent-generation table."""
    if ui is not None:
        return ui
    if not verbose:
        return SilentUI()
    if live_display_available():
        return RichEvosaxUI(log_every=log_every)
    return PlainEvosaxUI()


@dataclass
class _EvosaxRun:
    """What one :func:`_train_with_evosax` run produced, generation by generation.

    ``loss`` is the best-so-far fitness after each generation (monotone).
    ``failed`` counts the candidates whose fitness was non-finite in each
    generation. ``validation`` holds the validation score of each generation's best
    individual and is empty without a validation set. ``best_step`` indexes
    both at the returned predictors. ``failure`` says why the run ended early
    on a solver error or a non-finite fitness, and is ``None`` otherwise.
    ``selected_loss`` and ``selected_validation`` are the training fitness and
    validation score of the candidate validation chose, which may be the
    starting point, and ``None`` without validation.
    """

    predictors: Any
    loss: list[float]
    failed: list[int]
    validation: list[float]
    best_step: int
    failure: str | None = None
    selected_loss: float | None = None
    selected_validation: float | None = None


def train_with_evosax(
    model: HybridModel,
    data: Data,
    config: EvosaxTrainingConfig,
    *,
    key: Array,
    objective: Objective | None = None,
    freeze: Sequence[FreezeSpec] | FreezeSpec | None = None,
    trainable: Any = None,
    ui: EvosaxUI | None = None,
    verbose: bool = True,
    validation: Data | None = None,
) -> FitResult:
    """Train ``model``'s predictors with an evolutionary strategy; ``fit`` for an Evosax config.

    Runs ``config.generations`` generations over a population of
    ``config.population_size`` candidates, taking no gradient. See the
    module docstring for the JIT boundary and the initial-population modes.
    Every keyword means what it does for :meth:`HybridModel.fit
    <jaxhybridmodels.HybridModel.fit>`, and ``data`` and ``validation`` may
    be a ``Dataset`` or a list of experiments.

    Each individual's fitness is the pooled data loss plus any
    trajectory penalty plus ``objective.bound_penalty_weight`` times the bound
    penalty, since evosax ranks by one scalar.

    A candidate whose solve fails ranks last instead of failing the
    generation, and ``history.failed_candidates`` counts them; see the
    module docstring.

    ``history.loss`` is each generation's best fitness, so like the Optax
    per-step loss it can go up as well as down; ``min`` over it gives the
    best so far. Without ``validation`` the returned model is rebuilt from
    the lowest-loss candidate seen in any generation, the warm-up
    evaluation of the input included, and ``measured_loss`` is its
    fitness. With it, each generation's best is scored on the validation
    set and the returned model is the one that scored lowest there.
    """
    if not isinstance(config, EvosaxTrainingConfig):
        raise TypeError(
            f"train_with_evosax takes an EvosaxTrainingConfig; got {type(config).__name__}"
        )
    dataset, validation_set, mask = model._prepare_fit(
        data, key=key, validation=validation, freeze=freeze, trainable=trainable, caller="fit"
    )
    try:
        run = _train_with_evosax(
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
        # The warm-up evaluates copies of the starting values, so they can be re-solved.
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
    return FitResult(
        model=model.with_predictors(run.predictors),
        history=FitHistory(
            loss=tuple(run.loss),
            validation_loss=tuple(run.validation),
            failed_candidates=tuple(run.failed),
        ),
        best_step=run.best_step,
        stop_reason="budget_exhausted" if run.failure is None else "diverged",
        measured_loss=run.selected_loss,
        measured_validation=run.selected_validation,
    )


def _train_with_evosax(
    predictors: Any,
    dataset: Dataset,
    config: EvosaxTrainingConfig,
    *,
    objective: Objective | None = None,
    simulate_fn: Callable[..., Array],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    trainable: Any = None,
    key: Array,
    ui: EvosaxUI | None = None,
    verbose: bool = True,
    validation: Dataset | None = None,
) -> _EvosaxRun:
    """Train loose predictors and return the per-generation record.

    The engine behind :func:`train_with_evosax`, on the pieces of a model
    rather than the model, after its checks have run.
    """
    objective = Objective() if objective is None else objective
    if trainable is None:
        trainable = trainable_mask(predictors)

    bucket_payloads = dataset.bucket_payloads
    if not bucket_payloads:
        raise ValueError("train_with_evosax: dataset has no bucket payloads")

    params_pytree, static_predictors = eqx.partition(predictors, trainable)
    flat0, unflatten = jfu.ravel_pytree(params_pytree)
    if flat0.size == 0:
        raise ValueError(
            "train_with_evosax: trainable mask selected zero parameters; "
            "evosax requires at least one trainable scalar."
        )

    # Resolved before the dashboard opens, so a bad channel name or penalty
    # path raises without leaving a Rich Live display on the terminal.
    resolved = resolve_objective(
        objective, predictors, dataset, penalty_on=objective.bound_penalty_weight > 0.0
    )
    loss_fn = resolved.loss_fn

    select_score: Callable[[Any], float] | None = None
    if validation is not None:
        score_bucket = build_score_bucket(
            simulate_fn=simulate_fn,
            state_to_output=state_to_output,
            solver=solver,
            loss_fn=loss_fn,
            trajectory_penalty_fn=objective.trajectory_penalty_fn,
            trajectory_penalty_weight=objective.trajectory_penalty_weight,
        )
        select_score = build_dataset_score(
            score_bucket,
            validation,
            pooling=resolved.pooling,
            output_channel_names=dataset.output_channel_names,
        )

    # One failed solve must not raise for the whole vmapped population, so
    # failures come back as non-finite fitness and are ranked last below.
    population_solver = dataclasses.replace(solver, throw=False)

    ui_ = _select_ui(ui, verbose, config.log_every)
    ui_.on_run_start(
        total_steps=int(config.generations), population_size=int(config.population_size)
    )
    with close_run_on_error(ui_):
        single_eval = _build_single_eval(
            static_predictor=static_predictors,
            unflatten=unflatten,
            bucket_payloads=bucket_payloads,
            shares=resolved.pooling.shares(bucket_payloads),
            simulate_fn=simulate_fn,
            state_to_output=state_to_output,
            solver=population_solver,
            loss_fn=loss_fn,
            bound_penalty_fn=objective.resolved_bound_penalty_fn,
            bound_penalty_points=select_penalty_points(resolved.sources, resolved.extras, 1.0),
            bound_penalty_weight=float(objective.bound_penalty_weight),
            trajectory_penalty_fn=objective.trajectory_penalty_fn,
            trajectory_penalty_weight=objective.trajectory_penalty_weight,
        )
        population_eval = eqx.filter_jit(
            lambda population: map_rows(single_eval, (population,), config.population_batch_size)
        )

        # ``population_eval`` is one fused vmap+jit callable across all buckets,
        # so there is no per-bucket compile span to emit as the Optax loop does.
        # One synthetic span over a "union" shape keeps the UI contract
        # symmetric and the Rich progress bars rendering.
        union_shape = (int(config.population_size), int(flat0.shape[0]))
        ui_.on_compile_start(bucket_idx=0, bucket_shape=union_shape)
        warm_pop = jnp.broadcast_to(flat0[None, :], (config.population_size, flat0.shape[0]))
        warm_fitness = population_eval(warm_pop)
        jax.block_until_ready(warm_fitness)  # type: ignore[no-untyped-call]

        def rebuild(flat: Array) -> Any:
            return eqx.combine(unflatten(flat), static_predictors)

        def failed_solve(flat: Array, message: str) -> BaseException:
            found = _solver_error(rebuild(flat), dataset, simulate_fn=simulate_fn, solver=solver)
            return FloatingPointError(message) if found is None else found

        if not bool(jnp.all(jnp.isfinite(warm_fitness))):
            raise failed_solve(flat0, "non-finite fitness in the initial population")
        ui_.on_compile_done(bucket_idx=0)

        strategy, strat_params = _build_strategy(config=config, flat=flat0)
        init_key = fold(key, "evosax_init")
        state = strategy.init(init_key, flat0, strat_params)

        # Best-ever bookkeeping starts from the warm-up evaluation, so an
        # unlucky initial population cannot replace a perfectly good seed.
        best_idx = int(jnp.argmin(warm_fitness))
        best_loss = float(warm_fitness[best_idx])
        best_flat = jnp.asarray(warm_pop[best_idx])
        best_step = 0
        # With a validation set, selection follows the validation score of each
        # generation's best individual instead of the training fitness. The
        # warm-up best is scored too, so here also a short or wide search
        # cannot replace a good seed with a worse one.
        best_selection = math.inf
        selected_flat = best_flat
        selected_loss = best_loss
        if select_score is not None:
            try:
                best_selection = select_score(rebuild(best_flat))
            except (*FIT_FAILURES, FloatingPointError):
                # A start that does not validate is simply not a candidate.
                best_selection = math.inf

        history: list[float] = []
        failed: list[int] = []
        warned = False
        selection: list[float] = []
        failure: str | None = None

        for gen in range(int(config.generations)):
            ask_key = fold(key, f"evosax_ask_{gen}")
            if gen == 0 and config.init in ("uniform_box", "lhs_box"):
                # Inject the box-init population directly, skipping CMA-ES's
                # first ``ask``. ``tell`` still consumes it below, so mean and
                # covariance update from the prescribed sample.
                population = _box_population(
                    flat=flat0, config=config, key=fold(key, "evosax_box_init")
                )
            else:
                population, state = strategy.ask(ask_key, state, strat_params)

            try:
                fitness = population_eval(population)
                finite = jnp.isfinite(fitness)
                n_failed = int(fitness.shape[0] - jnp.sum(finite))
                if n_failed == fitness.shape[0]:
                    raise failed_solve(
                        population[0],
                        f"every candidate in generation {gen} has a non-finite fitness",
                    )
                if n_failed:
                    fitness = _rank_failures_last(fitness, finite)
                gen_best_idx = int(jnp.argmin(fitness))
                gen_flat = jnp.asarray(population[gen_best_idx])
                score = None
                if select_score is not None:
                    try:
                        score = select_score(rebuild(gen_flat))
                    except FIT_FAILURES:
                        # Only the validation solve failed; the search goes on,
                        # and this generation's best cannot be selected.
                        score = math.inf
            except FIT_FAILURES as exc:
                # Nothing finished, so there is nothing to hand back.
                if not history:
                    raise
                # A generation fails as a whole, so no one candidate can be re-solved.
                details = failure_details(
                    exc, None, dataset=dataset, simulate_fn=simulate_fn, solver=solver
                )
                failure = f"{failure_summary(exc)} {details}".strip()
                break
            tell_key = fold(key, f"evosax_tell_{gen}")
            state, _metrics = strategy.tell(tell_key, population, fitness, state, strat_params)

            gen_best_loss = float(fitness[gen_best_idx])
            gen_mean_loss = float(jnp.mean(fitness, where=finite))
            if n_failed and not warned:
                warned = True
                ui_.on_message(
                    level="warning",
                    text=(
                        f"{n_failed} of {fitness.shape[0]} candidates in generation {gen} "
                        "failed to solve and rank last. history.failed_candidates counts "
                        "them for every generation."
                    ),
                )
            failed.append(n_failed)
            if gen_best_loss < best_loss:
                best_loss = gen_best_loss
                best_flat = jnp.asarray(population[gen_best_idx])
                if select_score is None:
                    best_step = gen

            if score is not None:
                selection.append(score)
                if score < best_selection:
                    best_selection = score
                    selected_flat = gen_flat
                    # Its own training fitness, which history also records.
                    selected_loss = gen_best_loss
                    best_step = gen

            history.append(gen_best_loss)
            ui_.on_generation_end(
                gen_idx=gen,
                best_loss=gen_best_loss,
                mean_loss=gen_mean_loss,
            )

        if failure is not None:
            text = (
                f"fit failed at generation {len(history)} and returned the best parameters "
                f"so far (stop_reason='diverged'): {failure}"
            )
            ui_.on_message(level="error", text=text)
            warnings.warn(text, RuntimeWarning, stacklevel=2)

        final_flat = best_flat if select_score is None else selected_flat
        ui_.on_run_end(returned_loss=best_loss if select_score is None else best_selection)
        return _EvosaxRun(
            predictors=rebuild(final_flat),
            loss=history,
            failed=failed,
            validation=selection,
            best_step=best_step,
            failure=failure,
            # Without validation the returned candidate may be the warm-up's,
            # which no history entry records, so its fitness is reported here.
            selected_loss=best_loss if select_score is None else selected_loss,
            selected_validation=None if select_score is None else best_selection,
        )
