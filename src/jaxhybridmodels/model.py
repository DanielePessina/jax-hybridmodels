"""``HybridModel``: the predictors, simulator, observation map and solver held together.

The model binds the four pieces once. ``fit``, ``fit_ensemble``,
``predict`` and ``simulate`` take data keyed by experiment and return
results keyed by experiment ID and channel name (:mod:`jaxhybridmodels.results`).
``fit`` dispatches to :func:`~jaxhybridmodels.training.train_with_optax`
or :func:`~jaxhybridmodels.training.train_with_evosax`, which take the
model and the same keywords.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.core import Tracer
from jaxtyping import Array

from jaxhybridmodels._hooks import InitialStateSimulation, observe
from jaxhybridmodels._state import (
    StateLayout,
    StructuredField,
    StructuredReader,
    StructuredSimulation,
    StructuredStart,
    float_leaves,
    is_structured,
    structured,
)
from jaxhybridmodels.data import (
    BucketPayload,
    Data,
    Dataset,
    Experiment,
    Signal,
    _per_experiment_arrays,
    make_dataset,
    signal_jumps,
)
from jaxhybridmodels.objective import Objective
from jaxhybridmodels.prediction import _check_grid_args, _note_user_code, _predict
from jaxhybridmodels.predictors import Constant, Parameter
from jaxhybridmodels.results import ExperimentPrediction, FitResult, PredictionResult
from jaxhybridmodels.rng import check_key
from jaxhybridmodels.solver import SolverConfig, map_rows, simulation_state
from jaxhybridmodels.trainable import (
    FreezeSpec,
    _path_to_dotted,
    count_trainable_params,
    freeze_mask,
    trainable_mask,
)
from jaxhybridmodels.training.evosax import EvosaxTrainingConfig, train_with_evosax
from jaxhybridmodels.training.optax import OptaxTrainingConfig, _fit_ensemble, train_with_optax


def _is_value(node: Any) -> bool:
    return isinstance(node, Parameter | Constant)


@eqx.filter_jit
def _sweep(
    predictors: tuple[list[Any], Any],
    predictor_rows: dict[int, Array],
    covariate_rows: dict[str, Array],
    covariates: dict[str, Any],
    grid: Array,
    y0: Array,
    *,
    skip: int,
    simulate_fn: Callable[..., Any],
    state_to_output: Callable[..., Array],
    solver: SolverConfig,
    batch_size: int | None,
) -> Array:
    """One solve per row. ``predictors`` comes flattened, with values and not latents replaced."""
    leaves, structure = predictors

    def one(rows: tuple[dict[int, Array], dict[str, Array]]) -> Array:
        own, conditions = rows
        # A Constant reads the same as a Parameter, and holds a value on its bound.
        swapped = [Constant(own[i]) if i in own else leaf for i, leaf in enumerate(leaves)]
        tree = jtu.tree_unflatten(structure, swapped)
        cov = {**covariates, **conditions}
        state = simulation_state(simulate_fn(tree, grid, cov, y0, solver))[skip:]
        output = observe(state_to_output, state, predictors=tree, covariates=cov, ts=grid[skip:])
        return jnp.where(jnp.isfinite(output), output, jnp.nan)

    return map_rows(one, ((predictor_rows, covariate_rows),), batch_size)


@dataclass(frozen=True)
class _VectorFieldSimulation:
    """The ``simulate_fn`` that :meth:`HybridModel.from_vector_field` builds.

    Frozen, so two models built from the same vector field compare equal
    here and share compiled kernels. ``predictors`` and ``covariates`` go
    through the solve's ``args`` rather than a closure, which keeps
    ``BacksolveAdjoint`` able to differentiate with respect to them.
    """

    vector_field: Callable[..., Any]

    def _term(self, t: Any, y: Any, args: tuple[Any, Any]) -> Any:
        predictors, covariates = args
        return self.vector_field(t, y, predictors, covariates)

    def __call__(
        self, predictors: Any, ts: Array, covariates: Any, y0: Array, solver: SolverConfig
    ) -> diffrax.Solution:
        return solver.diffeqsolve(
            diffrax.ODETerm(self._term),
            ts,
            y0,
            args=(predictors, covariates),
            jump_ts=signal_jumps(covariates),
        )


class HybridModel(eqx.Module):
    """The four pieces of a hybrid model, bound together.

    An ``eqx.Module``: ``predictors`` is its only array subtree, and the
    other fields are static. Equinox tools work on it directly, for example
    ``eqx.tree_at(lambda m: m.predictors["rate"], model, new_rate)`` to swap
    one predictor, or ``eqx.filter_vmap`` over a function that builds models
    from different keys. Fitting returns a new model; the original is
    unchanged.

    Parameters
    ----------
    predictors
        Any predictor pytree, usually a dict of ``Parameter``, ``Constant``
        and ``BoundedPredictor`` leaves.
    simulate_fn
        Pure ``(predictors, ts, covariates, y0, solver)``, returning the
        ``[T, S]`` state at ``ts`` or the ``diffrax.Solution`` that holds it.
        :meth:`from_vector_field` writes one from a vector field.
    state_to_output
        Pure ``state_to_output(state) -> outputs``, ``[T, S] -> [T, D]``. It
        may also declare any of ``predictors``, ``covariates`` and ``ts`` by
        name, and then receives them as keywords, so a sensor model can be
        learned or depend on the conditions.
    output_channel_names
        Names of the ``D`` output columns, in order. Must match the
        ``output_channel_names`` of every dataset passed in.
    solver
        Integration settings, default ``SolverConfig()``.
    initial_state_fn
        Optional pure ``(y0, predictors, covariates) -> y0``. It replaces the
        data's ``y0`` at the start of every experiment, so an unmeasured
        initial state can be a ``Parameter`` or a network of the conditions.
        Must return the full state, in ``y0``'s shape. Use this and not
        ``simulate_fn``, which multiple shooting also calls from the middle
        of a trajectory.
    state_like
        Optional example of the state as a pytree, such as
        ``{"biomass": 0.0, "moments": jnp.zeros(4)}``. Only its structure and
        shapes matter. Every function above then takes and returns the state in
        that form, with leading ``[T]`` axes on a trajectory's leaves, and so does
        ``Objective.trajectory_penalty_fn`` with ``[N, T]``. Each experiment's
        ``y0`` must have the same structure. Without it a state is one ``[S]``
        vector. A tuple ``SolverConfig.atol`` still has one entry per number in
        the state, in JAX's leaf order, which sorts dict keys; it works with
        :meth:`from_vector_field`.
    """

    predictors: Any
    simulate_fn: Callable[..., Any] = eqx.field(static=True)
    state_to_output: Callable[..., Array] = eqx.field(static=True)
    output_channel_names: tuple[str, ...] = eqx.field(static=True)
    solver: SolverConfig = eqx.field(static=True)
    _layout: StateLayout | None = eqx.field(static=True, default=None)

    def __init__(
        self,
        *,
        predictors: Any,
        simulate_fn: Callable[..., Any],
        state_to_output: Callable[..., Array],
        output_channel_names: Sequence[str],
        solver: SolverConfig | None = None,
        initial_state_fn: Callable[..., Any] | None = None,
        state_like: Any = None,
    ) -> None:
        if isinstance(output_channel_names, str):
            raise TypeError(
                "output_channel_names must be a sequence of names, e.g. ('conc',), not a string"
            )
        names = tuple(output_channel_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("output_channel_names must be nonempty and unique")
        if not callable(simulate_fn) or not callable(state_to_output):
            raise TypeError("simulate_fn and state_to_output must be callables")
        if state_like is not None and not is_structured(state_like):
            raise TypeError(
                "state_like must be a pytree of named parts, such as a dict; leave it out "
                "for a state that is one vector"
            )
        layout = None if state_like is None else StateLayout.of(state_like)
        # A vector field's solve is already flat, inside and out.
        if not isinstance(simulate_fn, _VectorFieldSimulation | InitialStateSimulation):
            simulate_fn = structured(StructuredSimulation, simulate_fn, layout)
        state_to_output = structured(StructuredReader, state_to_output, layout)
        if initial_state_fn is not None:
            if not callable(initial_state_fn):
                raise TypeError("initial_state_fn must be callable")
            initial_state_fn = structured(StructuredStart, initial_state_fn, layout)
            simulate_fn = InitialStateSimulation(simulate_fn, initial_state_fn)
        self.predictors = predictors
        self.simulate_fn = simulate_fn
        self.state_to_output = state_to_output
        self.output_channel_names = names
        self.solver = SolverConfig() if solver is None else solver
        self._layout = layout

    @classmethod
    def from_vector_field(
        cls,
        *,
        vector_field: Callable[..., Any],
        predictors: Any,
        state_to_output: Callable[..., Array],
        output_channel_names: Sequence[str],
        solver: SolverConfig | None = None,
        initial_state_fn: Callable[..., Any] | None = None,
        state_like: Any = None,
    ) -> HybridModel:
        """Build a model whose ``simulate_fn`` is one ODE solve of ``vector_field``.

        ``vector_field(t, y, predictors, covariates) -> dy/dt`` is the whole
        of the physics. The solve uses :meth:`SolverConfig.diffeqsolve` and
        saves at the requested times, ending a step wherever a
        :class:`~jaxhybridmodels.Signal` among the covariates jumps or bends.
        Write ``simulate_fn`` yourself for anything else: events,
        a per-experiment ``dt0``, several solves.
        """
        if state_like is not None and is_structured(state_like):
            layout = StateLayout.of(state_like)
            vector_field = structured(StructuredField, vector_field, layout)
        return cls(
            predictors=predictors,
            simulate_fn=_VectorFieldSimulation(vector_field),
            state_to_output=state_to_output,
            output_channel_names=output_channel_names,
            solver=solver,
            initial_state_fn=initial_state_fn,
            state_like=state_like,
        )

    def with_predictors(self, predictors: Any) -> HybridModel:
        """This model with its predictors replaced, for the end of a custom loop.

        ``predictors`` must have the same structure as ``self.predictors``.
        Everything else about the model stays the same.
        """
        return eqx.tree_at(lambda m: m.predictors, self, predictors)

    def _dataset(self, data: Data, caller: str) -> Dataset:
        """``data`` as a ``Dataset`` with this model's channels.

        A sequence of experiments goes through ``make_dataset`` with the
        model's ``output_channel_names``.
        """
        if isinstance(data, Experiment):
            raise TypeError(
                f"{caller}: pass a Dataset or a list of experiments, not one Experiment"
            )
        if not isinstance(data, Dataset):
            data = make_dataset(list(data), output_channel_names=self.output_channel_names)
        if data.output_channel_names != self.output_channel_names:
            raise ValueError(
                f"{caller}: dataset channels {data.output_channel_names} do not match the "
                f"model's {self.output_channel_names}"
            )
        if not data.bucket_payloads:
            raise ValueError(f"{caller}: dataset has no experiments")
        if data.experiments:
            # make_dataset checked that every experiment has the first one's structure.
            self._flat_state(data.experiments[0].y0, f"{caller}: the experiments' y0")
        return data

    def _flat_state(self, state: Any, what: str) -> Any:
        """``state`` as one vector, if it has the form this model's functions take."""
        if self._layout is None:
            if is_structured(state):
                raise ValueError(
                    f"{what} is a pytree with parts {StateLayout.of(state)}, but the model "
                    "takes one vector; pass state_like= to HybridModel"
                )
            return state
        if not is_structured(state):
            raise ValueError(
                f"{what} is one array, but the model has a state_like with parts "
                f"{self._layout}; give y0 the same parts"
            )
        return self._layout.ravel(float_leaves(state), what=what)

    def _own_objective(self, objective: Objective | None) -> Objective | None:
        """``objective`` with a trajectory penalty that reads the state as the model writes it."""
        if objective is None or objective.trajectory_penalty_fn is None or self._layout is None:
            return objective
        penalty = structured(StructuredReader, objective.trajectory_penalty_fn, self._layout)
        return replace(objective, trajectory_penalty_fn=penalty)

    def _check_shapes(self, bp: BucketPayload, caller: str) -> None:
        """Check ``simulate_fn`` and ``state_to_output`` shapes on one bucket row.

        Traced abstractly with ``eval_shape``, so nothing is integrated and
        nothing is compiled. Raises naming the function at fault, its
        actual shape, and the expected one.
        """
        ts = bp.ts[0]
        covariates = jax.tree.map(lambda value: value[0], bp.covariates)
        y0 = bp.y0[0]

        def state_of(predictors: Any) -> Array:
            return simulation_state(self.simulate_fn(predictors, ts, covariates, y0, self.solver))

        with _note_user_code(caller, self.predictors, covariates, y0.shape):
            state = eqx.filter_eval_shape(state_of, self.predictors)
            self._check_state_shape(state.shape, ts.shape[0], caller)
            output = eqx.filter_eval_shape(
                lambda predictors, state: observe(
                    self.state_to_output,
                    state,
                    predictors=predictors,
                    covariates=covariates,
                    ts=ts,
                ),
                self.predictors,
                state,
            )
            self._check_output_shape(output.shape, state.shape, caller)

    def _check_state_shape(self, shape: tuple[int, ...], n_times: int, caller: str) -> None:
        if len(shape) != 2 or shape[0] != n_times:
            raise ValueError(
                f"{caller}: simulate_fn returned state of shape {shape}; expected [T, S] with "
                f"T = {n_times}, one row per requested time"
            )

    def _check_output_shape(
        self, shape: tuple[int, ...], state_shape: tuple[int, ...], caller: str
    ) -> None:
        expected = (state_shape[0], len(self.output_channel_names))
        if tuple(shape) != expected:
            raise ValueError(
                f"{caller}: state_to_output returned shape {tuple(shape)} for a state of shape "
                f"{tuple(state_shape)}; expected [T, D] = {expected}, one column per name in "
                f"output_channel_names {self.output_channel_names}"
            )

    def _prepare_fit(
        self,
        data: Data,
        *,
        key: Any,
        validation: Data | None,
        freeze: Sequence[FreezeSpec] | FreezeSpec | None,
        trainable: Any,
        caller: str,
    ) -> tuple[Dataset, Dataset | None, Any]:
        """Everything the trainers check before compiling: key, data, mask and shapes.

        Returns the training ``Dataset``, the validation one (or None) and
        the trainable mask built from ``freeze`` or ``trainable``.
        """
        check_key(key, caller)
        dataset = self._dataset(data, caller)
        validation_set = None if validation is None else self._dataset(validation, "validation")
        if freeze is not None and trainable is not None:
            raise ValueError(
                "Pass freeze= or trainable=, not both; build the mask with "
                "jaxhybridmodels.trainable.freeze_mask(predictors, freeze, mask=...) "
                "to combine them"
            )
        if freeze is not None:
            mask = freeze_mask(self.predictors, freeze)
        elif trainable is not None:
            mask = trainable
        else:
            mask = trainable_mask(self.predictors)
        if count_trainable_params(self.predictors, mask=mask) == 0:
            raise ValueError("Model has no trainable parameters")
        self._check_shapes(dataset.bucket_payloads[0], caller)
        return dataset, validation_set, mask

    def named_values(self) -> dict[str, Any]:
        """Every ``Parameter`` and ``Constant`` in physical units, by dotted path.

        A scalar comes back as a Python number and anything larger as it is
        stored. Networks are left out, and ``summary`` shows bounds and which
        values sit near them.

        Examples
        --------
        ::

            result.model.named_values()
            # {"omega": 0.9997, "damping": 0.1}
        """
        leaves, _ = jtu.tree_flatten_with_path(
            self.predictors, is_leaf=lambda node: isinstance(node, Parameter | Constant)
        )
        values: dict[str, Any] = {}
        for path, leaf in leaves:
            if isinstance(leaf, Parameter | Constant):
                value = leaf.value
                values[_path_to_dotted(path)] = (
                    value.item() if isinstance(value, jax.Array) and value.ndim == 0 else value
                )
        return values

    def fit(
        self,
        data: Data,
        config: OptaxTrainingConfig | EvosaxTrainingConfig,
        *,
        key: Array,
        objective: Objective | None = None,
        freeze: Sequence[FreezeSpec] | FreezeSpec | None = None,
        trainable: Any = None,
        ui: Any = None,
        verbose: bool = True,
        validation: Data | None = None,
    ) -> FitResult:
        """Train the predictors and return a new model with the result.

        ``config`` says how to search: Optax for gradient training, Evosax
        for an evolutionary search. ``objective`` says what is minimised;
        ``None`` means ``Objective()``, plain MSE with no penalty.

        ``freeze`` holds fixed, on top of the default
        :func:`~jaxhybridmodels.trainable.trainable_mask`, whatever its
        entries match: dotted paths (``"rate"``, ``"rate.inner"``),
        predictor classes (``hm.MLPPredictor``), or predicates
        ``(module) -> bool``. ``trainable`` is an explicit mask for full
        control; pass one or the other.

        ``verbose`` shows a live display of the run, and ``False`` runs
        quietly. ``ui`` is a display of your own and overrides ``verbose``.

        With ``validation``, the validation loss replaces the training loss
        for choosing the returned step (Optax) or generation (Evosax), and
        for ``patience_steps``. It costs one extra forward pass over the
        validation set per step or generation. The validation score is
        always single shooting at the full horizon, so Optax picks the best
        step across all phases: the returned model can come from an earlier
        horizon or from a segmented phase.

        ``data`` and ``validation`` may be a ``Dataset`` or a sequence of
        experiments. ``simulate_fn`` and ``state_to_output`` shapes are
        checked once on the first experiment before anything compiles.

        A solver error or a non-finite loss partway through ends the run: it
        warns and returns the best parameters so far, with ``stop_reason``
        ``"diverged"``. If the first step fails there is nothing to return, so
        it raises.

        Same as ``train_with_optax(model, ...)`` or
        ``train_with_evosax(model, ...)`` in :mod:`jaxhybridmodels.training`,
        picked by the type of ``config``.
        """
        kwargs: dict[str, Any] = dict(
            key=key,
            objective=objective,
            freeze=freeze,
            trainable=trainable,
            ui=ui,
            verbose=verbose,
            validation=validation,
        )
        if isinstance(config, EvosaxTrainingConfig):
            return train_with_evosax(self, data, config, **kwargs)
        if isinstance(config, OptaxTrainingConfig):
            return train_with_optax(self, data, config, **kwargs)
        raise TypeError(
            "config must be an OptaxTrainingConfig or an EvosaxTrainingConfig; "
            f"got {type(config).__name__}"
        )

    def fit_ensemble(
        self,
        data: Data,
        config: OptaxTrainingConfig,
        *,
        key: Array,
        n_members: int,
        n_seeds: int | None = None,
        bootstrap: bool = False,
        seeds_per_member: int = 1,
        objective: Objective | None = None,
        freeze: Sequence[FreezeSpec] | FreezeSpec | None = None,
        trainable: Any = None,
        ui: Any = None,
        verbose: bool = True,
        validation: Data | None = None,
    ) -> list[FitResult]:
        """Train an ensemble of up to ``n_members`` models, best first.

        Every member starts from a fresh initialisation of the predictors
        drawn from ``key``, redrawn as restarts redraw them: a
        ``Parameter`` without two finite bounds keeps its starting value in
        every member. A candidate seed is trained briefly
        (``config.restart_steps`` steps, with the first phase's optimiser,
        ``loss_horizon`` and learning rate unless ``config.restart_lr`` is
        set) and scored, as a restart is, then the chosen seeds get the full
        phase schedule. Each member's ``history.restart_scores`` holds the
        scores of the seeds it was chosen from, when there was a choice.

        Seed ensemble (``bootstrap=False``)
            Score ``n_seeds`` seeds on all of ``data`` and fully train the
            best ``n_members``. ``n_seeds`` defaults to ``n_members``, which
            trains every seed.
        Bootstrap ensemble (``bootstrap=True``)
            Draw ``n_members`` resamples of the experiments with replacement
            (:func:`~jaxhybridmodels.make_bootstrap_dataset`) and train one
            member on each: the best of ``seeds_per_member`` seeds scored on
            that resample. The default, 1, is one fresh seed per resample.

        ``n_seeds`` belongs to the seed ensemble and ``seeds_per_member`` to
        the bootstrap one; setting the other mode's keyword raises.
        ``config.restarts`` is not used: the seed counts take its
        place. ``objective``, ``freeze``, ``trainable`` and ``ui`` are as
        for :meth:`fit`; each member is its own UI run. The result is sorted
        by each member's final loss, the loss at its returned parameters
        when ``config.restore_best`` is set.

        With ``validation``, each member picks its returned step and runs
        ``patience_steps`` on the validation loss, as in :meth:`fit`, and members are
        sorted by that loss. Seeds are still scored on the training data.

        A seed whose warm-up or first step fails is dropped, so fewer than
        ``n_members`` may come back; if every seed fails it raises
        ``RuntimeError``. A member that fails later comes back with
        ``stop_reason`` ``"diverged"``. Optax only. The list goes straight
        into :func:`~jaxhybridmodels.predict_ensemble`.
        """
        if not isinstance(config, OptaxTrainingConfig):
            raise TypeError(
                "fit_ensemble trains with Optax only; pass an OptaxTrainingConfig, "
                f"got {type(config).__name__}"
            )
        return _fit_ensemble(
            self,
            data,
            config,
            key=key,
            n_members=n_members,
            n_seeds=n_seeds,
            bootstrap=bootstrap,
            seeds_per_member=seeds_per_member,
            objective=objective,
            freeze=freeze,
            trainable=trainable,
            ui=ui,
            verbose=verbose,
            validation=validation,
        )

    def predict(
        self,
        data: Data,
        *,
        ts: Any = None,
        n_points: int | None = None,
    ) -> PredictionResult:
        """Predict every experiment, keyed by experiment ID.

        By default each experiment is predicted on its measured time grid
        (``t0`` included when set), with its observations alongside, ready
        for ``compute_metrics``. ``n_points`` instead gives each experiment
        an even grid of that many points over its own time span, from its
        ``t0`` (or first observation) to its last observation, for smooth
        plots. ``ts`` gives one explicit grid for every experiment; it must
        not start before any experiment's start. Off the measured grid,
        ``observed`` and ``mask`` are empty. Each experiment
        still integrates from its own start, so ``y0`` stays in place.

        ``data`` may be a ``Dataset`` from ``make_dataset`` or a sequence of
        experiments.
        """
        dataset = self._dataset(data, "predict")
        grid = _check_grid_args(ts, n_points, "predict")
        return _predict(self, dataset, ts=grid, n_points=n_points, caller="predict")

    def _conditions(
        self,
        caller: str,
        experiment: Experiment | None,
        *,
        ts: Any,
        n_points: int | None,
        y0: Any,
        covariates: Mapping[str, Any] | None,
        t0: float | None,
    ) -> tuple[Array, Array, dict[str, Any], Array]:
        """Check one set of conditions: requested times, times to solve on, covariates and y0.

        The times to solve on have one more entry in front when ``t0`` comes
        before the first requested time.
        """
        _check_grid_args(ts, n_points, caller)
        if n_points is not None and experiment is None:
            raise ValueError(
                f"{caller}: n_points= needs experiment= for its time span; pass ts= instead"
            )
        if experiment is not None:
            if y0 is not None or covariates is not None or t0 is not None:
                raise ValueError(
                    f"{caller}: experiment= supplies y0, covariates and t0; do not pass them too"
                )
            # The model's own channels, as predict and make_dataset use, so y0
            # sits at the same time on every path.
            absent = [name for name in self.output_channel_names if name not in experiment.channels]
            if absent:
                raise ValueError(
                    f"{caller}: experiment {experiment.exp_id!r} has no channel {absent}; it "
                    f"needs every channel the model outputs, {list(self.output_channel_names)}"
                )
            measured = _per_experiment_arrays(experiment, self.output_channel_names).ts
            if ts is None:
                ts = measured
            # y0 belongs to the experiment's own start: t0 when set, else its
            # first observation time. The measured axis already holds t0, in
            # the axis's own precision, so a float32 rounding of t0 cannot put
            # the start after the first time. Pin it so a caller's ts cannot
            # move it.
            start_time = float(measured[0])
            if n_points is not None:
                ts = jnp.linspace(start_time, measured[-1], n_points, dtype=measured.dtype)
            y0, covariates, t0 = experiment.y0, experiment.covariates, start_time
        if ts is None or y0 is None:
            raise ValueError(f"{caller}: pass experiment=, or both ts= and y0=")

        times = jnp.asarray(ts, dtype=jnp.result_type(jnp.asarray(ts).dtype, float))
        values = np.asarray(times)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(
                f"{caller}: ts must be a nonempty finite rank-1 array; got {values.shape}"
            )
        if np.any(np.diff(values) <= 0):
            raise ValueError(f"{caller}: ts must be strictly increasing")
        start = float(values[0]) if t0 is None else float(t0)
        if not math.isfinite(start) or start > float(values[0]):
            raise ValueError(
                f"{caller}: t0 must be finite and at or before the first requested time"
            )
        y0 = self._flat_state(y0, f"{caller}: y0")
        initial = jnp.asarray(y0, dtype=jnp.result_type(jnp.asarray(y0).dtype, float))
        if initial.ndim != 1 or not bool(jnp.all(jnp.isfinite(initial))):
            raise ValueError(
                f"{caller}: y0 must be a finite rank-1 array; got shape {initial.shape}"
            )
        offset = int(start < float(values[0]))
        grid = jnp.concatenate((jnp.asarray([start], times.dtype), times)) if offset else times
        cov = {
            name: value if isinstance(value, Signal) else jnp.asarray(value)
            for name, value in (covariates or {}).items()
        }
        return times, grid, cov, initial

    def simulate(
        self,
        experiment: Experiment | None = None,
        *,
        ts: Any = None,
        n_points: int | None = None,
        y0: Any = None,
        covariates: Mapping[str, Any] | None = None,
        t0: float | None = None,
    ) -> ExperimentPrediction:
        """Simulate one set of conditions, from an experiment or given directly.

        With ``experiment``, its ``y0``, ``t0`` and covariates are used, and
        ``ts`` defaults to its measured times (``t0`` included when set).
        ``n_points`` instead gives an even grid of that many points from the
        experiment's start to its last observation, as in :meth:`predict`.
        ``y0`` is placed at the experiment's ``t0``, or at its first
        observation time when ``t0`` is unset, whatever ``ts`` is passed; a
        ``ts`` starting before that time is rejected.
        Otherwise pass ``ts`` and ``y0``, and optionally ``covariates`` and
        ``t0``.

        ``y0`` is the state at ``t0``, which defaults to ``ts[0]``. A model with
        an ``initial_state_fn`` applies it to this ``y0``, as in a fit. ``ts``
        must be finite, strictly increasing, and not before ``t0``. When
        ``t0`` precedes ``ts[0]`` it is integrated from but left out of the
        returned times and outputs.
        """
        times, grid, cov, initial = self._conditions(
            "simulate", experiment, ts=ts, n_points=n_points, y0=y0, covariates=covariates, t0=t0
        )
        offset = grid.shape[0] - times.shape[0]
        with _note_user_code("simulate", self.predictors, cov, initial.shape):
            state = simulation_state(
                self.simulate_fn(self.predictors, grid, cov, initial, self.solver)
            )
            self._check_state_shape(state.shape, grid.shape[0], "simulate")
            state = state[offset:]
            output = jnp.asarray(
                observe(
                    self.state_to_output,
                    state,
                    predictors=self.predictors,
                    covariates=cov,
                    ts=times,
                )
            )
        self._check_output_shape(output.shape, state.shape, "simulate")
        return ExperimentPrediction(
            ts=times,
            outputs=dict(zip(self.output_channel_names, output.T, strict=True)),
            state=state if self._layout is None else self._layout.unravel(state),
        )

    def sweep(
        self,
        values: Mapping[str, Any],
        experiment: Experiment | None = None,
        *,
        ts: Any = None,
        n_points: int | None = None,
        y0: Any = None,
        covariates: Mapping[str, Any] | None = None,
        t0: float | None = None,
        batch_size: int | None = None,
    ) -> Array:
        """Simulate many variants of one set of conditions, ``[n, T, D]``.

        The function that sensitivity analysis, experiment design and
        black-box optimisation ask for: ``n`` rows of inputs to ``n`` rows of
        outputs, compiled and run together.

        Parameters
        ----------
        values
            What varies, by name, each with a leading axis of length ``n``. A
            name is the dotted path of a ``Parameter`` or ``Constant``, as in
            :meth:`named_values`, or a covariate. Everything is in physical
            units. A ``Parameter``'s bounds are not enforced here.
        experiment, ts, n_points, y0, covariates, t0
            The conditions that every run shares, as for :meth:`simulate`. A
            swept covariate replaces the one given here.
        batch_size
            How many runs to solve at once. ``None`` takes the solver's own
            ``batch_size``, and without one solves all ``n`` together, which is
            fastest and needs the most memory.

        Returns
        -------
        Array
            Outputs in ``output_channel_names`` order. A run whose solve fails
            does not raise: it is ``nan`` from the failure on, with a warning. A
            ``simulate_fn`` that calls ``diffrax.diffeqsolve`` itself must pass
            ``throw=solver.throw`` for this.

        Examples
        --------
        ::

            design = jaxgsa.sobol.sample(problem, n_samples=1024)
            outputs = model.sweep(
                {"rate": design.samples[:, 0], "temperature": design.samples[:, 1]},
                experiment,
            )
            jaxgsa.sobol.analyze(design, outputs)
        """
        if experiment is not None and covariates is not None:
            raise ValueError("sweep: experiment= supplies covariates; do not pass them too")
        times, grid, cov, initial = self._conditions(
            "sweep", experiment, ts=ts, n_points=n_points, y0=y0, covariates=covariates, t0=t0
        )
        leaves, structure = jtu.tree_flatten_with_path(self.predictors, is_leaf=_is_value)
        paths = {
            _path_to_dotted(path): i for i, (path, leaf) in enumerate(leaves) if _is_value(leaf)
        }
        base: dict[str, Any] = {name: leaves[i][1].value for name, i in paths.items()}
        both = sorted(paths.keys() & cov.keys() & values.keys())
        if both:
            raise ValueError(f"sweep: {both} name both a predictor and a covariate")
        base = {**cov, **base}
        rows = {name: jnp.asarray(value, dtype=float) for name, value in values.items()}
        if not rows:
            raise ValueError("sweep: values is empty; name at least one input")
        lengths = set()
        for name, value in rows.items():
            if name not in base:
                raise ValueError(
                    f"sweep: no Parameter, Constant or covariate {name!r}; choose from "
                    f"{sorted(base)}"
                )
            shape = getattr(base[name], "shape", None)
            if shape is None:
                raise ValueError(f"sweep: {name!r} is not a number or an array")
            if value.ndim == 0 or value.shape[1:] != shape:
                raise ValueError(
                    f"sweep: {name!r} needs shape [n, *{shape}], one entry per run; "
                    f"got {value.shape}"
                )
            lengths.add(value.shape[0])
        if len(lengths) != 1:
            raise ValueError(f"sweep: every input needs the same number of runs; got {lengths}")

        outputs = _sweep(
            ([leaf for _, leaf in leaves], structure),
            {paths[name]: value for name, value in rows.items() if name in paths},
            {name: value for name, value in rows.items() if name not in paths},
            cov,
            grid,
            initial,
            skip=grid.shape[0] - times.shape[0],
            simulate_fn=self.simulate_fn,
            state_to_output=self.state_to_output,
            solver=replace(self.solver, throw=False),
            batch_size=self.solver.batch_size if batch_size is None else batch_size,
        )
        self._check_output_shape(outputs.shape[1:], (times.shape[0],), "sweep")
        if not isinstance(outputs, Tracer):
            failed = int(jnp.isnan(outputs).any(axis=(1, 2)).sum())
            if failed:
                warnings.warn(
                    f"sweep: {failed} of {outputs.shape[0]} runs have non-finite outputs, "
                    "given as nan",
                    UserWarning,
                    stacklevel=2,
                )
        return outputs
