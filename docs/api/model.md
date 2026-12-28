# Models and Results

## Quick links

- [`HybridModel`](#hybridmodel)
- [`FitResult`](#fitresult)
- [`FitHistory`](#fithistory)
- [`PredictionResult`](#predictionresult)
- [`ExperimentPrediction`](#experimentprediction)

---

<a id="hybridmodel"></a>

### `HybridModel`

<small>`from jaxhybridmodels.model import HybridModel` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.HybridModel`</small>

```python
HybridModel(
    *,
    predictors: 'Any',
    simulate_fn: 'Callable[..., Any]',
    state_to_output: 'Callable[..., Array]',
    output_channel_names: 'Sequence[str]',
    solver: 'SolverConfig | None' = None,
    initial_state_fn: 'Callable[..., Any] | None' = None,
    state_like: 'Any' = None,
) -> None
```

The four pieces of a hybrid model, bound together.

An ``eqx.Module``: ``predictors`` is its only array subtree, and the
other fields are static. Equinox tools work on it directly, for example
``eqx.tree_at(lambda m: m.predictors["rate"], model, new_rate)`` to swap
one predictor, or ``eqx.filter_vmap`` over a function that builds models
from different keys. Fitting returns a new model; the original is
unchanged.

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| `predictors` |  | Any predictor pytree, usually a dict of ``Parameter``, ``Constant`` and ``BoundedPredictor`` leaves. |
| `simulate_fn` |  | Pure ``(predictors, ts, covariates, y0, solver)``, returning the ``[T, S]`` state at ``ts`` or the ``diffrax.Solution`` that holds it. `from_vector_field` writes one from a vector field. |
| `state_to_output` |  | Pure ``state_to_output(state) -> outputs``, ``[T, S] -> [T, D]``. It may also declare any of ``predictors``, ``covariates`` and ``ts`` by name, and then receives them as keywords, so a sensor model can be learned or depend on the conditions. |
| `output_channel_names` |  | Names of the ``D`` output columns, in order. Must match the ``output_channel_names`` of every dataset passed in. |
| `solver` |  | Integration settings, default ``SolverConfig()``. |
| `initial_state_fn` |  | Optional pure ``(y0, predictors, covariates) -> y0``. It replaces the data's ``y0`` at the start of every experiment, so an unmeasured initial state can be a ``Parameter`` or a network of the conditions. Must return the full state, in ``y0``'s shape. Use this and not ``simulate_fn``, which multiple shooting also calls from the middle of a trajectory. |
| `state_like` |  | Optional example of the state as a pytree, such as ``{"biomass": 0.0, "moments": jnp.zeros(4)}``. Only its structure and shapes matter. Every function above then takes and returns the state in that form, with leading ``[T]`` axes on a trajectory's leaves, and so does ``Objective.trajectory_penalty_fn`` with ``[N, T]``. Each experiment's ``y0`` must have the same structure. Without it a state is one ``[S]`` vector. A tuple ``SolverConfig.atol`` still has one entry per number in the state, in JAX's leaf order, which sorts dict keys; it works with `from_vector_field`. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L129)</small>

<a id="hybridmodelfit"></a>

#### `HybridModel.fit()`

```python
fit(
    self,
    data: 'Data',
    config: 'OptaxTrainingConfig | EvosaxTrainingConfig',
    *,
    key: 'Array',
    objective: 'Objective | None' = None,
    freeze: 'Sequence[FreezeSpec] | FreezeSpec | None' = None,
    trainable: 'Any' = None,
    ui: 'Any' = None,
    verbose: 'bool' = True,
    validation: 'Data | None' = None,
) -> FitResult
```

Train the predictors and return a new model with the result.

``config`` says how to search: Optax for gradient training, Evosax
for an evolutionary search. ``objective`` says what is minimised;
``None`` means ``Objective()``, plain MSE with no penalty.

``freeze`` holds fixed, on top of the default
[`trainable_mask`](/api/trainable#trainable_mask), whatever its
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
``train_with_evosax(model, ...)`` in `jaxhybridmodels.training`,
picked by the type of ``config``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L424)</small>

<a id="hybridmodelfit_ensemble"></a>

#### `HybridModel.fit_ensemble()`

```python
fit_ensemble(
    self,
    data: 'Data',
    config: 'OptaxTrainingConfig',
    *,
    key: 'Array',
    n_members: 'int',
    n_seeds: 'int | None' = None,
    bootstrap: 'bool' = False,
    seeds_per_member: 'int' = 1,
    objective: 'Objective | None' = None,
    freeze: 'Sequence[FreezeSpec] | FreezeSpec | None' = None,
    trainable: 'Any' = None,
    ui: 'Any' = None,
    verbose: 'bool' = True,
    validation: 'Data | None' = None,
) -> list[FitResult]
```

Train an ensemble of up to ``n_members`` models, best first.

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
    ([`make_bootstrap_dataset`](/api/data#make_bootstrap_dataset)) and train one
    member on each: the best of ``seeds_per_member`` seeds scored on
    that resample. The default, 1, is one fresh seed per resample.

``n_seeds`` belongs to the seed ensemble and ``seeds_per_member`` to
the bootstrap one; setting the other mode's keyword raises.
``config.restarts`` is not used: the seed counts take its
place. ``objective``, ``freeze``, ``trainable`` and ``ui`` are as
for `fit`; each member is its own UI run. The result is sorted
by each member's final loss, the loss at its returned parameters
when ``config.restore_best`` is set.

With ``validation``, each member picks its returned step and runs
``patience_steps`` on the validation loss, as in `fit`, and members are
sorted by that loss. Seeds are still scored on the training data.

A seed whose warm-up or first step fails is dropped, so fewer than
``n_members`` may come back; if every seed fails it raises
``RuntimeError``. A member that fails later comes back with
``stop_reason`` ``"diverged"``. Optax only. The list goes straight
into [`predict_ensemble`](/api/prediction#predict_ensemble).

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L492)</small>

<a id="hybridmodelnamed_values"></a>

#### `HybridModel.named_values()`

```python
named_values(self) -> 'dict[str, Any]'
```

Every ``Parameter`` and ``Constant`` in physical units, by dotted path.

A scalar comes back as a Python number and anything larger as it is
stored. Networks are left out, and ``summary`` shows bounds and which
values sit near them.

**Examples**

::

    result.model.named_values()
    # {"omega": 0.9997, "damping": 0.1}

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L398)</small>

<a id="hybridmodelpredict"></a>

#### `HybridModel.predict()`

```python
predict(
    self,
    data: 'Data',
    *,
    ts: 'Any' = None,
    n_points: 'int | None' = None,
) -> PredictionResult
```

Predict every experiment, keyed by experiment ID.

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

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L571)</small>

<a id="hybridmodelsimulate"></a>

#### `HybridModel.simulate()`

```python
simulate(
    self,
    experiment: 'Experiment | None' = None,
    *,
    ts: 'Any' = None,
    n_points: 'int | None' = None,
    y0: 'Any' = None,
    covariates: 'Mapping[str, Any] | None' = None,
    t0: 'float | None' = None,
) -> ExperimentPrediction
```

Simulate one set of conditions, from an experiment or given directly.

With ``experiment``, its ``y0``, ``t0`` and covariates are used, and
``ts`` defaults to its measured times (``t0`` included when set).
``n_points`` instead gives an even grid of that many points from the
experiment's start to its last observation, as in `predict`.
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

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L673)</small>

<a id="hybridmodelsweep"></a>

#### `HybridModel.sweep()`

```python
sweep(
    self,
    values: 'Mapping[str, Any]',
    experiment: 'Experiment | None' = None,
    *,
    ts: 'Any' = None,
    n_points: 'int | None' = None,
    y0: 'Any' = None,
    covariates: 'Mapping[str, Any] | None' = None,
    t0: 'float | None' = None,
    batch_size: 'int | None' = None,
) -> Array
```

Simulate many variants of one set of conditions, ``[n, T, D]``.

The function that sensitivity analysis, experiment design and
black-box optimisation ask for: ``n`` rows of inputs to ``n`` rows of
outputs, compiled and run together.

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| `values` |  | What varies, by name, each with a leading axis of length ``n``. A name is the dotted path of a ``Parameter`` or ``Constant``, as in `named_values`, or a covariate. Everything is in physical units. A ``Parameter``'s bounds are not enforced here. |
| `experiment, ts, n_points, y0, covariates, t0` |  | The conditions that every run shares, as for `simulate`. A swept covariate replaces the one given here. |
| `batch_size` |  | How many runs to solve at once. ``None`` takes the solver's own ``batch_size``, and without one solves all ``n`` together, which is fastest and needs the most memory. |

**Returns**

| Item | Type | Description |
| --- | --- | --- |
| `Array` |  | Outputs in ``output_channel_names`` order. A run whose solve fails does not raise: it is ``nan`` from the failure on, with a warning. A ``simulate_fn`` that calls ``diffrax.diffeqsolve`` itself must pass ``throw=solver.throw`` for this. |

**Examples**

::

    design = jaxgsa.sobol.sample(problem, n_samples=1024)
    outputs = model.sweep(
        {"rate": design.samples[:, 0], "temperature": design.samples[:, 1]},
        experiment,
    )
    jaxgsa.sobol.analyze(design, outputs)

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L727)</small>

<a id="hybridmodelwith_predictors"></a>

#### `HybridModel.with_predictors()`

```python
with_predictors(self, predictors: 'Any') -> 'HybridModel'
```

This model with its predictors replaced, for the end of a custom loop.

``predictors`` must have the same structure as ``self.predictors``.
Everything else about the model stays the same.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/model.py#L260)</small>

---

<a id="fitresult"></a>

### `FitResult`

<small>`from jaxhybridmodels.results import FitResult` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.FitResult`</small>

```python
FitResult(
    model: 'HybridModel',
    history: 'FitHistory',
    best_step: 'int | None',
    stop_reason: 'StopReason',
    *,
    measured_loss: 'float | None' = None,
    measured_validation: 'float | None' = None,
) -> None
```

The fitted model, its history, and how the run ended.

``best_step`` indexes the history at the returned parameters. It is
None when ``restore_best=False`` returned the final update instead.
``stop_reason`` is ``"patience"`` when early stopping cut the final
phase short, ``"diverged"`` when a solver error or a non-finite loss ended
the run (it warned, and the model holds the best parameters so far), else
``"budget_exhausted"``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L179)</small>

<a id="fitresultreturned_loss"></a>

#### `FitResult.returned_loss`

The training loss at the returned parameters.

``measured_loss`` when the trainer measured it there: after the last
update with ``restore_best=False``, and for an Evosax candidate chosen
by validation, whose own fitness is not the best-so-far in
``history.loss``. Else ``history.loss[best_step]``, or the last entry
when ``best_step`` is None. ``measured_validation`` is the validation
loss at the same parameters when they are not a recorded step.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L198)</small>

<a id="fitresultsummary"></a>

#### `FitResult.summary()`

```python
summary(self, data: 'Any' = None) -> 'str'
```

A readable report on the run; ``print(result.summary())``.

Says how the run ended, the loss by phase, each ``Parameter`` with any
that sit near a bound, and how much of each network's input box is
pinned against an output bound. With ``data``, a list of experiments or
a ``Dataset``, it also predicts on them and adds the metrics and the
worst experiment per channel.

A parameter is flagged when its latent is past the squash's knee: the
outer 5% of its box for the default sigmoid, measured in warped units
(log units under a log warp), or for a one-sided bound under a linear
warp, close to its edge. The bound penalty never charges a
``Parameter``; it charges only ``BoundedPredictor`` outputs, so the
flag is a warning that its gradient is fading, nothing more. The network
figure covers the whole declared box, including inputs no experiment
reached, so a large share can be harmless if the data never goes there.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L216)</small>

---

<a id="fithistory"></a>

### `FitHistory`

<small>`from jaxhybridmodels.results import FitHistory` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.FitHistory`</small>

```python
FitHistory(
    loss: 'tuple[float, ...]' = (),
    penalty: 'tuple[float, ...]' = (),
    phase: 'tuple[int, ...]' = (),
    validation_loss: 'tuple[float, ...]' = (),
    failed_candidates: 'tuple[int, ...]' = (),
    restart_scores: 'tuple[float, ...]' = (),
    gap_term: 'tuple[float, ...]' = (),
) -> None
```

Per-step records from a fit.

``loss`` has one entry per step (Optax) or per generation (Evosax).

Optax measures it at the parameters before that step's update: the data
term plus any trajectory penalty. ``penalty`` is the weighted bound
penalty at the same step, so ``loss + penalty`` is what the optimiser
minimised, and ``phase`` is the step's phase index.

Evosax records the best fitness found so far, so its ``loss`` is
monotone non-increasing; with a bound penalty on, that fitness includes
it. ``penalty`` and ``phase`` stay empty.

``validation_loss`` is the full-horizon data loss on the validation set,
plus any configured trajectory penalty,
present when one was given: per step for Optax, and for each
generation's best individual for Evosax.

``failed_candidates`` is Evosax only: how many candidates in each
generation had a non-finite fitness, usually a failed solve. They rank
last and the search goes on.

``restart_scores`` is Optax only: each restart candidate's score, your
starting values first, ``inf`` for a candidate that failed. Empty when
``restarts=0``. A wide spread says the starting point matters for this
model; a narrow one, that the restarts are not buying much.

``gap_term`` is Optax only, and present when some phase used multiple
shooting (``TrainingPhase.shooting_segments``): the weighted gap term per step, 0
in single-shooting steps. ``loss`` in a segmented step is the data term
on the assembled segments, and the optimiser minimised the two together.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L135)</small>

---

<a id="predictionresult"></a>

### `PredictionResult`

<small>`from jaxhybridmodels.results import PredictionResult` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.PredictionResult`</small>

```python
PredictionResult(
    experiments: 'dict[str, ExperimentPrediction]',
    buckets: 'tuple[Array, ...]' = (),
    members: 'tuple[PredictionResult, ...]' = (),
) -> None
```

Predictions keyed by experiment ID, in the order the experiments were given.

Pass it straight to ``compute_metrics`` or ``print_metrics``.
``buckets`` keeps the raw ``[N, T, D]`` arrays, one per bucket of the
dataset predicted on, for custom JAX analysis. For an ensemble,
``outputs`` and ``buckets`` hold the member mean and ``members`` holds
each member's own result, in the order the models were given.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L52)</small>

<a id="predictionresultto_dataframe"></a>

#### `PredictionResult.to_dataframe()`

```python
to_dataframe(self) -> 'Any'
```

Long table: one row per experiment, time and channel.

Columns are ``experiment_id``, ``time``, ``channel``,
``prediction``, ``observed`` and ``is_observed``, plus ``std`` for
an ensemble and ``q0.05``-style columns for requested quantiles. Needs
pandas: ``pip install jax-hybridmodels[pandas]``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L84)</small>

---

<a id="experimentprediction"></a>

### `ExperimentPrediction`

<small>`from jaxhybridmodels.results import ExperimentPrediction` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.ExperimentPrediction`</small>

```python
ExperimentPrediction(
    ts: 'Array',
    outputs: 'dict[str, Array]',
    observed: 'dict[str, Array]' = <factory>,
    mask: 'dict[str, Array]' = <factory>,
    state: 'Any' = None,
    std: 'dict[str, Array]' = <factory>,
    quantiles: 'dict[str, dict[float, Array]]' = <factory>,
) -> None
```

One experiment's times, named outputs, and optional observed values.

``outputs`` maps each channel name to its ``[T]`` prediction.
``observed`` holds the measurements on the same grid, NaN where a cell
was not measured, and ``mask`` says which cells were. Both
are empty when the times are not the measured grid: for
[`HybridModel.simulate`](/api/model#hybridmodelsimulate), and for ``predict`` with ``ts=`` or
``n_points=``. ``simulate`` fills ``state`` with the full ``[T, S]``
simulator state, or for a model with a ``state_like`` its pytree with
``[T, ...]`` leaves. ``std`` is the per-channel spread across members, set
only by [`predict_ensemble`](/api/prediction#predict_ensemble).

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L28)</small>
