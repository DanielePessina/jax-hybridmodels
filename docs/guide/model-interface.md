# Model interface

`HybridModel` binds the four model pieces. Its methods call the same
functions a custom workflow would call directly.

```python
model = hm.HybridModel(
    predictors=predictors,
    simulate_fn=simulate_fn,
    state_to_output=state_to_output,
    output_channel_names=("concentration",),
    solver=solver,
)
result = model.fit(experiments, hm.OptaxTrainingConfig(steps=1000, lr=1e-3), key=key)
fitted = result.model
predictions = fitted.predict(experiments)
experiment = predictions["experiment_A"]
concentration = experiment.outputs["concentration"]
```

`fit`, `predict` and `fit(validation=...)` take a list of experiments or a
`Dataset`; a list is passed through `make_dataset` with the model's
`output_channel_names`. `solver` defaults to `SolverConfig()`: `Tsit5`,
`rtol=1e-5`, `atol=1e-7`, `max_steps=4096`, and Diffrax's choice of first
step.

`fit` returns a `FitResult`: the fitted `model`, its `history`, the
`best_step` that `restore_best` returned, and a `stop_reason` of
`"budget_exhausted"`, `"patience"` or `"diverged"`. The original model is
unchanged.
`fit_ensemble` trains several members and returns a list of `FitResult`s;
see [Ensembles](/guide/ensembles).

`result.model.named_values()` returns every `Parameter` and `Constant` in physical
units by path, such as `{"omega": 0.9997, "damping": 0.0}`.

`print(result.summary())` reports how the run ended, the loss by phase, each
`Parameter`, and how much of each network's input box has a saturated output.
The line `loss change over the last 10% of steps` (of the final phase, when there
are several) shows whether a fit that ran out of budget had settled: on one
reactor fit, it read -5% to -10% with a fitted constant still well off and under
0.1% once it had arrived. It is a relative change, so it means nothing when the
loss is near zero, as on noise-free data, and it can look flat while a slow,
correlated direction is still far off. Also compare the final loss with the noise:
for `"mse"` with the right model it should come close to the noise variance, and
a loss several times larger means the fit or the model is not there yet. A
saturated output is near its bound, where gradients vanish.
`result.summary(experiments)` also predicts on the data and adds the metrics
and the worst experiment per channel. A flagged parameter has its latent past
the squash's knee, the outer 5% of its warped box for the default sigmoid. The
bound penalty charges network outputs, never a `Parameter`. The
network figure sweeps the whole declared box, so a large share can be harmless
if the data never reaches those inputs.

## Predicting

`predict` returns a `PredictionResult` keyed by experiment ID, in dataset
order. Each entry has `ts`, `outputs`, `observed` and `mask`,
all aligned on the experiment's own time axis; `observed` is NaN where a
channel was not measured. Experiments without an ID are named
`experiment_<index>`, and duplicate IDs raise. `predictions.to_dataframe()`
returns a long table (needs pandas: `pip install jax-hybridmodels[pandas]`), and `predictions.buckets` keeps the raw
`[N, T, D]` arrays for custom JAX code.

`hm.compute_metrics(predictions)` returns per-channel statistics over the
measured cells, and `hm.print_metrics(predictions)` prints them as a table.
`hm.print_metrics(hm.compute_metrics(predictions, by="experiment"))` scores
each experiment alone and lists them per channel with the worst RMSE first,
which finds the run a pooled number hides. Its R^2 compares against that experiment's own
mean, so a good fit to a nearly flat run can still score low.

By default each experiment is predicted on its measured times. For smooth
plots, pick another grid:

```python
smooth = fitted.predict(experiments, n_points=200)              # even grid per experiment
shared = fitted.predict(experiments, ts=jnp.linspace(0.0, 10.0, 200))  # one grid for all
```

`n_points` spans each experiment from its `t0` (or first observation) to
its last observation. `ts` must not start before any experiment's start.
Each experiment still integrates from its own start, so `y0` stays in
place. Off the measured grid, `observed` and `mask` are empty.
For several models, `hm.predict_ensemble(models, data)` takes the same
arguments and returns the mean with its spread; see
[Ensembles](/guide/ensembles).

## Simulating

Simulate new conditions without constructing observations:

```python
trajectory = fitted.simulate(
    ts=jnp.linspace(1.0, 10.0, 100), t0=0.0,
    y0=jnp.array([1.0]), covariates={"temperature": 300.0},
)
concentration = trajectory.outputs["concentration"]
full_state = trajectory.state
```

`y0` is the state at `t0`, which defaults to the first requested time. When
`t0` is earlier, `simulate` integrates from it and drops that point from the
result. `trajectory.state` is the full `[T, S]` state.

To rerun one experiment's conditions, pass it whole. Its `y0`, `t0` and
covariates are used, and `ts` defaults to its time axis: the measured times,
plus `t0` when set. `y0` stays at the experiment's `t0`, or at its first
measured time when `t0` is unset, so a `ts` that starts before that is
rejected:

```python
dense = fitted.simulate(experiments[0], ts=jnp.linspace(0.0, 10.0, 200))
smooth = fitted.simulate(experiments[0], n_points=200)
```

`n_points` gives an even grid from the experiment's start to its last
observation, as in `predict`; it needs `experiment=` and cannot be
combined with `ts`.

To run many variants of the same conditions at once, use `sweep`. It takes arrays of
parameter values and covariates by name and returns one `[n, T, D]` array:

```python
outputs = fitted.sweep({"rate": rates, "temperature": temperatures}, experiments[0])
```

See [Other packages](/guide/other-packages) for what that is useful for.

`output_channel_names` must match the dataset's, in order.

## The model is an Equinox module

`HybridModel` is an `eqx.Module` built with keyword arguments only.
`predictors` is its only array subtree; the other fields are static. Swap
part of it with `eqx.tree_at`:

```python
refit = eqx.tree_at(lambda m: m.predictors["rate"], model, hm.Parameter(0.5, bounds=(0.0, None)))
```

Build a batch of models under `eqx.filter_vmap`, one member per key:

```python
def build(key):
    return hm.HybridModel(predictors=make_predictors(key), simulate_fn=simulate_fn,
                          state_to_output=state_to_output, output_channel_names=("conc",))

members = eqx.filter_vmap(build)(jr.split(key, 8))   # array leaves gain a leading axis of 8
curves = eqx.filter_vmap(
    lambda m: m.simulate(ts=ts, y0=y0, covariates=conditions).outputs["conc"]
)(members)                                           # [8, T]
```

## The model pieces

| Piece | Type | Role |
| --- | --- | --- |
| `predictors` | Equinox PyTree | Values and networks the ODE reads. |
| `simulate_fn` | Callable | Integrates one experiment. |
| `state_to_output` | Callable | Maps the full state to observed channels. |
| `initial_state_fn` | Callable, optional | Computes the starting state from `y0`. |
| `solver` | `SolverConfig` | Diffrax solver settings. |

The dataset holds observations, masks, initial states and covariates, and
nothing model-shaped.

## `simulate_fn`

Write one function with this signature:

```python
def simulate_fn(predictors, ts, covariates, y0, solver):
    ...
```

| Argument | Meaning |
| --- | --- |
| `predictors` | The predictors PyTree. |
| `ts` | This experiment's time axis, shape `[T]`. `ts[0]` is where `y0` applies. |
| `covariates` | This experiment's conditions: scalars, vectors, and a [`Signal`](/guide/profiles-and-schedules#measured-inputs) for each measured input. |
| `y0` | The full initial state, shape `[S]`. |
| `solver` | The model's `SolverConfig`. |

Return the full state at every `ts`, shape `[T, S]`, or the
`diffrax.Solution` whose `ys` holds it. The library vmaps, compiles and
differentiates this single-experiment function.

```python
def simulate_fn(predictors, ts, covariates, y0, solver):
    rate = predictors["rate"]({"temperature": covariates["temperature"]})

    def vector_field(t, y, args):
        return -rate * y

    return solver.diffeqsolve(diffrax.ODETerm(vector_field), ts, y0)
```

The function must be pure and traceable: no Python `if` on array values.
`fit` checks the shapes of `simulate_fn` and `state_to_output` on the first
experiment before compiling, and a mismatch names the function, its shape
and the expected one.

When the simulation is one ODE solve, as here, write only the vector field
and let `from_vector_field` build `simulate_fn`:

```python
def vector_field(t, y, predictors, covariates):
    rate = predictors["rate"]({"temperature": covariates["temperature"]})
    return -rate * y


model = hm.HybridModel.from_vector_field(
    vector_field=vector_field,
    predictors=predictors,
    state_to_output=state_to_output,
    output_channel_names=("concentration",),
)
```

It solves with `solver.diffeqsolve` and saves at `ts`. Write `simulate_fn`
yourself for anything else: events, several solves, a per-experiment `dt0`,
or work outside the solve.

## `state_to_output`

The simulator returns the full state. `state_to_output` selects the observed
channels:

```python
def state_to_output(state):
    return state[..., :2]
```

It receives one trajectory, `[T, S]`, and returns `[T, D]` with columns in
`output_channel_names` order. The bucket dimension is added by vmap.

It may also declare any of `predictors`, `covariates` and `ts` by name, and
then receives them as keywords. That lets the sensor be learned, or depend on
the conditions:

```python
def state_to_output(state, *, predictors, covariates):
    return predictors["gain"].value * state[:, :1] + covariates["baseline"]
```

`ts` is the `[T]` time axis of the rows in `state`. The first argument is always
the state, so an existing one-argument function is unaffected.

## Named states

A state is one `[S]` vector unless you say otherwise. For a larger model, give
`state_like` an example of the state as a dict, and every function works with the named
parts:

```python
def vector_field(t, y, predictors, covariates):
    growth = predictors["mu"]({"substrate": y["substrate"]}) * y["biomass"]
    return {"biomass": growth, "substrate": -growth / 0.5}

model = hm.HybridModel.from_vector_field(
    vector_field=vector_field,
    predictors=predictors,
    state_to_output=lambda state: state["biomass"][:, None],
    output_channel_names=("biomass",),
    state_like={"biomass": 0.0, "substrate": 0.0},
)

experiment = hm.make_experiment(
    channels={"biomass": observations}, y0={"biomass": 0.1, "substrate": 10.0}
)
```

Only the structure and shapes of `state_like` matter. A part may be an array of any
shape, dicts may be nested, and a `NamedTuple` or an `eqx.Module` works too.

- On a trajectory, each part has the time axis in front: `[T]` for a number,
  `[T, ...]` for an array. `trajectory.state` from `simulate` has the same form.
- `simulate_fn` and `initial_state_fn` take and return the named form as well.
  `Objective(trajectory_penalty_fn=)` receives it, with parts of shape `[N, T, ...]`.
- Every experiment's `y0` needs the same parts, and a mismatch is reported by name.
- A tuple `SolverConfig(atol=)` has one entry per number in the state, in JAX's order,
  which **sorts dict keys**: `biomass` before `substrate` above, however you wrote them.
- `save_dataset` stores dict states only.

Fits, predictions and likelihoods match those of the flat model.

## Learned initial states

By default the solve starts from the data's `y0`. When part of that state was
not measured, pass `initial_state_fn` to compute it from the predictors and the
conditions:

```python
def initial_state_fn(y0, predictors, covariates):
    return y0.at[1].set(predictors["biomass_0"].value)


model = hm.HybridModel.from_vector_field(
    vector_field=vector_field,
    predictors=predictors,
    initial_state_fn=initial_state_fn,
    state_to_output=state_to_output,
    output_channel_names=("concentration",),
)
```

It runs once per experiment, in fits, predictions, `simulate` and the
likelihood, and returns the full state in the shape of `y0`. The entries you
replace can hold any finite placeholder in the data. Do not change `y0` inside
`simulate_fn` instead: multiple shooting also calls `simulate_fn` from the
middle of a trajectory.

A single `Parameter` is one value shared by every experiment. For a value per
experiment, use a network of the conditions, or a `Parameter` array indexed by
an integer covariate.

## Predictor containers

A dict keyed by role reads best inside `simulate_fn`:

```python
predictors = {
    "growth": growth_network,
    "k_nucleation": hm.Parameter(1e-3, bounds=(1e-6, 1.0), warp="log10"),
    "density": hm.Constant(2.66),
}
```

Tuples, lists, `NamedTuple`s and a single module also work. The library walks
the PyTree leaves and never inspects the container type.

## Covariates

Covariates are constant during one experiment, scalars or rank-1 vectors,
and passed to `simulate_fn` unchanged. Every experiment in a dataset must use
the same keys and shapes. See [Data and buckets](/guide/data).

## Time-varying inputs

For a quantity that changes during an experiment, store its profile
parameters as covariates and evaluate a profile inside the vector field.

```python
temperature = hm.ramp_profile(
    start=covariates["heat_start"],
    end=covariates["heat_end"],
    before=covariates["temperature_initial"],
    after=covariates["temperature_final"],
)

def vector_field(t, y, args):
    inputs = {"temperature": temperature(t)}
    rate = predictors["rate"](inputs)
    return physics_rhs(t, y, rate)
```

See [Profiles and schedules](/guide/profiles-and-schedules) for the built-in
profiles.
