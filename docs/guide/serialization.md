# Saving and loading

`hm.save` writes a model, or a fit with its history, to a directory.
`hm.load` reads it back. The predictors, the solver settings and whatever
records and data you pass are saved. `simulate_fn` and `state_to_output` are code,
so keep them importable and pass them back when you load. Trainable masks are not
saved either; rebuild them.

## Save and load

```python
result = model.fit(data, config, key=key, objective=objective)
hm.save(
    "runs/oscillator",
    result,
    config=config,
    objective=objective,
    data=data,
    extras={"note": "synthetic oscillator"},
)

run = hm.load("runs/oscillator", like=build_model())
run.model, run.history, run.best_step, run.config, run.objective, run.data, run.extras
```

`save` takes a `HybridModel` or a `FitResult`. A `FitResult` also saves
its `history`, `best_step` and `stop_reason`; a bare model leaves them
empty on load. `config`, `objective`, `data`, `validation` and `extras` (any
JSON-encodable dict) are optional.

`like` is a model built by the same code as the saved one. Its array
values do not matter. It supplies `simulate_fn` and `state_to_output`, and
the static fields of the predictors (sizes, bounds, warps, activation
names), which the leaf file does not hold. `run.model` is `like` with the
saved predictors. It keeps `like.solver`: the saved solver record names
the solver and adjoint classes but not their constructor arguments, so it
cannot rebuild, say, `RecursiveCheckpointAdjoint(checkpoints=7)`. The
library never imports your code or builds a predictor from a class name.

## What load checks

`load` compares `like` against the saved description of the predictors
and the saved `output_channel_names`, and raises with the mismatching part
named instead of Equinox's generic shape error. It also raises if the run
was saved by a different package version, and warns when `like.solver`
differs from the saved solver record.

The names of `simulate_fn` (or your vector field), `state_to_output` and
`initial_state_fn` are recorded too, and `load` warns when `like` uses functions with
other names. It cannot tell that a function's body has changed.

## Configs and objectives

`run.config` comes back as an `OptaxTrainingConfig` or
`EvosaxTrainingConfig`, and `run.objective` as an `Objective`. Each
`bound_penalty_points` grid is stored with its shape and comes back as an array
of that shape, empty grids included. A section holding callables, such as
a custom loss, an optimiser factory or an lr schedule, cannot be rebuilt,
so it comes back as its raw dict with each callable stored as
`{"__callable__": "module.qualname"}`. Set those fields yourself.

## Datasets

With `data=` and `validation=`, the experiments are stored beside the model, so a run
can be scored or refitted from its directory alone, plus your two functions:

```python
run = hm.load("runs/oscillator", like=build_model())
run.model.predict(run.data)
run.model.fit(run.data, run.config, objective=run.objective, key=key)
```

To save a dataset on its own:

```python
hm.save_dataset("oscillator.npz", data)
data = hm.load_dataset("oscillator.npz")
```

Everything given to `make_experiment` is kept: covariates, `Signal` logs, every
channel, `t0` and the IDs. Buckets are built again on load, with the same
`max_buckets`. The file is a plain NumPy archive with nothing pickled, so other tools can
read it, and opening one from someone else runs no code.

## Predictor weights only

For a bare predictor pytree, `jaxhybridmodels.serialise` has the
lower-level pair:

```python
from jaxhybridmodels.serialise import load_predictors, save_predictors

save_predictors("predictors.eqx", result.model.predictors)
predictors = load_predictors("predictors.eqx", like=build_predictors())
```

The file holds array leaves only, and nothing checks the template beyond
Equinox's shape check.
