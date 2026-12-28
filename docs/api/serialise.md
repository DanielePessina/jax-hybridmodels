# Serialise: Save & Load Runs

[`save`](#save) writes a `HybridModel` or a `FitResult` to a directory, with the solver, and optionally the training config and objective. [`load`](#load) reads it back into a [`SavedRun`](#savedrun).

**Loading needs a template.** Equinox cannot rebuild module shapes from the leaf file, so `load(path, like=model)` takes a model built the same way and fills its leaves. The template also supplies `simulate_fn` and `state_to_output`, which are code and are not saved. [`save_predictors`](#save_predictors) / [`load_predictors`](#load_predictors) do the same for a bare predictor tree.

[`save_dataset`](#save_dataset) / [`load_dataset`](#load_dataset) store the experiments of a `Dataset` in one `.npz` file and need no template.

## Quick links

- [`save`](#save)
- [`load`](#load)
- [`SavedRun`](#savedrun)
- [`save_dataset`](#save_dataset)
- [`load_dataset`](#load_dataset)
- [`save_predictors`](#save_predictors)
- [`load_predictors`](#load_predictors)

---

<a id="save"></a>

### `save()`

<small>`from jaxhybridmodels.serialise import save` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.save`</small>

```python
save(
    path: 'str | Path',
    run: 'HybridModel | FitResult',
    *,
    config: 'OptaxTrainingConfig | EvosaxTrainingConfig | None' = None,
    objective: 'Objective | None' = None,
    data: 'Data | None' = None,
    validation: 'Data | None' = None,
    extras: 'dict[str, Any] | None' = None,
) -> None
```

Write a model, or a fit with its history, to the directory ``path``.

``run`` is a ``HybridModel`` or the ``FitResult`` from ``fit``; a
``FitResult`` also saves its ``history``, ``best_step`` and
``stop_reason``. ``config`` and ``objective`` record how the model was
trained, and ``extras`` is any JSON-encodable dict of your own.
``data`` and ``validation`` store the experiments themselves, as a
``Dataset`` or a list, so the run can be scored or refitted later.
Read it back with [`load`](/api/serialise#load).

**Layout written**

``path/predictors.eqx``
    Binary leaves of the predictors pytree (``save_predictors`` output).
``path/data.npz``, ``path/validation.npz``
    The datasets, when given (``save_dataset`` output).
``path/metadata.json``
    ``timestamp`` (UTC, ISO 8601), ``version``, ``predictors`` (the
    structural fingerprint ``load`` checks ``like`` against),
    ``output_channel_names``, ``solver`` (``SolverConfig.to_dict()``),
    ``functions`` (the names of your functions), ``datasets`` (which of the
    two were given),
    ``config`` (``{"kind": "optax" | "evosax", "fields": {...}}``),
    ``objective``, ``history`` (every ``FitHistory`` series),
    ``best_step``, ``stop_reason`` and ``extras``. Callables are
    described, not pickled (see the module docstring).

The directory is created, parents included. Existing files are
overwritten.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L537)</small>

---

<a id="load"></a>

### `load()`

<small>`from jaxhybridmodels.serialise import load` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.load`</small>

```python
load(path: 'str | Path', *, like: 'HybridModel') -> 'SavedRun'
```

Read back a run written by [`save`](/api/serialise#save).

``like`` is a model built the same way as the saved one: same
predictor architecture and static configuration, same
``output_channel_names``. It supplies ``simulate_fn`` and
``state_to_output``, which are not saved, and the solver. The returned
``SavedRun.model`` is ``like`` with the saved predictors. The saved
solver record holds class names only (constructor arguments such as
``RecursiveCheckpointAdjoint(checkpoints=7)`` are not kept), so
``like.solver`` is used as is, with a ``RuntimeWarning`` when it
differs from the record. The functions' names are checked in the same way;
a changed body under the same name is not noticed.

Raises ``ValueError`` when the saved package version differs from the
installed one, when ``like`` does not match the saved predictors or
channel names, or when a saved config has a field the current class
does not know.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L767)</small>

---

<a id="savedrun"></a>

### `SavedRun`

<small>`from jaxhybridmodels.results import SavedRun` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.SavedRun`</small>

```python
SavedRun(
    model: 'HybridModel',
    history: 'FitHistory',
    best_step: 'int | None',
    stop_reason: 'StopReason | None',
    config: 'OptaxTrainingConfig | EvosaxTrainingConfig | dict[str, Any] | None',
    objective: 'Objective | dict[str, Any] | None',
    extras: 'dict[str, Any]',
    measured_loss: 'float | None' = None,
    measured_validation: 'float | None' = None,
    data: 'Dataset | None' = None,
    validation: 'Dataset | None' = None,
) -> None
```

A run read back by [`load`](/api/serialise#load).

``model`` is the ``like=`` model with the saved predictors; it keeps
``like``'s solver.
``history``, ``best_step`` and ``stop_reason`` are the saved
``FitResult``'s; a saved bare model leaves them as an empty
``FitHistory`` and None.

``config`` and ``objective`` come back as typed objects. A section that
names a callable (a custom loss, a ``bound_penalty_fn``, an optimizer factory,
an lr schedule) cannot be rebuilt, so it comes back as the raw dict
with each callable as ``{"__callable__": "module.qualname"}``; rebind
those fields yourself. ``extras`` is the dict passed to ``save``.
``data`` and ``validation`` are the datasets passed to ``save``, or None.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L246)</small>

<a id="savedrunsummary"></a>

#### `SavedRun.summary()`

```python
summary(self, data: 'Any' = None) -> 'str'
```

The report [`FitResult.summary`](/api/model#fitresultsummary) gives, for a run read back from disk.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/results.py#L276)</small>

---

<a id="save_dataset"></a>

### `save_dataset()`

<small>`from jaxhybridmodels.serialise import save_dataset` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.save_dataset`</small>

```python
save_dataset(path: 'str | Path', dataset: 'Dataset') -> 'None'
```

Write ``dataset`` to ``path`` as one compressed ``.npz`` file.

Every experiment is stored as it was given: covariates, [`Signal`](/api/data#signal)
logs, channels the dataset does not output, ``t0`` and ``exp_id``, in the
precision it has. NumPy alone can read the file: the entries are named like
``experiments/0/channels/conc/values``, and ``index`` is a JSON string
describing the rest. Nothing in it is pickled.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L126)</small>

---

<a id="load_dataset"></a>

### `load_dataset()`

<small>`from jaxhybridmodels.serialise import load_dataset` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.load_dataset`</small>

```python
load_dataset(path: 'str | Path') -> 'Dataset'
```

Read back a dataset written by [`save_dataset`](/api/serialise#save_dataset).

The buckets are built again from the experiments, as ``make_dataset`` built
them, under the same ``max_buckets``. Data saved with ``jax_enable_x64`` on
and read with it off is rounded to float32, with a ``RuntimeWarning``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L194)</small>

---

<a id="save_predictors"></a>

### `save_predictors()`

<small>`from jaxhybridmodels.serialise import save_predictors`</small>

```python
save_predictors(path: 'str | Path', predictors: 'Any') -> 'None'
```

Write ``predictors`` to ``path`` via ``eqx.tree_serialise_leaves``.

``eqx.tree_serialise_leaves`` walks the leaves the same way whatever
the container shape, writing a flat binary stream of ``np.save``-encoded
leaves. The caller picks the file extension; ``save`` uses ``.eqx``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L96)</small>

---

<a id="load_predictors"></a>

### `load_predictors()`

<small>`from jaxhybridmodels.serialise import load_predictors`</small>

```python
load_predictors(path: 'str | Path', *, like: 'Any') -> 'Any'
```

Restore a ``predictors`` pytree from ``path``, using ``like`` as the skeleton.

``like`` must share the saved pytree's container shape and per-leaf
static configuration, such as the same ``in_size`` and ``depth`` on
every ``MLPPredictor`` leaf. The file's values overwrite its array
leaves; its static fields supply the structure ``equinox`` needs.
``like`` is not mutated.

Nothing checks the static fields against the saved ones, since the file
holds only array leaves. A ``Parameter`` in ``like`` with different
bounds reads the saved latent under its own bounds and gets a different
value. [`load`](/api/serialise#load) records the static configuration and refuses such a
template.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/serialise.py#L107)</small>
