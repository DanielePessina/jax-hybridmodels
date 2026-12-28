# PEtab SciML Import

## Quick links

- [`load_petab`](#load_petab)
- [`PetabProblem`](#petabproblem)
- [`GraphNetwork`](#graphnetwork)

---

<a id="load_petab"></a>

### `load_petab()`

<small>`from jaxhybridmodels.petab import load_petab`</small>

```python
load_petab(
    path: 'str | Path',
    *,
    solver: 'SolverConfig | None' = None,
) -> PetabProblem
```

Read a PEtab v2 problem, with or without the SciML extension.

The problem's SBML file is turned into code and run, so load files you
trust.

A parameter gets its bounds from the parameter table. If they are positive
and span three decades or more, it is searched on a log scale.

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| `path` |  | The problem's YAML file. |
| `solver` |  | Integration settings. PEtab does not name a solver, and the default ``SolverConfig()`` is for problems that are not stiff. |

**Raises**

| Item | Type | Description |
| --- | --- | --- |
| `UnsupportedPetabError` |  | For a feature outside the importer's scope: SBML events, an experiment with more than one period or a pre-equilibration, steady-state measurements, batch normalisation, and networks not given as YAML. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/petab.py#L773)</small>

---

<a id="petabproblem"></a>

### `PetabProblem`

<small>`from jaxhybridmodels.petab import PetabProblem`</small>

```python
PetabProblem(
    model: 'HybridModel',
    data: 'Dataset',
    objective: 'Objective',
    trainable: 'Any',
) -> None
```

A PEtab problem as this library's objects.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `model` | `HybridModel` | ``predictors`` has one entry per row of the parameter table that is a number, a ``Parameter`` if it is estimated and a ``Constant`` if not, and one [`GraphNetwork`](/api/petab#graphnetwork) per network, all under their PEtab ids. |
| `data` | `Dataset` | One experiment per PEtab experiment, with the observables as channels. A repeated measurement cannot share a time with the first in one channel, so repeats go into further experiments under the same conditions, named ``<experiment>#2`` and so on. Where an observable with placeholders is not measured, its prediction uses the placeholder values of another measurement. |
| `objective` | `Objective` | The negative log-likelihood, summed over the measurements. |
| `trainable` | `Any` | The mask of what the parameter table marks as estimated. Pass it to ``fit``: the default mask would also train a network, or part of one, that the problem holds fixed. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/petab.py#L726)</small>

<a id="petabproblemlog_likelihood"></a>

#### `PetabProblem.log_likelihood()`

```python
log_likelihood(self, model: 'HybridModel | None' = None) -> 'float'
```

The log-likelihood of ``data`` under ``model``, by default the nominal one.

Tight solver tolerances and x64 are needed to compare it with a
published value.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/petab.py#L756)</small>

---

<a id="graphnetwork"></a>

### `GraphNetwork`

<small>`from jaxhybridmodels.petab import GraphNetwork`</small>

```python
GraphNetwork(
    layers: 'dict[str, eqx.nn.Linear | TorchLayer]',
    graph: 'tuple[_Node, ...]',
) -> None
```

A network described by a PEtab SciML YAML file, held as Equinox layers.

``layers`` maps each layer's id to an ``eqx.nn.Linear``, or for any other kind
to a module holding its ``weights`` under PyTorch's names. The rest is the
static list of operations that joins them. Called with one array per
network input, usually one vector, it returns the network's output.

Any callable with the same input and output sizes can take its place in
``model.predictors``.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/petab.py#L114)</small>

<a id="graphnetworkreinitialized"></a>

#### `GraphNetwork.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'GraphNetwork'
```

The same network with every layer drawn afresh, as restarts and ensembles need.

Uses Equinox's own draw for a ``Linear``, uniform within ``1 / sqrt(in_features)``,
which is also PyTorch's. It scales with the width, so a wide layer does not start
saturated.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/petab.py#L145)</small>
