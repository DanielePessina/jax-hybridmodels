# Solver: ODE Integration

[`SolverConfig`](#solverconfig) bundles a `diffrax` solver instance with its tolerances and step controls. Every field is static, so the config is closed over by jitted functions without re-tracing on value changes (a tolerance change does trigger a recompile, which is what we want).

Solvers are looked up by name through [`SOLVER_REGISTRY`](#solver_registry); [`register_solver`](#register_solver) extends the registry with custom implementations so saved configs round-trip cleanly.

## Quick links

- [`SolverConfig`](#solverconfig)
- [`SOLVER_REGISTRY`](#solver_registry)
- [`register_solver`](#register_solver)
- [`ADJOINT_REGISTRY`](#adjoint_registry)
- [`register_adjoint`](#register_adjoint)

---

<a id="solverconfig"></a>

### `SolverConfig`

<small>`from jaxhybridmodels.solver import SolverConfig` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.SolverConfig`</small>

```python
SolverConfig(
    *,
    solver: 'diffrax.AbstractSolver[Any] | None' = None,
    rtol: 'float' = 1e-05,
    atol: 'float | tuple[float, ...]' = 1e-07,
    max_steps: 'int' = 4096,
    dt0: 'float | None' = None,
    adjoint: 'diffrax.AbstractAdjoint | None' = None,
    pcoeff: 'float' = 0.0,
    icoeff: 'float' = 1.0,
    dcoeff: 'float' = 0.0,
    throw: 'bool' = True,
    batch_size: 'int | None' = None,
) -> None
```

Everything the ODE solve needs, held as static configuration.

Every field is ``eqx.field(static=True)``, so the config carries no JAX
array leaves. Compiled functions close over it, so changing a value
recompiles rather than reusing the old kernel. That is intended: a
tolerance change must change the compiled solve.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `solver` | `diffrax.AbstractSolver` | Concrete solver instance, default ``diffrax.Tsit5()``. Its class must appear in ``SOLVER_REGISTRY`` for ``to_dict`` to round-trip. |
| `rtol, atol` | `float | tuple[float, ...]` | Relative and absolute error tolerances for the adaptive step-size controller, default ``1e-5`` and ``1e-7``. ``atol`` may be set per state component, as a tuple whose length matches ``S``, the full state dimension the user's ``simulate_fn`` integrates. |
| `max_steps` | `int` | Upper limit on solver steps, default 4096. The solve errors rather than running forever if it needs more. |
| `dt0` | `float | None` | Initial step size. ``None`` (default) lets diffrax pick one. |
| `adjoint` | `diffrax.AbstractAdjoint` | How gradients are taken back through the solve. See ``ADJOINT_REGISTRY`` for what each choice costs. |
| `pcoeff, icoeff, dcoeff` | `float` | Gains of the PID step-size controller. The defaults ``(0, 1, 0)`` are diffrax's own and give plain I-control. See `stepsize_controller`. |
| `throw` | `bool` | Whether a failed solve raises, default ``True``. With ``False``, diffrax returns non-finite states after the failure instead, which is what a sampler needs: `jaxhybridmodels.inference` turns them into a rejected proposal. A hand-written ``diffrax.diffeqsolve`` call must forward it. |
| `batch_size` | `int | None` | How many experiments to solve at once. ``None`` (default) solves a whole bucket together, which is fastest and needs the most memory. A number solves a bucket that many at a time, everywhere the model is solved: fitting, validation, prediction and inference. Gradients solve each batch a second time instead of keeping every batch in memory. The result is the same up to rounding, since the loss still sees the whole bucket. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L112)</small>

<a id="solverconfigdiffeqsolve"></a>

#### `SolverConfig.diffeqsolve()`

```python
diffeqsolve(
    self,
    term: 'diffrax.AbstractTerm',
    ts: 'Array',
    y0: 'Array',
    args: 'Any' = None,
    *,
    jump_ts: 'ArrayLike | None' = None,
) -> diffrax.Solution
```

Run the solve this config describes, so ``simulate_fn`` stays thin.

Calls ``diffrax.diffeqsolve`` with this config's solver, ``dt0``,
``stepsize_controller()``, ``max_steps`` and ``adjoint``, saving at
``ts``. Forwarding ``adjoint`` matters: a hand-written call that
hardcodes ``diffrax.DirectAdjoint()`` silently ignores
``SolverConfig.adjoint``. The Backsolve caveat (it cannot
differentiate through values closed over in the vector field) is
documented in ``ADJOINT_REGISTRY``.

Call ``diffrax.diffeqsolve`` yourself when you need something this
helper does not pass, such as a per-trajectory ``dt0``. The
crystallisation example does this.

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| `term` |  | The diffrax term, usually ``diffrax.ODETerm(vector_field)`` where ``vector_field`` is the user's physics. The user still owns the physics; this folds only the invocation. |
| `ts` |  | The observation times ``[T]``. The solver integrates from ``ts[0]`` to ``ts[-1]`` and saves at exactly ``ts``. |
| `y0` |  | Full initial state ``[S]``. |
| `args` |  | Optional static-or-traced value passed to the vector field's ``args`` (e.g. the predictors pytree, for Backsolve). |
| `jump_ts` |  | Times where the vector field jumps or bends, such as a [`Profile`](/api/profiles#profile)'s ``jump_ts``. The solver ends a step on each instead of stepping across it, which a short pulse would otherwise pass unseen. May be traced, so a breakpoint can come from a covariate. Times outside ``ts`` are ignored. |

**Returns**

| Item | Type | Description |
| --- | --- | --- |
| `diffrax.Solution` |  | The diffrax solution; ``.ys`` is the state trajectory ``[T, S]`` ``simulate_fn`` must return. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L254)</small>

<a id="solverconfigstepsize_controller"></a>

#### `SolverConfig.stepsize_controller()`

```python
stepsize_controller(
    self,
    *,
    jump_ts: 'ArrayLike | None' = None,
) -> diffrax.AbstractStepSizeController
```

Build the adaptive step-size controller this config describes.

Removes a coercion every caller had to remember: diffrax broadcasts
``atol`` against the state pytree, and a Python tuple is not an
array, so per-state tolerances misbehaved unless the caller wrapped
them in ``jnp.asarray`` first.

The ``(0, 1, 0)`` coefficient defaults are diffrax's own plain
I-control, so this reproduces the ``PIDController(rtol, atol)`` the
examples wrote by hand. Raise ``pcoeff`` to 0.3 or 0.4 to damp
step-size oscillation on stiff problems.

``jump_ts`` are times where the vector field jumps or bends. The
controller is wrapped in ``diffrax.ClipStepSizeController``, which
ends a step exactly on each and restarts the solver there.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L222)</small>

<a id="solverconfigto_dict"></a>

#### `SolverConfig.to_dict()`

```python
to_dict(self) -> 'dict[str, Any]'
```

Serialise to a JSON-compatible dict via the two registries.

Solver and adjoint instances become their registered names, and a
tuple ``atol`` becomes a list. An unregistered class raises rather
than being guessed at.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L326)</small>

---

<a id="solver_registry"></a>

### `SOLVER_REGISTRY`

<small>`from jaxhybridmodels.solver import SOLVER_REGISTRY`</small>

```python
SOLVER_REGISTRY = {
  'Dopri5': _MetaAbstractSolver
  'Heun': _MetaAbstractSolver
  'Kvaerno3': _MetaAbstractSolver
  'Tsit5': _MetaAbstractSolver
}
```

dict() -> new empty dictionary

dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

---

<a id="register_solver"></a>

### `register_solver()`

<small>`from jaxhybridmodels.solver import register_solver`</small>

```python
register_solver(name: 'str', cls: 'type[diffrax.AbstractSolver[Any]]') -> 'None'
```

Register a custom diffrax solver class under ``name`` for round-trip serialisation.

After registration, ``SolverConfig(solver=cls(), ...).to_dict()`` emits
``{"solver": name, ...}`` and ``SolverConfig.from_dict`` accepts it.
Re-registering an existing name overwrites without warning. Calling code
owns the naming.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L73)</small>

---

<a id="adjoint_registry"></a>

### `ADJOINT_REGISTRY`

<small>`from jaxhybridmodels.solver import ADJOINT_REGISTRY`</small>

```python
ADJOINT_REGISTRY = {
  'Backsolve': _ModuleMeta
  'Direct': _ModuleMeta
  'ForwardMode': _ModuleMeta
  'RecursiveCheckpoint': _ModuleMeta
}
```

dict() -> new empty dictionary

dict(mapping) -> new dictionary initialized from a mapping object's
    (key, value) pairs
dict(iterable) -> new dictionary initialized as if via:
    d = {}
    for k, v in iterable:
        d[k] = v
dict(**kwargs) -> new dictionary initialized with the name=value pairs
    in the keyword argument list.  For example:  dict(one=1, two=2)

---

<a id="register_adjoint"></a>

### `register_adjoint()`

<small>`from jaxhybridmodels.solver import register_adjoint`</small>

```python
register_adjoint(name: 'str', cls: 'type[diffrax.AbstractAdjoint]') -> 'None'
```

Register a diffrax adjoint class under ``name`` for round-trip serialisation.

Same contract as [`register_solver`](/api/solver#register_solver). Re-registering an existing
name overwrites without warning.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/solver.py#L64)</small>
