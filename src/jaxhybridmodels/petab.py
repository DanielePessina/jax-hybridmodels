"""Read a PEtab SciML problem as a ``HybridModel`` with its data and likelihood.

`PEtab SciML <https://petab-sciml.readthedocs.io>`_ is an exchange format for
models that mix an SBML model with neural networks. A network can stand in a
rate, set a parameter or an initial value, or appear in an observable.
:func:`load_petab` turns such a problem into the pieces the rest of the library
uses, so it trains, predicts and saves like a model written by hand::

    problem = load_petab("problem.yaml")
    problem.log_likelihood()
    result = problem.model.fit(
        problem.data, config, key=key,
        objective=problem.objective, trainable=problem.trainable,
    )

Plain PEtab v2 problems without a network load too. Install with
``pip install "jax-hybridmodels[petab]"``, which needs Python 3.12.

How a value is found
--------------------
Every formula in a PEtab problem names its inputs, and each name can come from
several tables. ``_Scope`` looks a name up in one place: the hybridization
table, then the experiment's condition, then the parameter table, then the
SBML model. Networks run when one of their outputs is first asked for, so
their order in the files does not matter, and a circular definition raises.

The names that do not change along a trajectory are worked out once per
solve. Those a network sets in the right-hand side are worked out again at
every step.
"""

from __future__ import annotations

import ast
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array

from jaxhybridmodels import _petab_layers
from jaxhybridmodels._petab_layers import TorchLayer
from jaxhybridmodels.data import BucketPayload, ChannelObs, Dataset, make_dataset, make_experiment
from jaxhybridmodels.model import HybridModel
from jaxhybridmodels.objective import Objective
from jaxhybridmodels.predictors import Constant, Parameter, Predictor
from jaxhybridmodels.solver import SolverConfig
from jaxhybridmodels.trainable import trainable_mask

__all__ = ("GraphNetwork", "PetabProblem", "UnsupportedPetabError", "load_petab")

_SD_SUFFIX = ".sd"
_DECADES_FOR_LOG_WARP = 3.0


class UnsupportedPetabError(NotImplementedError):
    """The problem is valid PEtab, but uses a feature this importer does not read."""


# --------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------

_FUNCTIONS: dict[str, Callable[..., Array]] = {
    "relu": jax.nn.relu,
    "relu6": jax.nn.relu6,
    "elu": lambda x, alpha=1.0: jax.nn.elu(x, alpha),
    "celu": lambda x, alpha=1.0: jax.nn.celu(x, alpha),
    "selu": jax.nn.selu,
    # PyTorch's gelu is the exact one unless told otherwise. JAX and Julia's NNlib
    # default to a tanh fit, up to about 5e-4 away.
    "gelu": lambda x, approximate="none": jax.nn.gelu(x, approximate=approximate == "tanh"),
    "silu": jax.nn.silu,
    "mish": lambda x: x * jnp.tanh(jax.nn.softplus(x)),
    "leaky_relu": lambda x, negative_slope=0.01: jax.nn.leaky_relu(x, negative_slope),
    "hardtanh": lambda x, min_val=-1.0, max_val=1.0: jnp.clip(x, min_val, max_val),
    "hardswish": jax.nn.hard_swish,
    "hardsigmoid": jax.nn.hard_sigmoid,
    "sigmoid": jax.nn.sigmoid,
    "logsigmoid": jax.nn.log_sigmoid,
    "log_sigmoid": jax.nn.log_sigmoid,
    "softplus": lambda x, beta=1.0, threshold=20.0: jax.nn.softplus(beta * x) / beta,
    "softsign": jax.nn.soft_sign,
    "softmax": lambda x, dim=-1: jax.nn.softmax(x, axis=dim),
    "log_softmax": lambda x, dim=-1: jax.nn.log_softmax(x, axis=dim),
    "tanh": jnp.tanh,
    "tanhshrink": lambda x: x - jnp.tanh(x),
    "exp": jnp.exp,
    "sin": jnp.sin,
    "cos": jnp.cos,
    "flatten": _petab_layers.flatten,
    "cat": lambda xs, dim=0: jnp.concatenate(xs, axis=dim),
}
"""PyTorch function name to its JAX equivalent, called with PyTorch's keywords.

Keywords that only choose how PyTorch stores the result are dropped before the
call (``_IGNORED_KEYWORDS``).
"""

_IGNORED_KEYWORDS = frozenset({"inplace", "_stacklevel", "dtype"})


class GraphNetwork(Predictor):
    """A network described by a PEtab SciML YAML file, held as Equinox layers.

    ``layers`` maps each layer's id to an ``eqx.nn.Linear``, or for any other kind
    to a module holding its ``weights`` under PyTorch's names. The rest is the
    static list of operations that joins them. Called with one array per
    network input, usually one vector, it returns the network's output.

    Any callable with the same input and output sizes can take its place in
    ``model.predictors``.
    """

    layers: dict[str, eqx.nn.Linear | TorchLayer]
    graph: tuple[_Node, ...] = eqx.field(static=True)

    def __call__(self, *inputs: Array) -> Any:
        values: dict[str, Any] = {}
        given = iter(inputs)
        for node in self.graph:
            if node.op == "placeholder":
                values[node.name] = next(given)
                continue
            args = [_from_graph(arg, values) for arg in node.args]
            if node.op == "output":
                return args[0]
            if node.op == "call_module":
                values[node.name] = _apply(self.layers[node.target], args)
            else:
                values[node.name] = _FUNCTIONS[node.target](*args, **dict(node.kwargs))
        raise ValueError("The network's forward list has no output")

    def reinitialized(self, *, key: Array) -> GraphNetwork:
        """The same network with every layer drawn afresh, as restarts and ensembles need.

        Uses Equinox's own draw for a ``Linear``, uniform within ``1 / sqrt(in_features)``,
        which is also PyTorch's. It scales with the width, so a wide layer does not start
        saturated.
        """
        keys = jr.split(key, len(self.layers))
        layers = {
            name: _fresh_layer(layer, layer_key)
            for (name, layer), layer_key in zip(self.layers.items(), keys, strict=True)
        }
        return eqx.tree_at(lambda network: network.layers, self, layers)


def _fresh_layer(layer: eqx.nn.Linear | TorchLayer, key: Array) -> eqx.nn.Linear | TorchLayer:
    if isinstance(layer, TorchLayer):
        return layer.reinitialized(key=key)
    return eqx.nn.Linear(
        layer.in_features,
        layer.out_features,
        use_bias=layer.use_bias,
        dtype=layer.weight.dtype,
        key=key,
    )


def _apply(layer: eqx.nn.Linear | TorchLayer, args: Sequence[Any]) -> Any:
    """Call a layer. A PyTorch ``Linear`` maps the last axis, whatever comes before it."""
    if isinstance(layer, TorchLayer) or args[0].ndim < 2:
        return layer(*args)
    x = args[0]
    return jax.vmap(layer)(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], -1)


@dataclass(frozen=True)
class _Node:
    """One entry of the YAML's ``forward`` list."""

    name: str
    op: str
    target: str
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]


def _from_graph(arg: Any, values: Mapping[str, Any]) -> Any:
    """An operation's argument: an earlier result by name, a list of them, or a literal."""
    if isinstance(arg, tuple):
        return tuple(_from_graph(item, values) for item in arg)
    return values[arg] if isinstance(arg, str) and arg in values else arg


def _hashable(arg: Any) -> Any:
    return tuple(_hashable(item) for item in arg) if isinstance(arg, list | tuple) else arg


def _read_layer(
    where: str, kind: str, args: Mapping[str, Any], found: Mapping[str, Any]
) -> eqx.nn.Linear | TorchLayer:
    """One layer with the weights ``found`` for it, checked against the shapes in the file."""

    def weight(part: str, shape: tuple[int, ...]) -> Array:
        if part not in found:
            raise ValueError(f"{where}: no {part} in the array files")
        value = jnp.asarray(found[part], dtype=float)
        if value.shape != shape:
            raise ValueError(
                f"{where}: {part} has shape {value.shape}; the network file says {shape}"
            )
        return value

    if kind == "Linear":
        inside, outside = int(args["in_features"]), int(args["out_features"])
        linear = eqx.nn.Linear(
            inside,
            outside,
            use_bias=bool(args.get("bias", True)),
            key=jax.random.key(0),
        )
        linear = eqx.tree_at(lambda m: m.weight, linear, weight("weight", (outside, inside)))
        if linear.use_bias:
            linear = eqx.tree_at(lambda m: m.bias, linear, weight("bias", (outside,)))
        return linear
    if not _petab_layers.known(kind):
        reason = (
            ": its output for one experiment would depend on the others in the batch"
            if kind.startswith("BatchNorm")
            else ""
        )
        raise UnsupportedPetabError(f"{where}: {kind} is not read{reason}")
    refused = _petab_layers.refused_option(kind, args)
    if refused is not None:
        raise UnsupportedPetabError(f"{where}: {kind} with {refused} is not read")
    if kind in _petab_layers.DROPOUT:
        warnings.warn(
            f"load_petab: {where}: {kind} is left out, as in a trained network; the likelihood "
            "has no random part",
            UserWarning,
            stacklevel=2,
        )
    shapes = _petab_layers.weight_shapes(kind, args)
    return TorchLayer(
        weights={part: weight(part, shape) for part, shape in shapes.items()},
        kind=kind,
        args=tuple(sorted((str(k), _hashable(v)) for k, v in args.items())),
    )


def _read_network(spec: Mapping[str, Any], arrays: Mapping[str, Mapping[str, Any]]) -> GraphNetwork:
    """Build a network from its parsed YAML and its ``{layer: {name: array}}`` weights."""
    name = spec["nn_model_id"]
    layers: dict[str, eqx.nn.Linear | TorchLayer] = {}
    for layer in spec.get("layers") or ():
        layer_id, kind, args = layer["layer_id"], layer["layer_type"], layer.get("args") or {}
        layers[layer_id] = _read_layer(
            f"network {name!r}, layer {layer_id!r}", kind, args, arrays.get(layer_id, {})
        )

    nodes = []
    for entry in spec["forward"]:
        op, target = entry["op"], str(entry["target"])
        kwargs = {
            key: _hashable(value)
            for key, value in (entry.get("kwargs") or {}).items()
            if key not in _IGNORED_KEYWORDS
        }
        if op in ("call_function", "call_method") and target not in _FUNCTIONS:
            raise UnsupportedPetabError(f"network {name!r}: function {target!r} is not known")
        if op == "call_module" and kwargs:
            raise UnsupportedPetabError(
                f"network {name!r}: layer {target!r} is called with {kwargs}"
            )
        nodes.append(
            _Node(
                name=entry["name"],
                op=op,
                target=target,
                args=_hashable(entry.get("args") or ()),
                kwargs=tuple(sorted(kwargs.items())),
            )
        )
    return GraphNetwork(layers=layers, graph=tuple(nodes))


# --------------------------------------------------------------------------
# Formulas and the SBML model
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, repr=False)
class _Formula:
    """A PEtab math expression as a JAX function of the names it uses."""

    text: str
    names: tuple[str, ...]
    function: Callable[..., Any]
    constant: float | None

    def __call__(self, resolve: Callable[[str], Any]) -> Any:
        if self.constant is not None:
            return self.constant
        return self.function(*(resolve(name) for name in self.names))


def _formula(value: Any) -> _Formula:
    import sympy
    from petab.v1.math import sympify_petab

    text = str(value).strip()
    try:
        expression: Any = sympify_petab(text)
    except Exception as exc:
        raise ValueError(f"Cannot read the PEtab formula {text!r}: {exc}") from exc
    symbols = sorted(expression.free_symbols, key=str)
    names = tuple(str(symbol) for symbol in symbols)
    constant = None if symbols else float(expression)
    return _Formula(text, names, sympy.lambdify(symbols, expression, modules="jax"), constant)


@dataclass(frozen=True, eq=False, repr=False)
class _Sbml:
    """An SBML model as functions of the time, the states ``x`` and the constants ``p``."""

    states: tuple[str, ...]
    constants: tuple[str, ...]
    assigned: tuple[str, ...]
    defaults: np.ndarray[Any, Any]
    initial_values: Callable[[Array], tuple[Array, Array]]
    rates: Callable[[Any, Array, Array], Array]
    assignments: Callable[[Any, Array, Array], Array]


_GENERATED = ("XIDS", "PIDS", "YIDS", "P0", "initial_values", "f_dxdt", "f_y")


def _read_sbml(path: Path) -> _Sbml:
    """Derive the ODE of an SBML file with sbmlode, which writes it as a Python module.

    Only the definitions named in ``_GENERATED``, and what they use, are run.
    The rest of the module simulates the model on its own and turns on x64 for
    the whole process, which is the caller's choice here.
    """
    from sbmlode import OdeSystem

    system = OdeSystem.from_sbml(path)
    if system.events:
        raise UnsupportedPetabError(f"{path.name}: SBML events are not supported")
    if system.unsupported:
        raise UnsupportedPetabError(f"{path.name}: sbmlode cannot derive {system.unsupported}")

    defined: dict[str, ast.stmt] = {}
    for statement in ast.parse(system.render("diffrax")).body:
        if isinstance(statement, ast.FunctionDef | ast.ClassDef):
            defined[statement.name] = statement
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    defined[target.id] = statement
    needed: set[str] = set()
    pending = [name for name in _GENERATED if name in defined]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed.add(name)
        used = {node.id for node in ast.walk(defined[name]) if isinstance(node, ast.Name)}
        pending.extend(used & defined.keys())
    body = [statement for name, statement in defined.items() if name in needed]
    module: dict[str, Any] = {"jax": jax, "jnp": jnp, "np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), f"<sbmlode {path.name}>", "exec"), module)

    assigned = tuple(module.get("YIDS", ()))
    return _Sbml(
        states=tuple(module["XIDS"]),
        constants=tuple(module.get("PIDS", ())),
        assigned=assigned,
        defaults=np.asarray(module["P0"], dtype=float),
        initial_values=module["initial_values"],
        rates=module["f_dxdt"],
        assignments=module["f_y"] if assigned else lambda t, x, p: jnp.zeros(0),
    )


# --------------------------------------------------------------------------
# Looking values up
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, repr=False)
class _NetworkUse:
    """How the tables wire one network: its inputs and whether it runs before the solve.

    An input is the names of its elements, or one name for an array read from a file.
    """

    inputs: tuple[tuple[str, ...] | str, ...]
    static: bool

    @property
    def names(self) -> tuple[str, ...]:
        """Every name the inputs are read from."""
        return tuple(
            name
            for group in self.inputs
            for name in ((group,) if isinstance(group, str) else group)
        )


@dataclass(frozen=True, eq=False, repr=False)
class _Cases:
    """A name whose value depends on the experiment.

    ``formulas`` holds the distinct values across experiments, and the
    covariate ``covariate`` says which one applies. ``None`` stands for an
    experiment that leaves the model's own value. When every value is a
    number, ``formulas`` is None and the covariate holds the number itself.
    """

    covariate: str
    formulas: tuple[_Formula | None, ...] | None


@dataclass(frozen=True, eq=False, repr=False)
class _Tables:
    """What the PEtab tables say about each name, independent of any parameter value."""

    sbml: _Sbml
    parameters: frozenset[str]
    networks: Mapping[str, _NetworkUse]
    outputs: Mapping[str, tuple[str, int, int]]
    hybridized: Mapping[str, _Formula]
    cases: Mapping[str, _Cases]
    arrays: Mapping[str, np.ndarray[Any, Any]]
    """Network inputs from array files, ``[C, ...]``; the covariate ``<name>.case`` picks one."""
    moving: frozenset[str] = field(default_factory=frozenset)
    """Names whose value changes along a trajectory."""

    def names_in(self, name: str) -> tuple[str, ...]:
        """The names ``name`` is computed from, one step back."""
        if name in self.outputs:
            return self.networks[self.outputs[name][0]].names
        if name in self.hybridized:
            return self.hybridized[name].names
        if name in self.cases:
            formulas = self.cases[name].formulas or ()
            return tuple(n for formula in formulas if formula is not None for n in formula.names)
        return ()

    def is_moving(self, name: str, seen: frozenset[str] = frozenset()) -> bool:
        if name in seen:
            raise ValueError(f"PEtab problem: {name!r} is defined in terms of itself")
        if name == "time" or name in self.sbml.states or name in self.sbml.assigned:
            return True
        if name in self.outputs and self.networks[self.outputs[name][0]].static:
            return False
        return any(self.is_moving(n, seen | {name}) for n in self.names_in(name))

    def is_set_while_solving(self, target: str) -> bool:
        """Whether what the hybridization table sets ``target`` to changes along a trajectory."""
        return any(self.is_moving(name, frozenset({target})) for name in self.names_in(target))


class _Scope:
    """Values by name for one experiment, at one time or before the solve.

    ``known`` holds values worked out already. ``t`` and ``x`` are the time and
    state, or None before the solve, when a state's name means its initial
    value and has to come from a table.
    """

    def __init__(
        self,
        tables: _Tables,
        predictors: Any,
        covariates: Mapping[str, Array],
        *,
        known: Mapping[str, Any] | None = None,
        t: Any = None,
        x: Array | None = None,
    ) -> None:
        self.tables = tables
        self.predictors = predictors
        self.covariates = covariates
        self.values: dict[str, Any] = dict(known or {})
        self._active: set[str] = set()
        if t is not None:
            self.values["time"] = t
        if x is not None:
            self.values.update(zip(tables.sbml.states, x, strict=True))

    def __call__(self, name: str) -> Any:
        if name not in self.values:
            if name in self._active:
                raise ValueError(f"PEtab problem: {name!r} is defined in terms of itself")
            self._active.add(name)
            self.values[name] = self._find(name)
            self._active.discard(name)
        return self.values[name]

    def _find(self, name: str) -> Any:
        tables, sbml = self.tables, self.tables.sbml
        if name in tables.outputs:
            network, argument, index = tables.outputs[name]
            return self._run(network)[argument][index]
        if name in tables.arrays:
            return jnp.asarray(tables.arrays[name])[self.covariates[f"{name}.case"]]
        if name in tables.hybridized:
            return tables.hybridized[name](self)
        if name in tables.cases:
            return self._case(name)
        if name in tables.parameters:
            return self.predictors[name].value
        if name in sbml.constants:
            if "constants" in self.values:
                return self.values["constants"][sbml.constants.index(name)]
            return self._model_default(name)
        if name in sbml.assigned:
            if sbml.states[0] not in self.values:
                raise ValueError(f"PEtab problem: {name!r} has no value before the simulation")
            values = sbml.assignments(self("time"), self._states(), self.constants())
            self.values.update(zip(sbml.assigned, values, strict=True))
            return self.values[name]
        raise ValueError(f"PEtab problem: nothing defines {name!r}")

    def _run(self, network: str) -> tuple[Any, ...]:
        key = f"network {network}"
        if key not in self.values:
            inputs = [
                self(group)
                if isinstance(group, str)
                else jnp.stack([jnp.asarray(self(name), dtype=float) for name in group])
                for group in self.tables.networks[network].inputs
            ]
            outputs = self.predictors[network](*inputs)
            groups = outputs if isinstance(outputs, tuple | list) else (outputs,)
            self.values[key] = tuple(jnp.ravel(group) for group in groups)
        return self.values[key]

    def _case(self, name: str) -> Any:
        case = self.tables.cases[name]
        chosen = self.covariates[case.covariate]
        if case.formulas is None:
            return chosen
        options = [
            self._model_default(name) if formula is None else formula(self)
            for formula in case.formulas
        ]
        return jnp.stack([jnp.asarray(option, dtype=float) for option in options])[chosen]

    def _model_default(self, name: str) -> Any:
        """The SBML model's own value, computed if an initial assignment sets it."""
        sbml = self.tables.sbml
        if name in sbml.constants:
            value = float(sbml.defaults[sbml.constants.index(name)])
            if math.isfinite(value):
                return value
            return sbml.initial_values(self._given())[1][sbml.constants.index(name)]
        if name in sbml.states:
            return sbml.initial_values(self._given())[0][sbml.states.index(name)]
        raise ValueError(
            f"PEtab problem: {name!r} is set in some experiments only, and the model gives it "
            "no value for the others"
        )

    def _states(self) -> Array:
        return jnp.stack([jnp.asarray(self(name)) for name in self.tables.sbml.states])

    def _overridden(self) -> list[tuple[int, str]]:
        """Position and name of the constants a table sets."""
        tables = self.tables
        return [
            (i, name)
            for i, name in enumerate(tables.sbml.constants)
            if name in tables.hybridized or name in tables.cases or name in tables.parameters
        ]

    def _given(self) -> Array:
        """The constants before initial assignments, with what the tables fix up to now."""
        p = jnp.asarray(self.tables.sbml.defaults, dtype=float)
        for i, name in self._overridden():
            case = self.tables.cases.get(name)
            waiting = case is not None and case.formulas is not None and None in case.formulas
            if name not in self.tables.moving and not (waiting and name in self._active):
                p = p.at[i].set(self(name))
        return p

    def start(self) -> tuple[Array, Array]:
        """Initial state and constants, before the solve."""
        sbml, tables = self.tables.sbml, self.tables
        x, p = sbml.initial_values(self._given())
        for i, name in self._overridden():
            if name not in tables.moving:
                p = p.at[i].set(self(name))
        for i, name in enumerate(sbml.states):
            if name in tables.hybridized or name in tables.cases:
                x = x.at[i].set(self(name))
        return x, p

    def constants(self) -> Array:
        """The constants now, with what a network sets at this point of the trajectory."""
        p = self.values["constants"]
        for i, name in enumerate(self.tables.sbml.constants):
            if name in self.tables.moving:
                p = p.at[i].set(self(name))
        return p


@dataclass(frozen=True, eq=False, repr=False)
class _Simulation:
    """``simulate_fn``: the constants once, then the solve with the networks inside."""

    tables: _Tables

    def fixed(self, predictors: Any, covariates: Mapping[str, Array]) -> dict[str, Any]:
        """Every name that keeps one value along the trajectory."""
        tables = self.tables
        scope = _Scope(tables, predictors, covariates)
        _, constants = scope.start()
        states = set(tables.sbml.states)
        used = {
            entry
            for name in (*tables.hybridized, *tables.cases, *tables.parameters, *tables.outputs)
            for entry in (name, *tables.names_in(name))
        }
        values = {
            name: scope(name)
            for name in sorted(used - states)
            if name not in tables.moving and not tables.is_moving(name)
        }
        return {**values, "constants": constants}

    def _rates(self, t: Any, x: Array, args: tuple[Any, Any, Any]) -> Array:
        predictors, covariates, known = args
        scope = _Scope(self.tables, predictors, covariates, known=known, t=t, x=x)
        return self.tables.sbml.rates(t, x, scope.constants())

    def __call__(
        self, predictors: Any, ts: Array, covariates: Any, y0: Array, solver: SolverConfig
    ) -> diffrax.Solution:
        args = (predictors, covariates, self.fixed(predictors, covariates))
        return solver.diffeqsolve(diffrax.ODETerm(self._rates), ts, y0, args=args)


@dataclass(frozen=True, eq=False, repr=False)
class _InitialState:
    """``initial_state_fn``: the SBML initial values, with what the tables override."""

    tables: _Tables

    def __call__(self, y0: Array, predictors: Any, covariates: Mapping[str, Array]) -> Array:
        return _Scope(self.tables, predictors, covariates).start()[0].astype(y0.dtype)


@dataclass(frozen=True, eq=False, repr=False)
class _Observation:
    """``state_to_output``: each observable, then each noise level that is not a number."""

    simulation: _Simulation
    formulas: tuple[_Formula, ...]

    def __call__(
        self, state: Array, *, predictors: Any, covariates: Mapping[str, Array], ts: Array
    ) -> Array:
        known = self.simulation.fixed(predictors, covariates)

        def at(t: Array, x: Array) -> Array:
            scope = _Scope(self.simulation.tables, predictors, covariates, known=known, t=t, x=x)
            return jnp.stack(
                [jnp.asarray(formula(scope), dtype=float) for formula in self.formulas]
            )

        return jax.vmap(at)(ts, state)


# --------------------------------------------------------------------------
# Likelihood
# --------------------------------------------------------------------------

_DISTRIBUTIONS = ("normal", "log-normal", "laplace", "log-laplace")


@dataclass(frozen=True)
class _NegativeLogLikelihood:
    """The PEtab likelihood as a loss, summed over every measurement.

    ``distributions`` has one entry per observable. ``sd_columns`` gives the
    column of ``pred_obs`` that holds an observable's noise level, or None
    where it is a number, which the data's ``variance`` then holds, squared.
    """

    distributions: tuple[str, ...]
    sd_columns: tuple[int | None, ...]

    pooling = "sum"

    def __call__(self, pred_obs: Array, bp: BucketPayload) -> Array:
        total = jnp.zeros(())
        for d, (distribution, column) in enumerate(
            zip(self.distributions, self.sd_columns, strict=True)
        ):
            mask = bp.mask[..., d]
            sd = jnp.sqrt(bp.variance[..., d]) if column is None else pred_obs[..., column]
            # Swapped before any arithmetic, so an unmeasured cell cannot send
            # a nan back through the gradient.
            sd = jnp.where(mask, sd, 1.0)
            measured = jnp.where(mask, bp.observed[..., d], 1.0)
            simulated = jnp.where(mask, pred_obs[..., d], 1.0)
            density = jnp.zeros(())
            if distribution.startswith("log-"):
                density = jnp.log(measured)
                measured, simulated = jnp.log(measured), jnp.log(simulated)
            scaled = (measured - simulated) / sd
            if distribution.endswith("normal"):
                density = density + 0.5 * jnp.log(2.0 * jnp.pi * sd**2) + 0.5 * scaled**2
            else:
                density = density + jnp.log(2.0 * sd) + jnp.abs(scaled)
            total = total + jnp.where(mask, density, 0.0).sum()
        return total


@dataclass(frozen=True, eq=False)
class PetabProblem:
    """A PEtab problem as this library's objects.

    Attributes
    ----------
    model : HybridModel
        ``predictors`` has one entry per row of the parameter table that is a
        number, a ``Parameter`` if it is estimated and a ``Constant`` if not,
        and one :class:`GraphNetwork` per network, all under their PEtab ids.
    data : Dataset
        One experiment per PEtab experiment, with the observables as channels.
        A repeated measurement cannot share a time with the first in one
        channel, so repeats go into further experiments under the same
        conditions, named ``<experiment>#2`` and so on. Where an observable
        with placeholders is not measured, its prediction uses the placeholder
        values of another measurement.
    objective : Objective
        The negative log-likelihood, summed over the measurements.
    trainable : Any
        The mask of what the parameter table marks as estimated. Pass it to
        ``fit``: the default mask would also train a network, or part of one,
        that the problem holds fixed.
    """

    model: HybridModel
    data: Dataset
    objective: Objective
    trainable: Any

    def log_likelihood(self, model: HybridModel | None = None) -> float:
        """The log-likelihood of ``data`` under ``model``, by default the nominal one.

        Tight solver tolerances and x64 are needed to compare it with a
        published value.
        """
        predicted = (self.model if model is None else model).predict(self.data).buckets
        loss = self.objective.loss_fn(self.data.output_channel_names)
        pairs = zip(predicted, self.data.bucket_payloads, strict=True)
        return -sum(float(loss(values, bp)) for values, bp in pairs)


# --------------------------------------------------------------------------
# Reading the files
# --------------------------------------------------------------------------


def load_petab(path: str | Path, *, solver: SolverConfig | None = None) -> PetabProblem:
    """Read a PEtab v2 problem, with or without the SciML extension.

    The problem's SBML file is turned into code and run, so load files you
    trust.

    A parameter gets its bounds from the parameter table. If they are positive
    and span three decades or more, it is searched on a log scale.

    Parameters
    ----------
    path
        The problem's YAML file.
    solver
        Integration settings. PEtab does not name a solver, and the default
        ``SolverConfig()`` is for problems that are not stiff.

    Raises
    ------
    UnsupportedPetabError
        For a feature outside the importer's scope: SBML events, an experiment
        with more than one period or a pre-equilibration, steady-state
        measurements, batch normalisation, and networks not given as YAML.
    """
    path = Path(path)
    return _Reader(path).problem(SolverConfig() if solver is None else solver)


_ENTITY = re.compile(
    r"^(?P<net>\w+)\.(?P<kind>inputs|outputs|parameters)(?P<rest>(\[\w+\])*(\.\w+)?)$"
)


class _Reader:
    """Reads the tables of one problem. Lives only during :func:`load_petab`."""

    def __init__(self, path: Path) -> None:
        import pandas as pd
        import yaml

        self._read_csv = pd.read_csv
        self.root = path.parent
        config = yaml.safe_load(path.read_text())
        version = str(config.get("format_version", ""))
        if not version.startswith("2"):
            raise UnsupportedPetabError(f"PEtab format version {version!r}; only 2.x is read")
        extensions = config.get("extensions") or {}
        for name, extension in extensions.items():
            if name != "sciml" and extension.get("required", False):
                raise UnsupportedPetabError(f"the problem requires the PEtab extension {name!r}")
        self.config = config
        self.sciml = extensions.get("sciml") or {}

    # -- files ----------------------------------------------------------------

    def _table(self, files: Sequence[str] | None) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for name in files or ():
            table = self._read_csv(
                self.root / name, sep="\t", dtype=str, keep_default_na=False, comment="#"
            )
            rows.extend(
                {str(key): str(value).strip() for key, value in row.items()}
                for row in table.to_dict("records")
            )
        return rows

    def _arrays(self) -> dict[str, dict[str, dict[str, np.ndarray[Any, Any]]]]:
        """Every network's weights, ``{network: {layer: {name: array}}}``."""
        import h5py

        found: dict[str, dict[str, dict[str, np.ndarray[Any, Any]]]] = {}
        for name in self.sciml.get("array_files") or ():
            with h5py.File(self.root / name, "r") as file:
                for network, layers in (file.get("parameters") or {}).items():
                    into = found.setdefault(network, {})
                    for layer, parts in layers.items():
                        into[layer] = {part: np.asarray(value) for part, value in parts.items()}
        return found

    def _input_values(self) -> dict[str, dict[str, np.ndarray[Any, Any]]]:
        """Every whole-array network input in the array files, ``{input: {conditions: array}}``."""
        import h5py

        found: dict[str, dict[str, np.ndarray[Any, Any]]] = {
            name: {} for inputs in self.whole_inputs.values() for name in inputs.values()
        }
        for name in self.sciml.get("array_files") or ():
            with h5py.File(self.root / name, "r") as file:
                for target, values in (file.get("inputs") or {}).items():
                    if target in found:
                        found[target].update({key: np.asarray(v) for key, v in values.items()})
        return found

    def _input_arrays(self, runs: Sequence[_Run]) -> dict[str, np.ndarray[Any, Any]]:
        """Each whole-array input's values, stacked, and which one each run uses.

        The file names a value after the conditions it belongs to, joined by ``;``. The
        name ``0`` is the value under every condition.
        """
        stacked = {}
        for target, values in self.input_values.items():
            if not values:
                raise ValueError(f"no array file has the network input {target!r}")
            keys = list(values)
            if len({value.shape for value in values.values()}) > 1:
                raise UnsupportedPetabError(f"input {target!r} has another shape per condition")
            for run in runs:
                chosen = [
                    i
                    for i, key in enumerate(keys)
                    if key == "0" or set(_split(key)) & run.conditions
                ]
                if len(chosen) != 1:
                    raise ValueError(
                        f"input {target!r}: {len(chosen)} arrays apply to experiment "
                        f"{run.name!r} among {keys}; one must"
                    )
                run.arrays[target] = chosen[0]
            stacked[target] = np.stack([values[key] for key in keys]).astype(float)
        return stacked

    # -- the problem ----------------------------------------------------------

    def problem(self, solver: SolverConfig) -> PetabProblem:
        config = self.config
        sbml = self._model(config.get("model_files") or {})
        rows = self._table(config.get("parameter_files"))
        self._mapping()
        networks, uses, hybridized = self._networks()
        predictors, trainable = self._predictors(rows, networks)
        scalars = frozenset(name for name in predictors if name not in networks)

        observables = self._table(config.get("observable_files"))
        self.input_values = self._input_values()
        experiments, cases = self._experiments(observables)
        arrays = self._input_arrays(experiments)
        tables = _Tables(sbml, scalars, uses, self.outputs, hybridized, cases, arrays)
        self._check_targets(tables)
        moving = frozenset(name for name in hybridized if tables.is_set_while_solving(name))
        tables = _Tables(sbml, scalars, uses, self.outputs, hybridized, cases, arrays, moving)

        return self._assemble(tables, predictors, trainable, observables, experiments, solver)

    def _model(self, files: Mapping[str, Mapping[str, str]]) -> _Sbml:
        if len(files) != 1:
            raise UnsupportedPetabError(f"the problem has {len(files)} models; one is read")
        (model,) = files.values()
        if model["language"].lower() != "sbml":
            raise UnsupportedPetabError(f"models in {model['language']!r} are not read, only SBML")
        return _read_sbml(self.root / model["location"])

    def _mapping(self) -> None:
        """Sort the mapping table into network inputs, outputs and parameters."""
        self.inputs: dict[str, dict[tuple[int, int], str]] = {}
        self.whole_inputs: dict[str, dict[int, str]] = {}
        self.outputs: dict[str, tuple[str, int, int]] = {}
        self.weights: dict[str, tuple[str, tuple[str, ...]]] = {}
        for row in self._table(self.config.get("mapping_files")):
            name, entity = row["petabEntityId"], row.get("modelEntityId", "")
            match = _ENTITY.match(entity)
            if match is None:
                if entity and entity != name:
                    raise UnsupportedPetabError(f"mapping {name!r} -> {entity!r} is not read")
                continue
            network, rest = match["net"], re.findall(r"\w+", match["rest"])
            if match["kind"] == "parameters":
                self.weights[name] = (network, tuple(rest))
                continue
            if len(rest) == 1 and match["kind"] == "inputs":
                self.whole_inputs.setdefault(network, {})[int(rest[0])] = name
                continue
            if len(rest) != 2:
                raise UnsupportedPetabError(
                    f"mapping {name!r} -> {entity!r}: whole-array outputs are not read; "
                    "each must name one element, such as net1.outputs[0][0]"
                )
            argument, index = int(rest[0]), int(rest[1])
            if match["kind"] == "inputs":
                self.inputs.setdefault(network, {})[argument, index] = name
            else:
                self.outputs[name] = (network, argument, index)

    def _networks(
        self,
    ) -> tuple[dict[str, GraphNetwork], dict[str, _NetworkUse], dict[str, _Formula]]:
        import yaml

        entries = self.sciml.get("neural_networks") or {}
        arrays = self._arrays() if entries else {}
        networks: dict[str, GraphNetwork] = {}
        uses: dict[str, _NetworkUse] = {}
        for name, entry in entries.items():
            if str(entry.get("format", "yaml")).lower() != "yaml":
                raise UnsupportedPetabError(
                    f"network {name!r} is in the format {entry['format']!r}; only YAML is read"
                )
            spec = yaml.safe_load((self.root / entry["location"]).read_text())
            networks[name] = _read_network({**spec, "nn_model_id": name}, arrays.get(name, {}))
            uses[name] = _NetworkUse(
                self._input_names(name), bool(entry.get("pre_initialization", False))
            )
        for name, (network, _, _) in self.outputs.items():
            if network not in networks:
                raise ValueError(f"mapping {name!r} names the unknown network {network!r}")
        hybridized = {}
        whole = {name for inputs in self.whole_inputs.values() for name in inputs.values()}
        for row in self._table(self.sciml.get("hybridization_files")):
            target, value = row["targetId"], row["targetValue"]
            if (value == "array") != (target in whole):
                raise UnsupportedPetabError(
                    f"hybridization {target!r} = {value!r}: a whole network input is read from "
                    "an array file, with the value 'array', and only such an input is"
                )
            if value != "array":
                hybridized[target] = _formula(value)
        return networks, uses, hybridized

    def _input_names(self, network: str) -> tuple[tuple[str, ...] | str, ...]:
        by_position, whole = self.inputs.get(network, {}), self.whole_inputs.get(network, {})
        groups: list[tuple[str, ...] | str] = []
        for argument in range(1 + max((*(a for a, _ in by_position), *whole), default=-1)):
            if argument in whole:
                groups.append(whole[argument])
                continue
            size = 1 + max((i for a, i in by_position if a == argument), default=-1)
            missing = [i for i in range(size) if (argument, i) not in by_position]
            if missing or not size:
                raise ValueError(
                    f"network {network!r}: the mapping table leaves out inputs[{argument}]"
                    f"{missing or ''}"
                )
            groups.append(tuple(by_position[argument, i] for i in range(size)))
        if not groups:
            raise ValueError(f"network {network!r} has no inputs in the mapping table")
        return tuple(groups)

    def _predictors(
        self, rows: Sequence[Mapping[str, str]], networks: Mapping[str, GraphNetwork]
    ) -> tuple[dict[str, Any], Any]:
        """The predictors and the mask of what is estimated."""
        predictors: dict[str, Any] = {}
        fixed_parts: list[tuple[int, str, tuple[str, ...], bool]] = []
        arrays = dict(networks)
        for row in rows:
            name, estimate = row["parameterId"], _as_bool(row["estimate"])
            nominal = row.get("nominalValue", "")
            low, high = _bound(row.get("lowerBound"), -1), _bound(row.get("upperBound"), 1)
            if row.get("priorDistribution"):
                warnings.warn(
                    f"load_petab: the prior on {name!r} is not read; the objective is the "
                    "likelihood alone",
                    UserWarning,
                    stacklevel=4,
                )
            if name in self.weights:
                network, part = self.weights[name]
                if estimate and (math.isfinite(low) or math.isfinite(high)):
                    warnings.warn(
                        f"load_petab: the bounds on the network weights {name!r} are not enforced",
                        UserWarning,
                        stacklevel=4,
                    )
                if nominal not in ("array", ""):
                    where = _weights_at(part)
                    arrays[network] = eqx.tree_at(
                        where,
                        arrays[network],
                        replace_fn=lambda node, v=float(nominal): jtu.tree_map(
                            lambda leaf: jnp.full_like(leaf, v), node
                        ),
                    )
                fixed_parts.append((len(part), network, part, estimate))
                continue
            if not nominal:
                raise ValueError(f"parameter {name!r} has no nominalValue to start from")
            predictors[name] = (
                _estimated(name, float(nominal), low, high)
                if estimate
                else Constant(float(nominal))
            )
        predictors.update(arrays)

        mask = trainable_mask(predictors)
        # Whole networks first, so a row about one layer or array wins.
        for _, network, part, estimate in sorted(fixed_parts, key=lambda entry: entry[0]):
            where = _weights_at(part)
            mask = eqx.tree_at(
                lambda tree, network=network, where=where: where(tree[network]),
                mask,
                replace_fn=lambda node, estimate=estimate: jtu.tree_map(lambda _: estimate, node),
            )
        return predictors, mask

    def _experiments(
        self, observables: Sequence[Mapping[str, str]]
    ) -> tuple[list[_Run], dict[str, _Cases]]:
        """The runs to simulate, and the names whose value differs between them."""
        conditions: dict[str, dict[str, str]] = {}
        for row in self._table(self.config.get("condition_files")):
            conditions.setdefault(row["conditionId"], {})[row["targetId"]] = row["targetValue"]
        for values in self.input_values.values():
            for key in values:
                # A condition may do nothing but choose an array, and then has no rows.
                for condition in _split(key):
                    conditions.setdefault(condition, {})
        periods: dict[str, dict[float, dict[str, str]]] = {}
        applied: dict[str, set[str]] = {}
        for row in self._table(self.config.get("experiment_files")):
            time, condition = float(row["time"]), row.get("conditionId", "")
            if condition and condition not in conditions:
                raise ValueError(f"experiment {row['experimentId']!r}: no condition {condition!r}")
            applied.setdefault(row["experimentId"], set()).add(condition)
            changes = periods.setdefault(row["experimentId"], {}).setdefault(time, {})
            changes.update(conditions.get(condition, {}))
        for name, period in periods.items():
            if len(period) > 1 or not all(map(math.isfinite, period)):
                raise UnsupportedPetabError(
                    f"experiment {name!r} has more than one period or a pre-equilibration"
                )

        placeholders = {
            row["observableId"]: tuple(
                _split(row.get(column))
                for column in ("observablePlaceholders", "noisePlaceholders")
            )
            for row in observables
        }
        runs: dict[str, list[_Run]] = {}
        for row in self._table(self.config.get("measurement_files")):
            experiment, observable = row.get("experimentId", ""), row["observableId"]
            if observable not in placeholders:
                raise ValueError(f"measurement of the unknown observable {observable!r}")
            if experiment and experiment not in periods:
                raise ValueError(f"measurement in the unknown experiment {experiment!r}")
            ((start, settings),) = periods.get(experiment, {0.0: {}}).items()
            time = float(row["time"])
            if not math.isfinite(time):
                raise UnsupportedPetabError("steady-state measurements (time = inf) are not read")
            overrides: dict[str, str] = {}
            for names, column in zip(
                placeholders[observable], ("observableParameters", "noiseParameters"), strict=True
            ):
                values = _split(row.get(column))
                if len(values) != len(names):
                    raise ValueError(
                        f"measurement of {observable!r}: {column} gives {len(values)} values for "
                        f"the placeholders {list(names)}"
                    )
                overrides.update(zip(names, values, strict=True))
            copies = runs.setdefault(experiment, [])
            for run in copies:
                if run.accepts(observable, time, overrides):
                    break
            else:
                run = _Run(experiment, start, dict(settings), applied.get(experiment, set()))
                copies.append(run)
            run.add(observable, time, float(row["measurement"]), overrides)

        flat = [run for copies in runs.values() for run in copies]
        # A run that does not measure an observable gives its placeholders no
        # value, but the observable is still computed there. Any run's value will
        # do for the likelihood; the same experiment's is the best guess.
        for copies in runs.values():
            for name in {name for groups in placeholders.values() for g in groups for name in g}:
                given = [run.settings[name] for run in (*copies, *flat) if name in run.settings]
                for run in copies:
                    if given:
                        run.settings.setdefault(name, given[0])
        measured = {name for run in flat for name in run.measured}
        self.undefined = {
            name for name, groups in placeholders.items() if any(groups) and name not in measured
        }
        for copies in runs.values():
            for i, run in enumerate(copies):
                run.name = (run.name or "experiment") + (f"#{i + 1}" if i else "")
        return flat, _find_cases(flat)

    def _check_targets(self, tables: _Tables) -> None:
        sbml = tables.sbml
        placed = {name for use in tables.networks.values() for name in use.names}
        known = {*sbml.states, *sbml.constants, *placed, *tables.cases, *tables.arrays}
        for name in tables.hybridized:
            if name in sbml.assigned:
                raise UnsupportedPetabError(f"{name!r} is set by an SBML rule and by a network")
            if name not in known:
                raise ValueError(f"the hybridization table sets {name!r}, which nothing uses")
            if name in tables.cases:
                raise ValueError(f"{name!r} is set by the hybridization and the condition tables")
            if name in sbml.states and tables.is_set_while_solving(name):
                raise UnsupportedPetabError(
                    f"the initial value of {name!r} depends on the state or the time"
                )
        for name, case in tables.cases.items():
            if name in sbml.assigned:
                raise UnsupportedPetabError(f"a condition changes {name!r}, set by an SBML rule")
            if any(tables.is_moving(n) for f in case.formulas or () if f for n in f.names):
                raise UnsupportedPetabError(f"the condition value of {name!r} depends on the state")
        for network, use in tables.networks.items():
            if use.static and any(tables.is_moving(name) for name in use.names):
                raise ValueError(
                    f"network {network!r} runs before the simulation, but an input depends on "
                    "the state or the time"
                )

    def _assemble(
        self,
        tables: _Tables,
        predictors: dict[str, Any],
        trainable: Any,
        observables: Sequence[Mapping[str, str]],
        runs: Sequence[_Run],
        solver: SolverConfig,
    ) -> PetabProblem:
        if self.undefined:
            warnings.warn(
                f"load_petab: {sorted(self.undefined)} have placeholders and no measurements, so "
                "they have no formula and are left out",
                UserWarning,
                stacklevel=4,
            )
        observables = [row for row in observables if row["observableId"] not in self.undefined]
        names = tuple(row["observableId"] for row in observables)
        formulas = [_formula(row["observableFormula"]) for row in observables]
        distributions = []
        sd_columns: list[int | None] = []
        fixed_sd: dict[str, float] = {}
        channels = list(names)
        for row in observables:
            name = row["observableId"]
            if (row.get("observableTransformation") or "lin") != "lin":
                raise UnsupportedPetabError(
                    f"observable {name!r}: observableTransformation is PEtab v1; use "
                    "noiseDistribution"
                )
            distribution = row.get("noiseDistribution") or "normal"
            if distribution not in _DISTRIBUTIONS:
                raise UnsupportedPetabError(f"observable {name!r}: noise {distribution!r}")
            distributions.append(distribution)
            noise = _formula(row["noiseFormula"])
            if noise.constant is not None:
                fixed_sd[name] = noise.constant
                sd_columns.append(None)
            else:
                sd_columns.append(len(channels))
                channels.append(name + _SD_SUFFIX)
                formulas.append(noise)

        simulation, start = _Simulation(tables), _InitialState(tables)
        covariates = [
            {
                case.covariate: _covariate(case, run.settings.get(name))
                for name, case in tables.cases.items()
            }
            | {f"{name}.case": i for name, i in run.arrays.items()}
            for run in runs
        ]
        experiments = []
        for run, values in zip(runs, covariates, strict=True):
            anywhere = min(time for times in run.measured.values() for time in times)
            observed = {}
            for name in channels:
                points = run.measured.get(name, {})
                observed[name] = ChannelObs(
                    ts=np.asarray(sorted(points) or [anywhere], dtype=float),
                    values=np.asarray([points[t] for t in sorted(points)], dtype=float),
                    variance=fixed_sd.get(name, 1.0) ** 2,
                )
            arrays: dict[str, Any] = {key: jnp.asarray(value) for key, value in values.items()}
            y0 = _Scope(tables, predictors, arrays).start()[0]
            experiments.append(
                make_experiment(
                    channels=observed, covariates=arrays, exp_id=run.name, t0=run.start, y0=y0
                )
            )

        plain = not any(sd_columns) and all(d == "normal" for d in distributions)
        model = HybridModel(
            predictors=predictors,
            simulate_fn=simulation,
            initial_state_fn=start,
            state_to_output=_Observation(simulation, tuple(formulas)),
            output_channel_names=channels,
            solver=solver,
        )
        return PetabProblem(
            model=model,
            data=make_dataset(experiments, output_channel_names=tuple(channels)),
            objective=Objective(
                loss="mle"
                if plain
                else _NegativeLogLikelihood(tuple(distributions), tuple(sd_columns))
            ),
            trainable=trainable,
        )


@dataclass(eq=False)
class _Run:
    """One simulation: its settings, and at most one measurement per observable and time."""

    name: str
    start: float
    settings: dict[str, str]
    conditions: set[str] = field(default_factory=set)
    measured: dict[str, dict[float, float]] = field(default_factory=dict)
    arrays: dict[str, int] = field(default_factory=dict)

    def accepts(self, observable: str, time: float, overrides: Mapping[str, str]) -> bool:
        free = time not in self.measured.get(observable, {})
        return free and all(self.settings.get(k, v) == v for k, v in overrides.items())

    def add(self, observable: str, time: float, value: float, overrides: Mapping[str, str]) -> None:
        self.settings.update(overrides)
        self.measured.setdefault(observable, {})[time] = value


def _find_cases(runs: Sequence[_Run]) -> dict[str, _Cases]:
    cases = {}
    for target in sorted({name for run in runs for name in run.settings}):
        texts = list(dict.fromkeys(run.settings.get(target) for run in runs))
        formulas = tuple(None if text is None else _formula(text) for text in texts)
        if all(f is not None and f.constant is not None for f in formulas):
            cases[target] = _Cases(target, None)
        else:
            cases[target] = _Cases(f"{target}.case", formulas)
    return cases


def _covariate(case: _Cases, text: str | None) -> Any:
    """A run's covariate: the number itself, or which of the case's formulas applies."""
    if case.formulas is None:
        return float(_formula(text)({}.__getitem__))
    return next(
        i for i, f in enumerate(case.formulas) if (f.text if f is not None else None) == text
    )


def _split(cell: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (cell or "").split(";") if part.strip())


def _as_bool(cell: str) -> bool:
    if cell.lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"the parameter table's estimate must be true or false; got {cell!r}")
    return cell.lower() in ("true", "1")


def _bound(cell: str | None, side: int) -> float:
    return float(cell) if cell else side * math.inf


def _estimated(name: str, nominal: float, low: float, high: float) -> Parameter:
    wide = 0.0 < low and math.isfinite(high) and math.log10(high / low) >= _DECADES_FOR_LOG_WARP
    try:
        return Parameter(nominal, bounds=(low, high), warp="log10" if wide else "linear")
    except ValueError as exc:
        raise ValueError(f"parameter {name!r}: {exc}") from exc


def _weight(layer: Any, name: str) -> Any:
    return layer.weights[name] if isinstance(layer, TorchLayer) else getattr(layer, name)


def _weights_at(part: tuple[str, ...]) -> Callable[[Any], Any]:
    """Where a network's weights are: all of them, one layer, or one array of a layer."""
    if not part:
        return lambda network: network.layers
    layer, *array = part
    if array:
        return lambda network: _weight(network.layers[layer], array[0])
    return lambda network: network.layers[layer]
