"""Writing a trained model to disk, and reading it back.

``save`` / ``load``
    The workflow pair. ``save(path, run)`` takes a ``HybridModel`` or a
    ``FitResult`` and writes a directory holding a ``predictors.eqx``
    binary and a ``metadata.json``: UTC ISO-8601 timestamp, package
    version, a structural fingerprint of the predictors pytree, the output
    channel names, the solver config, the fit history (for a
    ``FitResult``), and the optional training config, ``Objective`` and
    free-form ``extras``. Stable formatting (``indent=2, sort_keys=True``)
    keeps diffs reviewable. ``load(path, like=model)`` returns a
    :class:`~jaxhybridmodels.results.SavedRun` whose ``model`` is ``like``
    with the saved predictors. The solver is recorded for reference and
    checked on load, but ``like.solver`` is kept: the saved form holds
    only class names, not constructor arguments.

``save_predictors`` / ``load_predictors``
    The predictors pytree alone, as one binary file written by
    ``eqx.tree_serialise_leaves`` and read by its inverse, for code that
    works with a raw predictors pytree (the custom-loop layer). ``like`` is
    a live pytree with the same container shape and per-leaf static
    configuration as the one saved; its array leaves are overwritten from
    the file.

``save_dataset`` / ``load_dataset``
    A ``Dataset`` alone, as one ``.npz`` file. It holds the experiments, not
    the buckets, which ``load_dataset`` builds again. ``save(path, run,
    data=data)`` writes one beside the model.

The structural fingerprint exists because
``eqx.tree_deserialise_leaves`` raises a generic shape error when a
template does not match. ``tree_structure`` shows a wrong container shape,
the per-leaf list shows a wrong leaf type (``MLPPredictor`` saved,
``KANPredictor`` in the template), and ``static`` a changed static field.

What is not serialised
----------------------
``simulate_fn``, ``state_to_output`` and the trainable mask. The framework
never imports user code by name, so ``load`` takes them from the ``like``
model, which the caller builds with the same architecture and their own
physics functions. The names of the functions are recorded, and ``load``
warns when ``like`` has others.
Dynamic imports inside a load helper fail in confusing ways.

Callables
---------
JSON cannot encode a callable. A callable anywhere in a training config or
an ``Objective`` (a custom ``loss``, a ``bound_penalty_fn``, an optimizer factory,
an lr schedule) is written as ``{"__callable__": "{module}.{qualname}"}``,
and a raw ``optax.GradientTransformation`` as an ``"__opaque__"`` marker.
``load`` returns such a section as the raw dict rather than a typed
object: turning the name back into a function is the caller's job.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.metadata as ilm
import json
import math
import warnings
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import optax

from jaxhybridmodels._hooks import InitialStateSimulation
from jaxhybridmodels._state import is_structured, user_function
from jaxhybridmodels.data import (
    ChannelObs,
    Data,
    Dataset,
    Experiment,
    Signal,
    make_dataset,
)
from jaxhybridmodels.model import HybridModel, _VectorFieldSimulation
from jaxhybridmodels.objective import Objective
from jaxhybridmodels.predictors.base import Predictor
from jaxhybridmodels.results import FitHistory, FitResult, SavedRun
from jaxhybridmodels.solver import SolverConfig
from jaxhybridmodels.training.evosax import EvosaxTrainingConfig
from jaxhybridmodels.training.optax import OptaxTrainingConfig, TrainingPhase

_PREDICTORS_FILENAME = "predictors.eqx"
_METADATA_FILENAME = "metadata.json"
_DATASET_FILENAMES = {"data": "data.npz", "validation": "validation.npz"}


def save_predictors(path: str | Path, predictors: Any) -> None:
    """Write ``predictors`` to ``path`` via ``eqx.tree_serialise_leaves``.

    ``eqx.tree_serialise_leaves`` walks the leaves the same way whatever
    the container shape, writing a flat binary stream of ``np.save``-encoded
    leaves. The caller picks the file extension; ``save`` uses ``.eqx``.
    """
    path = Path(path)
    eqx.tree_serialise_leaves(path, predictors)


def load_predictors(path: str | Path, *, like: Any) -> Any:
    """Restore a ``predictors`` pytree from ``path``, using ``like`` as the skeleton.

    ``like`` must share the saved pytree's container shape and per-leaf
    static configuration, such as the same ``in_size`` and ``depth`` on
    every ``MLPPredictor`` leaf. The file's values overwrite its array
    leaves; its static fields supply the structure ``equinox`` needs.
    ``like`` is not mutated.

    Nothing checks the static fields against the saved ones, since the file
    holds only array leaves. A ``Parameter`` in ``like`` with different
    bounds reads the saved latent under its own bounds and gets a different
    value. :func:`load` records the static configuration and refuses such a
    template.
    """
    path = Path(path)
    return eqx.tree_deserialise_leaves(path, like)


def save_dataset(path: str | Path, dataset: Dataset) -> None:
    """Write ``dataset`` to ``path`` as one compressed ``.npz`` file.

    Every experiment is stored as it was given: covariates, :class:`Signal`
    logs, channels the dataset does not output, ``t0`` and ``exp_id``, in the
    precision it has. NumPy alone can read the file: the entries are named like
    ``experiments/0/channels/conc/values``, and ``index`` is a JSON string
    describing the rest. Nothing in it is pickled.
    """
    if not dataset.experiments:
        raise ValueError("save_dataset: the dataset has no experiments; build it with make_dataset")
    arrays: dict[str, Any] = {}
    described = []
    for i, exp in enumerate(dataset.experiments):
        at = f"experiments/{i}"
        state = _dict_leaves(exp.y0) if is_structured(exp.y0) else None
        if state is None:
            arrays[f"{at}/y0"] = np.asarray(exp.y0)
        else:
            arrays.update({f"{at}/y0/{j}": np.asarray(x) for j, (_, x) in enumerate(state)})
        signals = {}
        for name, value in exp.covariates.items():
            if isinstance(value, Signal):
                signals[name] = {"kind": value.kind, "stops": value.stops}
                arrays[f"{at}/signals/{name}/ts"] = np.asarray(value.ts)
                arrays[f"{at}/signals/{name}/values"] = np.asarray(value.values)
            else:
                arrays[f"{at}/covariates/{name}"] = np.asarray(value)
        for name, obs in exp.channels.items():
            for field in ("ts", "values", "variance"):
                arrays[f"{at}/channels/{name}/{field}"] = np.asarray(getattr(obs, field))
        described.append(
            {
                "exp_id": exp.exp_id,
                "t0": None if exp.t0 is None else float(exp.t0),
                "covariates": list(exp.covariates),
                "signals": signals,
                "channels": list(exp.channels),
                "state": None if state is None else [keys for keys, _ in state],
            }
        )
    index = {
        "format": 1,
        "x64": bool(jax.config.read("jax_enable_x64")),
        "output_channel_names": list(dataset.output_channel_names),
        "max_buckets": dataset._max_buckets,
        "experiments": described,
    }
    arrays["index"] = np.asarray(json.dumps(index))
    # An open file, since NumPy adds ".npz" to a path that lacks it.
    with Path(path).open("wb") as f:
        np.savez_compressed(f, **arrays)


def _dict_leaves(state: Any) -> list[tuple[list[str], Any]]:
    """Each leaf of a nested dict with the keys that lead to it."""
    leaves = []
    for path, leaf in jtu.tree_flatten_with_path(state)[0]:
        keys = [key.key if isinstance(key, jtu.DictKey) else None for key in path]
        if not all(isinstance(key, str) for key in keys):
            raise TypeError(
                "save_dataset: a pytree y0 must be a dict with string keys, nested or not, to "
                f"be saved; got {type(state).__name__} with a leaf at {jtu.keystr(path)}"
            )
        leaves.append((keys, leaf))
    return leaves


def load_dataset(path: str | Path) -> Dataset:
    """Read back a dataset written by :func:`save_dataset`.

    The buckets are built again from the experiments, as ``make_dataset`` built
    them, under the same ``max_buckets``. Data saved with ``jax_enable_x64`` on
    and read with it off is rounded to float32, with a ``RuntimeWarning``.
    """
    with np.load(Path(path), allow_pickle=False) as f:
        if "index" not in f.files:
            raise ValueError(f"load_dataset: {path} was not written by save_dataset")
        index = json.loads(str(f["index"]))
        if index["format"] != 1:
            raise ValueError(
                f"load_dataset: {path} has format {index['format']}, written by a newer "
                "version of jax-hybridmodels"
            )
        if index["x64"] and not jax.config.read("jax_enable_x64"):
            warnings.warn(
                "load_dataset: the data were saved in float64 (jax_enable_x64 on) and are "
                "read back in float32, which rounds every value",
                RuntimeWarning,
                stacklevel=2,
            )
        experiments = [
            _read_experiment(f, f"experiments/{i}", saved)
            for i, saved in enumerate(index["experiments"])
        ]
    return make_dataset(
        experiments,
        output_channel_names=index["output_channel_names"],
        max_buckets=index["max_buckets"],
    )


def _read_experiment(arrays: Any, at: str, saved: dict[str, Any]) -> Experiment:
    """One experiment from the entries under ``at``."""
    covariates: dict[str, Any] = {}
    for name in saved["covariates"]:
        if name in saved["signals"]:
            covariates[name] = Signal(
                arrays[f"{at}/signals/{name}/ts"],
                arrays[f"{at}/signals/{name}/values"],
                **saved["signals"][name],
            )
        else:
            covariates[name] = jnp.asarray(arrays[f"{at}/covariates/{name}"])
    y0: Any = {}
    if saved["state"] is None:
        y0 = jnp.asarray(arrays[f"{at}/y0"])
    for j, keys in enumerate(saved["state"] or ()):
        parent = y0
        for key in keys[:-1]:
            parent = parent.setdefault(key, {})
        parent[keys[-1]] = jnp.asarray(arrays[f"{at}/y0/{j}"])
    return Experiment(
        covariates=covariates,
        y0=y0,
        channels={
            name: ChannelObs(
                ts=arrays[f"{at}/channels/{name}/ts"],
                values=arrays[f"{at}/channels/{name}/values"],
                variance=arrays[f"{at}/channels/{name}/variance"],
            )
            for name in saved["channels"]
        },
        exp_id=saved["exp_id"],
        t0=saved["t0"],
    )


def _callable_path(value: Any) -> str:
    """Return the import-style identity of a callable for metadata."""
    module = getattr(value, "__module__", "")
    qualname = getattr(value, "__qualname__", getattr(value, "__name__", ""))
    return f"{module}.{qualname}" if module else qualname


def _json_safe(value: Any) -> Any:
    """Convert metadata values into JSON-safe values without losing identity hints."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return {"__callable__": _callable_path(value)}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return {"__opaque__": _callable_path(type(value)), "repr": repr(value)}


def _json_safe_optimizer(value: Any) -> Any:
    """Preserve raw Optax transformations as one opaque metadata value."""
    if isinstance(value, optax.GradientTransformation):
        return {
            "__opaque__": _callable_path(type(value)),
            "repr": repr(value),
        }
    return _json_safe(value)


def _serialise_training_config(config: Any) -> dict[str, Any]:
    """Return a JSON-encodable view of an Optax/Evosax training config.

    ``dataclasses.asdict`` deep-copies the config, turning tuples into
    lists since JSON has no tuple. Callable and opaque runtime fields are
    represented by descriptive markers; see ``_json_safe``.
    """
    raw_unprocessed = dataclasses.asdict(config)
    for phase_raw, phase in zip(
        raw_unprocessed.get("phases", ()), getattr(config, "phases", ()), strict=True
    ):
        phase_raw["optimizer"] = _json_safe_optimizer(phase.optimizer)
    return _json_safe(raw_unprocessed)


def _serialise_objective(objective: Objective) -> dict[str, Any]:
    """Return a JSON-encodable view of an ``Objective``.

    Each ``bound_penalty_points`` array becomes ``{"shape": [...], "data": [...]}``.
    The shape is kept because an empty ``[0, n_inputs]`` grid flattens to
    ``[]`` and would reload as shape ``(0,)``. Callables become
    ``__callable__`` markers.
    """
    raw: dict[str, Any] = {
        f.name: getattr(objective, f.name) for f in dataclasses.fields(objective)
    }
    if objective.bound_penalty_points is not None:
        raw["bound_penalty_points"] = {
            path: {"shape": list(np.shape(points)), "data": np.asarray(points).tolist()}
            for path, points in objective.bound_penalty_points.items()
        }
    return _json_safe(raw)


def _decode_penalty_points(raw: dict[str, Any]) -> dict[str, Any]:
    """Turn saved ``bound_penalty_points`` entries back into arrays of their saved shape.

    A bare nested list (the format before shapes were stored) is read as is.
    """
    points = raw.get("bound_penalty_points")
    if not isinstance(points, dict):
        return raw
    decoded = {}
    for path, entry in points.items():
        if isinstance(entry, dict) and "shape" in entry:
            decoded[path] = np.asarray(entry["data"], dtype=float).reshape(entry["shape"])
        else:
            decoded[path] = np.asarray(entry, dtype=float)
    return {**raw, "bound_penalty_points": decoded}


def _build_objective(raw: dict[str, Any] | None) -> Objective | dict[str, Any] | None:
    """Rebuild an ``Objective`` from its dict; a dict naming a callable comes back raw.

    Penalty grids are decoded to arrays of their saved shape either way.
    """
    if raw is None:
        return None
    raw = _renamed(raw, _RENAMED_OBJECTIVE_FIELDS)
    if isinstance(raw.get("loss"), str):
        raw["loss"] = _RENAMED_LOSSES.get(raw["loss"], raw["loss"])
    raw = _decode_penalty_points(raw)
    if _contains_serialised_callable(raw):
        return raw
    return Objective(**_filter_dataclass_kwargs(Objective, raw))


def _resolve_version() -> str:
    """Return the installed ``jax-hybridmodels`` version, or ``"unknown"``.

    ``importlib.metadata.version`` raises ``PackageNotFoundError`` when the
    package is not installed, as in a checkout that has not been ``uv
    sync``'d. Swallowed, so a save never fails over bookkeeping alone.
    """
    try:
        return ilm.version("jax-hybridmodels")
    except ilm.PackageNotFoundError:
        return "unknown"


def _is_module(node: Any) -> bool:
    """Predicate used as ``is_leaf`` to stop pytree traversal at ``eqx.Module`` boundaries.

    ``equinox`` ships no ``is_module`` helper; its public ``is_…`` family
    covers arrays only.
    """
    return isinstance(node, eqx.Module)


def _describe_predictors(predictors: Any) -> dict[str, Any]:
    """Walk ``predictors`` once, returning a JSON-friendly structural hint.

    Two views, each catching a different mismatch that
    ``eqx.tree_deserialise_leaves`` would report only as a generic shape
    error.

    - ``tree_structure``: ``repr`` of the Module-stopped
      ``jax.tree_util.tree_structure``, so ``[*, *]`` for a 2-tuple,
      ``{'growth': *, 'nucleation': *}`` for a dict. Catches a wrong
      container shape or arity.
    - ``leaves``: one ``{path, class}`` entry per ``eqx.Module`` leaf in
      flatten order, ``path`` in ``keystr`` form and ``class`` as
      ``"{module}.{qualname}"``. Catches a wrong leaf type.
    """
    leaves_with_paths, treedef = jtu.tree_flatten_with_path(predictors, is_leaf=_is_module)
    leaves: list[dict[str, str]] = []
    for path, leaf in leaves_with_paths:
        if not _is_module(leaf):
            # Non-Module leaves are static passengers, usually from modules
            # nested under a static field. Skipped so a stray scalar cannot
            # crash the metadata write.
            continue
        cls = type(leaf)
        leaves.append(
            {
                "path": jtu.keystr(path),
                "class": f"{cls.__module__}.{cls.__qualname__}",
            }
        )
    static: dict[str, Any] = {}

    def collect_static(node: Any, path: str) -> None:
        if isinstance(node, eqx.Module):
            # Capture static semantics on user-defined Predictor modules too.
            # Dependency internals such as eqx.nn.MLP remain intentionally
            # opaque because their enclosing shipped predictor owns the
            # serialisable architecture metadata.
            if not isinstance(node, Predictor) and not type(node).__module__.startswith(
                "jaxhybridmodels"
            ):
                return
            for field in dataclasses.fields(type(node)):
                value = getattr(node, field.name)
                field_path = f"{path}.{field.name}" if path else field.name
                if field.metadata.get("static", False):
                    static[field_path] = _json_safe(value)
                else:
                    collect_static(value, field_path)
            return
        if isinstance(node, dict):
            for key, value in node.items():
                collect_static(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, (tuple, list)):
            for index, value in enumerate(node):
                collect_static(value, f"{path}.{index}" if path else str(index))

    collect_static(predictors, "")
    return {
        "tree_structure": repr(treedef),
        "leaves": leaves,
        "static": static,
    }


def _describe_functions(model: HybridModel) -> dict[str, str]:
    """The import path of each function the user wrote, for a check on load."""

    def name(fn: Any) -> str:
        # An instance, such as a functools.partial, is known by its class.
        fn = user_function(fn)
        return _callable_path(fn if hasattr(fn, "__qualname__") else type(fn))

    simulate = model.simulate_fn
    functions = {"state_to_output": name(model.state_to_output)}
    if isinstance(simulate, InitialStateSimulation):
        functions["initial_state_fn"] = name(simulate.initial_state_fn)
        simulate = simulate.simulate_fn
    if isinstance(simulate, _VectorFieldSimulation):
        functions["vector_field"] = name(simulate.vector_field)
    else:
        functions["simulate_fn"] = name(simulate)
    return functions


def _function_changes(saved: dict[str, str], current: dict[str, str]) -> list[str]:
    """The functions whose own names differ.

    The module is ignored: a script run directly is ``__main__`` and has its own
    name when it is imported.
    """

    def own(path: str | None) -> str | None:
        return None if path is None else path.rpartition(".")[2]

    return [
        f"{role} {saved.get(role)} -> {current.get(role)}"
        for role in sorted(saved.keys() | current.keys())
        if own(saved.get(role)) != own(current.get(role))
    ]


# The config classes ``save`` accepts, by the tag written to metadata.
_CONFIG_TYPES: dict[str, type] = {
    "optax": OptaxTrainingConfig,
    "evosax": EvosaxTrainingConfig,
}


def _serialise_config(config: Any) -> dict[str, Any]:
    """Tag a training config with its kind so ``load`` knows which class to rebuild."""
    for kind, cls in _CONFIG_TYPES.items():
        if isinstance(config, cls):
            return {"kind": kind, "fields": _serialise_training_config(config)}
    raise TypeError(
        "save: config must be an OptaxTrainingConfig or EvosaxTrainingConfig; "
        f"got {type(config).__name__}"
    )


def _serialise_history(history: FitHistory) -> dict[str, Any]:
    """Write each ``FitHistory`` series as a JSON list, NaN and inf as markers."""
    return {
        f.name: _json_safe([float(v) for v in getattr(history, f.name)])
        for f in dataclasses.fields(history)
    }


def _decode_float(value: Any) -> float:
    """Inverse of ``_json_safe`` on one float: ``{"__float__": "nan"}`` back to NaN."""
    if isinstance(value, dict) and "__float__" in value:
        return float(value["__float__"])
    return float(value)


def _build_history(raw: dict[str, Any] | None) -> FitHistory:
    """Rebuild a ``FitHistory`` from its saved series; an empty one when none was saved."""
    if raw is None:
        return FitHistory()
    return FitHistory(
        loss=tuple(_decode_float(v) for v in raw.get("loss", ())),
        penalty=tuple(_decode_float(v) for v in raw.get("penalty", ())),
        phase=tuple(int(v) for v in raw.get("phase", ())),
        validation_loss=tuple(_decode_float(v) for v in raw.get("validation_loss", ())),
        failed_candidates=tuple(int(v) for v in raw.get("failed_candidates", ())),
        restart_scores=tuple(
            _decode_float(v) for v in raw.get("restart_scores", raw.get("tournament_scores", ()))
        ),
        gap_term=tuple(_decode_float(v) for v in raw.get("gap_term", raw.get("continuity", ()))),
    )


def save(
    path: str | Path,
    run: HybridModel | FitResult,
    *,
    config: OptaxTrainingConfig | EvosaxTrainingConfig | None = None,
    objective: Objective | None = None,
    data: Data | None = None,
    validation: Data | None = None,
    extras: dict[str, Any] | None = None,
) -> None:
    """Write a model, or a fit with its history, to the directory ``path``.

    ``run`` is a ``HybridModel`` or the ``FitResult`` from ``fit``; a
    ``FitResult`` also saves its ``history``, ``best_step`` and
    ``stop_reason``. ``config`` and ``objective`` record how the model was
    trained, and ``extras`` is any JSON-encodable dict of your own.
    ``data`` and ``validation`` store the experiments themselves, as a
    ``Dataset`` or a list, so the run can be scored or refitted later.
    Read it back with :func:`load`.

    Layout written
    --------------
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
    """
    if isinstance(run, FitResult):
        model, result = run.model, run
    elif isinstance(run, HybridModel):
        model, result = run, None
    else:
        raise TypeError(f"save: run must be a HybridModel or FitResult; got {type(run).__name__}")
    datasets = {
        name: model._dataset(given, "save")
        for name, given in (("data", data), ("validation", validation))
        if given is not None
    }
    # The metadata is built before anything is written, so a value that
    # cannot be encoded fails without leaving a half-written directory.
    metadata: dict[str, Any] = {
        # ``dt.UTC`` keeps the timestamp explicitly tz-aware, and the
        # microsecond suffix lands in the ISO string by default.
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "version": _resolve_version(),
        "predictors": _describe_predictors(model.predictors),
        "output_channel_names": list(model.output_channel_names),
        "x64": bool(jax.config.read("jax_enable_x64")),
        "solver": _solver_metadata(model.solver),
        "functions": _describe_functions(model),
        # load goes by this, so a file left by an earlier save is not read.
        "datasets": sorted(datasets),
        "config": _serialise_config(config) if config is not None else None,
        "objective": _serialise_objective(objective) if objective is not None else None,
        "history": _serialise_history(result.history) if result is not None else None,
        "best_step": result.best_step if result is not None else None,
        "stop_reason": result.stop_reason if result is not None else None,
        "measured_loss": _json_safe(result.measured_loss) if result is not None else None,
        "measured_validation": (
            _json_safe(result.measured_validation) if result is not None else None
        ),
        "extras": dict(extras) if extras is not None else {},
    }
    encoded = json.dumps(metadata, indent=2, sort_keys=True)

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    save_predictors(directory / _PREDICTORS_FILENAME, model.predictors)
    for name, dataset in datasets.items():
        save_dataset(directory / _DATASET_FILENAMES[name], dataset)
    (directory / _METADATA_FILENAME).write_text(encoded)


def _solver_metadata(solver: SolverConfig) -> dict[str, Any]:
    """``solver.to_dict()``, or its ``repr`` when a class is unregistered.

    The record is informational (``load`` keeps ``like.solver``), so a
    solver outside the registries, such as ``diffrax.Kvaerno5``, still
    saves instead of failing the whole run.
    """
    try:
        return solver.to_dict()
    except ValueError:
        return {"unregistered": repr(solver)}


def _same_solve(record: dict[str, Any]) -> dict[str, Any]:
    """A solver record without ``batch_size``, which fits the machine and not the model."""
    return {name: value for name, value in record.items() if name != "batch_size"}


def _filter_dataclass_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only declared fields, refusing metadata the current config cannot represent."""
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - valid)
    if unknown:
        raise ValueError(f"Saved {cls.__name__} contains unknown configuration fields: {unknown}")
    return {k: v for k, v in raw.items() if k in valid}


def _contains_serialised_callable(value: Any) -> bool:
    """Whether metadata contains a callable or opaque runtime object marker."""
    if isinstance(value, dict):
        if "__callable__" in value or "__opaque__" in value:
            return True
        return any(_contains_serialised_callable(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_serialised_callable(item) for item in value)
    return False


def _coerce_tuple_fields(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Re-tuple list-shaped values for fields whose type annotation is a tuple.

    JSON has no tuple, and the config dataclasses do not coerce in
    ``__init__``, so ``OptaxTrainingConfig(steps=[5])`` constructs happily
    and then differs from a hand-written config, unhashable included.
    Re-tuple whenever the field's annotation mentions ``tuple``.
    """
    coerced = dict(kwargs)
    for field in dataclasses.fields(cls):
        if field.name not in coerced:
            continue
        value = coerced[field.name]
        if isinstance(value, list):
            type_str = str(field.type)
            if "tuple" in type_str.lower():
                coerced[field.name] = tuple(value)
    return coerced


# Field names changed before 0.3.0 was released, mapped so a run saved under an
# older name still loads. Old name to new name, per object.
_RENAMED_CONFIG_FIELDS = {
    "sigma_init": "init_sigma",
    "tournament_steps": "restart_steps",
    "tournament_lr": "restart_lr",
    "patience": "patience_steps",
}
_RENAMED_EVOSAX_FIELDS = {"steps": "generations"}
_RENAMED_PHASE_FIELDS = {
    "horizon": "loss_horizon",
    "segments": "shooting_segments",
    "penalty_weight": "bound_penalty_weight",
}
_RENAMED_OBJECTIVE_FIELDS = {
    "penalty_weight": "bound_penalty_weight",
    "penalty_points": "bound_penalty_points",
    "penalty_fn": "bound_penalty_fn",
}
_RENAMED_LOSSES = {"bal_mse": "per_experiment_mse", "bal_mle": "per_experiment_mle"}
# Static scaler fields, as they appear at the end of a saved fingerprint path.
_RENAMED_STATIC_FIELDS = {
    "transform": "squash",
    "logit_eps": "edge_eps",
    "z_knee": "saturation_knee",
}


def _renamed(raw: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """``raw`` with every key in ``names`` replaced by its new name."""
    return {names.get(name, name): value for name, value in raw.items()}


def _upgrade_config_fields(kind: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Map a saved config's pre-0.3.0 field names and values onto the current ones.

    ``tournament_attempts`` counted every candidate, the user's start included;
    ``restarts`` counts only the redrawn ones, so the value drops by one.
    """
    fields = _renamed(fields, _RENAMED_CONFIG_FIELDS)
    if "tournament_attempts" in fields:
        fields["restarts"] = int(fields.pop("tournament_attempts")) - 1
    if kind == "evosax":
        fields = _renamed(fields, _RENAMED_EVOSAX_FIELDS)
        if fields.get("init") == "warm":
            fields["init"] = "current"
    if "phases" in fields:
        fields["phases"] = [_renamed(phase, _RENAMED_PHASE_FIELDS) for phase in fields["phases"]]
    return fields


def _upgrade_static(static: dict[str, Any]) -> dict[str, Any]:
    """A saved fingerprint's static entries under the current scaler field names."""
    upgraded = {}
    for path, value in static.items():
        head, _, last = path.rpartition(".")
        last = _RENAMED_STATIC_FIELDS.get(last, last)
        upgraded[f"{head}.{last}" if head else last] = value
    return upgraded


def _build_training_config(raw: dict[str, Any] | None) -> Any:
    """Rebuild a training config from its tagged dict.

    ``None`` when no config was saved. A config naming a callable comes
    back as its raw ``fields`` dict. Otherwise unknown keys are rejected
    and JSON lists are re-tupled, so loading cannot silently change the
    configuration.
    """
    if raw is None:
        return None
    fields = raw["fields"]
    if _contains_serialised_callable(fields):
        return fields
    cls = _CONFIG_TYPES[raw["kind"]]
    # 0.2 kept the display switch on the config. It never affected a result,
    # so dropping it cannot change the configuration a run was trained with.
    fields = {name: value for name, value in fields.items() if name != "verbose"}
    fields = _upgrade_config_fields(raw["kind"], fields)
    kwargs = _filter_dataclass_kwargs(cls, fields)
    kwargs = _coerce_tuple_fields(cls, kwargs)
    if "phases" in kwargs:
        kwargs["phases"] = tuple(TrainingPhase(**phase) for phase in kwargs["phases"])
    return cls(**kwargs)


def load(path: str | Path, *, like: HybridModel) -> SavedRun:
    """Read back a run written by :func:`save`.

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
    """
    directory = Path(path)
    with (directory / _METADATA_FILENAME).open() as f:
        metadata: dict[str, Any] = json.load(f)

    saved_version = metadata.get("version")
    current_version = _resolve_version()
    if (
        saved_version is not None
        and saved_version != "unknown"
        and current_version != "unknown"
        and saved_version != current_version
    ):
        raise ValueError(
            f"Saved run targets jax-hybridmodels version {saved_version!r}, "
            f"but the installed package is {current_version!r}."
        )

    saved_description = metadata.get("predictors", {})
    if "static" in saved_description:
        saved_description = {
            **saved_description,
            "static": _upgrade_static(saved_description["static"]),
        }
    actual_description = _describe_predictors(like.predictors)
    for field in ("tree_structure", "leaves", "static"):
        if field in saved_description and saved_description[field] != actual_description[field]:
            raise ValueError(
                f"load: like.predictors does not match the saved predictors in {field}; "
                "rebuild it with the original static configuration."
            )
    saved_names = tuple(metadata["output_channel_names"])
    if saved_names != like.output_channel_names:
        raise ValueError(
            f"load: saved output_channel_names {saved_names} differ from "
            f"like.output_channel_names {like.output_channel_names}"
        )

    # The predictors file holds arrays in the precision they were saved at, so
    # name a mismatch here instead of letting a dtype error surface below.
    saved_x64, x64 = metadata.get("x64"), bool(jax.config.read("jax_enable_x64"))
    if saved_x64 is False and x64:
        raise ValueError(
            "load: the run was saved in float32 (jax_enable_x64 off), but x64 is on now. "
            "Load it with x64 off, or save it again with x64 on."
        )
    if saved_x64 and not x64:
        warnings.warn(
            "load: the run was saved in float64 (jax_enable_x64 on) and is read back in "
            "float32, which rounds every value",
            RuntimeWarning,
            stacklevel=2,
        )

    saved_solver = metadata.get("solver")
    if saved_solver is not None and _same_solve(saved_solver) != _same_solve(
        _solver_metadata(like.solver)
    ):
        warnings.warn(
            f"load: the run was saved with solver {saved_solver}, but like.solver is "
            f"{_solver_metadata(like.solver)}; keeping like.solver",
            RuntimeWarning,
            stacklevel=2,
        )

    changed = (
        _function_changes(metadata["functions"], _describe_functions(like))
        if "functions" in metadata
        else []
    )
    if changed:
        warnings.warn(
            f"load: like uses other functions than the saved run: {'; '.join(changed)}. "
            "Ignore this if you only renamed them",
            RuntimeWarning,
            stacklevel=2,
        )

    datasets = {
        name: load_dataset(directory / _DATASET_FILENAMES[name])
        for name in metadata.get("datasets", ())
    }
    model = like.with_predictors(
        load_predictors(directory / _PREDICTORS_FILENAME, like=like.predictors)
    )
    return SavedRun(
        model=model,
        history=_build_history(metadata.get("history")),
        best_step=metadata.get("best_step"),
        stop_reason=metadata.get("stop_reason"),
        measured_loss=(
            None
            if metadata.get("measured_loss") is None
            else _decode_float(metadata["measured_loss"])
        ),
        measured_validation=(
            None
            if metadata.get("measured_validation") is None
            else _decode_float(metadata["measured_validation"])
        ),
        config=_build_training_config(metadata.get("config")),
        objective=_build_objective(metadata.get("objective")),
        extras=metadata.get("extras", {}),
        data=datasets.get("data"),
        validation=datasets.get("validation"),
    )


__all__ = [
    "load",
    "load_dataset",
    "load_predictors",
    "save",
    "save_dataset",
    "save_predictors",
]
