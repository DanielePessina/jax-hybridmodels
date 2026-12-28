"""Hybrid models: user-written ODE physics with trainable function approximators inside.

A model has four pieces, bound together by ``HybridModel``:

- ``predictors``, a pytree of ``eqx.Module`` leaves, usually a dict.
  ``Parameter`` is a trainable physical value, ``Constant`` a fixed one,
  and ``BoundedPredictor`` a network mapping named inputs to a physical
  quantity inside a declared range.
- ``simulate_fn``, a pure function the user writes. It integrates the
  dynamics for one experiment and returns the full state trajectory. The
  user owns the physics; the framework owns batching, compilation, and
  gradients.
- ``state_to_output``, the map from simulator state to observed channels.
- ``SolverConfig``, the diffrax settings for that integration.

Data arrives as ``Experiment`` records with sparse per-channel
observations. ``make_dataset`` groups them into buckets of equal
timestamp-axis length so JAX can compile one kernel per bucket shape.
``HybridModel.fit`` minimises an ``Objective`` (what to minimise) with an
``OptaxTrainingConfig`` or an ``EvosaxTrainingConfig`` (how to search),
and ``fit_ensemble`` trains several members. ``predict``,
``predict_ensemble`` and ``simulate`` return results keyed by experiment
and channel name. ``save`` writes a model or a fit to a directory, and
``load(path, like=model)`` reads it back.

The top level holds that workflow. Lower-level pieces (the trainers
``fit`` dispatches to, training kernels, mask helpers, penalties, losses,
transforms, UI classes, registries) live in their submodules, such as
``jaxhybridmodels.training`` and ``jaxhybridmodels.penalties``.

Every name is imported lazily: the ``TYPE_CHECKING`` block gives type
checkers the real symbols, and ``__getattr__`` resolves a name to its
module only when read. That keeps ``import jaxhybridmodels`` from pulling
in diffrax, optax, evosax and rich on a run that needs none.
"""

from importlib import import_module, metadata
from typing import TYPE_CHECKING, Any

try:
    __version__ = metadata.version("jax-hybridmodels")
except metadata.PackageNotFoundError:
    # Same policy as serialise._resolve_version: a checkout that has not
    # been ``uv sync``'d has no installed package metadata, and that must
    # not break an import that otherwise works from source.
    __version__ = "unknown"

if TYPE_CHECKING:
    # Redundant aliases mark these as re-exports for linters.
    from jaxhybridmodels import (
        data as data,
    )
    from jaxhybridmodels import (
        inference as inference,
    )
    from jaxhybridmodels import (
        losses as losses,
    )
    from jaxhybridmodels import (
        metrics as metrics,
    )
    from jaxhybridmodels import (
        model as model,
    )
    from jaxhybridmodels import (
        objective as objective,
    )
    from jaxhybridmodels import (
        penalties as penalties,
    )
    from jaxhybridmodels import (
        petab as petab,
    )
    from jaxhybridmodels import (
        prediction as prediction,
    )
    from jaxhybridmodels import (
        predictors as predictors,
    )
    from jaxhybridmodels import (
        profiles as profiles,
    )
    from jaxhybridmodels import (
        results as results,
    )
    from jaxhybridmodels import (
        schedules as schedules,
    )
    from jaxhybridmodels import (
        serialise as serialise,
    )
    from jaxhybridmodels import (
        solver as solver,
    )
    from jaxhybridmodels import (
        trainable as trainable,
    )
    from jaxhybridmodels import (
        training as training,
    )
    from jaxhybridmodels import (
        transforms as transforms,
    )
    from jaxhybridmodels import (
        ui as ui,
    )
    from jaxhybridmodels.data import (
        BucketPayload,
        ChannelObs,
        Dataset,
        Experiment,
        Signal,
        describe_buckets,
        experiment_from_array,
        experiments_from_dataframe,
        experiments_from_long_dataframe,
        make_bootstrap_dataset,
        make_dataset,
        make_experiment,
        split_dataset,
    )
    from jaxhybridmodels.metrics import ChannelMetrics, compute_metrics, print_metrics
    from jaxhybridmodels.model import HybridModel
    from jaxhybridmodels.objective import Objective
    from jaxhybridmodels.prediction import evaluate_predictor, predict_ensemble
    from jaxhybridmodels.predictors import (
        BoundedPredictor,
        BoundScaler,
        Constant,
        Frozen,
        KANPredictor,
        MLPPredictor,
        NeuralNPolynomial,
        Parameter,
        Predictor,
        reinitialize,
        reinitialize_pytree,
    )
    from jaxhybridmodels.profiles import (
        constant_profile,
        piecewise_linear_profile,
        ramp_profile,
        step_profile,
    )
    from jaxhybridmodels.results import (
        ExperimentPrediction,
        FitHistory,
        FitResult,
        PredictionResult,
        SavedRun,
    )
    from jaxhybridmodels.serialise import load, load_dataset, save, save_dataset
    from jaxhybridmodels.solver import SolverConfig
    from jaxhybridmodels.trainable import count_trainable_params, trainable_mask
    from jaxhybridmodels.training import (
        EvosaxTrainingConfig,
        OptaxTrainingConfig,
        TrainingPhase,
    )

_EXPORTS: dict[str, str] = {
    # Model workflow.
    "HybridModel": "jaxhybridmodels.model",
    "FitResult": "jaxhybridmodels.results",
    "FitHistory": "jaxhybridmodels.results",
    "PredictionResult": "jaxhybridmodels.results",
    "ExperimentPrediction": "jaxhybridmodels.results",
    # Predictors.
    "Parameter": "jaxhybridmodels.predictors",
    "Constant": "jaxhybridmodels.predictors",
    "Frozen": "jaxhybridmodels.predictors",
    "BoundedPredictor": "jaxhybridmodels.predictors",
    "BoundScaler": "jaxhybridmodels.predictors",
    "Predictor": "jaxhybridmodels.predictors",
    "reinitialize": "jaxhybridmodels.predictors",
    "reinitialize_pytree": "jaxhybridmodels.predictors",
    "MLPPredictor": "jaxhybridmodels.predictors",
    "KANPredictor": "jaxhybridmodels.predictors",
    "NeuralNPolynomial": "jaxhybridmodels.predictors",
    # Data.
    "ChannelObs": "jaxhybridmodels.data",
    "Experiment": "jaxhybridmodels.data",
    "Signal": "jaxhybridmodels.data",
    "Dataset": "jaxhybridmodels.data",
    "BucketPayload": "jaxhybridmodels.data",
    "make_experiment": "jaxhybridmodels.data",
    "experiment_from_array": "jaxhybridmodels.data",
    "experiments_from_dataframe": "jaxhybridmodels.data",
    "experiments_from_long_dataframe": "jaxhybridmodels.data",
    "make_dataset": "jaxhybridmodels.data",
    "split_dataset": "jaxhybridmodels.data",
    "make_bootstrap_dataset": "jaxhybridmodels.data",
    "describe_buckets": "jaxhybridmodels.data",
    "constant_profile": "jaxhybridmodels.profiles",
    "step_profile": "jaxhybridmodels.profiles",
    "ramp_profile": "jaxhybridmodels.profiles",
    "piecewise_linear_profile": "jaxhybridmodels.profiles",
    # Solving and training.
    "SolverConfig": "jaxhybridmodels.solver",
    "Objective": "jaxhybridmodels.objective",
    "OptaxTrainingConfig": "jaxhybridmodels.training",
    "TrainingPhase": "jaxhybridmodels.training",
    "EvosaxTrainingConfig": "jaxhybridmodels.training",
    "trainable_mask": "jaxhybridmodels.trainable",
    "count_trainable_params": "jaxhybridmodels.trainable",
    # Prediction and evaluation.
    "predict_ensemble": "jaxhybridmodels.prediction",
    "evaluate_predictor": "jaxhybridmodels.prediction",
    "ChannelMetrics": "jaxhybridmodels.metrics",
    "compute_metrics": "jaxhybridmodels.metrics",
    "print_metrics": "jaxhybridmodels.metrics",
    # Persistence.
    "save": "jaxhybridmodels.serialise",
    "load": "jaxhybridmodels.serialise",
    "save_dataset": "jaxhybridmodels.serialise",
    "load_dataset": "jaxhybridmodels.serialise",
    "SavedRun": "jaxhybridmodels.results",
}

# Submodules reachable as attributes, e.g. ``jaxhybridmodels.penalties``,
# without an explicit ``import jaxhybridmodels.penalties``.
_SUBMODULES: frozenset[str] = frozenset(
    {
        "data",
        "inference",
        "losses",
        "metrics",
        "model",
        "objective",
        "penalties",
        "petab",
        "prediction",
        "predictors",
        "profiles",
        "results",
        "schedules",
        "serialise",
        "solver",
        "trainable",
        "training",
        "transforms",
        "ui",
    }
)

# Kept literal so linters and type checkers see the re-exports; a test
# checks it matches _EXPORTS.
__all__: list[str] = [
    "HybridModel",
    "FitResult",
    "FitHistory",
    "PredictionResult",
    "ExperimentPrediction",
    "Parameter",
    "Constant",
    "Frozen",
    "BoundedPredictor",
    "BoundScaler",
    "Predictor",
    "reinitialize",
    "reinitialize_pytree",
    "MLPPredictor",
    "KANPredictor",
    "NeuralNPolynomial",
    "ChannelObs",
    "Experiment",
    "Signal",
    "Dataset",
    "BucketPayload",
    "make_experiment",
    "experiment_from_array",
    "experiments_from_dataframe",
    "experiments_from_long_dataframe",
    "make_dataset",
    "split_dataset",
    "make_bootstrap_dataset",
    "describe_buckets",
    "constant_profile",
    "step_profile",
    "ramp_profile",
    "piecewise_linear_profile",
    "SolverConfig",
    "Objective",
    "OptaxTrainingConfig",
    "TrainingPhase",
    "EvosaxTrainingConfig",
    "trainable_mask",
    "count_trainable_params",
    "predict_ensemble",
    "evaluate_predictor",
    "ChannelMetrics",
    "compute_metrics",
    "print_metrics",
    "save",
    "load",
    "save_dataset",
    "load_dataset",
    "SavedRun",
]


if not TYPE_CHECKING:
    # Hidden from type checkers: a module __getattr__ would make every
    # attribute look valid, so a removed name would no longer be reported.

    def __getattr__(name: str) -> Any:
        if name in _SUBMODULES:
            return import_module(f"{__name__}.{name}")
        try:
            module_name = _EXPORTS[name]
        except KeyError as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        return getattr(import_module(module_name), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES})
