"""Datasets written to disk, alone and beside a model."""

from __future__ import annotations

import functools
import json
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from _models import CHANNELS, SOLVER, decay_dataset, identity, make_model, parameter_model

import jaxhybridmodels as hm


def _rich_dataset() -> hm.Dataset:
    """Everything an experiment can hold, two union lengths, and a cap that pads."""

    def experiment(i: int, times: list[float]) -> hm.Experiment:
        ts = jnp.asarray(times)
        return hm.make_experiment(
            channels={
                "conc": hm.ChannelObs(ts=ts, values=jnp.exp(-ts), variance=0.1 + ts),
                "probe": hm.ChannelObs(ts=[0.4], values=[]),
                "not/modelled": hm.ChannelObs(ts=[0.1], values=[2.0]),
            },
            covariates={
                "temp": 300.0 + i,
                "stage": i,
                "feed": [0.1, 0.2],
                "log": hm.Signal([0.0, 0.5 + i], [1.0, 2.0]),
                "valve": hm.Signal(
                    [0.0, 1.0], [[0.0, 1.0], [1.0, 0.0]], kind="previous", stops=False
                ),
            },
            y0=[1.0, 0.0],
            t0=0.0 if i else None,
            exp_id="" if i else "ünnamed/run",
        )

    return hm.make_dataset(
        [experiment(0, [0.3, 1.0]), experiment(1, [0.2, 0.7, 1.1, 2.0])],
        output_channel_names=("conc", "probe"),
        max_buckets=1,
    )


def _assert_same(a: Any, b: Any) -> None:
    """Same structure, static fields, dtypes and values."""
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", ["data.npz", "no_suffix"])
def test_a_dataset_comes_back_identical(tmp_path, name):
    data = _rich_dataset()
    hm.save_dataset(tmp_path / name, data)
    _assert_same(data, hm.load_dataset(tmp_path / name))


def test_a_loaded_dataset_splits_as_the_original_does(tmp_path):
    data = decay_dataset()
    hm.save_dataset(tmp_path / "d.npz", data)
    fractions: dict[str, Any] = dict(train=0.5, validation=0.25, test=0.25, key=jr.key(0))
    halves = [hm.split_dataset(d, **fractions) for d in (data, hm.load_dataset(tmp_path / "d.npz"))]
    _assert_same(*halves)


def test_a_saved_run_can_be_refitted_from_its_directory(tmp_path):
    data = decay_dataset()
    config = hm.OptaxTrainingConfig(steps=3, lr=0.05)
    result = parameter_model().fit(data, config, key=jr.key(0), verbose=False)
    hm.save(
        tmp_path / "run", result, config=config, data=data, validation=list(data.experiments[:2])
    )

    run = hm.load(tmp_path / "run", like=parameter_model())
    assert run.data is not None and run.validation is not None
    assert isinstance(run.config, hm.OptaxTrainingConfig)
    assert [e.exp_id for e in run.validation.experiments] == ["a", "b"]
    again = parameter_model().fit(run.data, run.config, key=jr.key(0), verbose=False)
    assert again.history.loss == result.history.loss


def test_saving_again_without_data_does_not_bring_back_the_old_data(tmp_path):
    hm.save(tmp_path / "run", parameter_model(), data=decay_dataset())
    hm.save(tmp_path / "run", parameter_model())
    assert hm.load(tmp_path / "run", like=parameter_model()).data is None


def test_data_for_another_model_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(ValueError, match="do not match the model's"):
        hm.save(tmp_path / "run", parameter_model(), data=_rich_dataset())
    assert not (tmp_path / "run").exists()


def _other_output(state: Any) -> Any:
    return state


def _field(t: Any, y: Any, predictors: Any, covariates: Any) -> Any:
    return -y


def _other_field(t: Any, y: Any, predictors: Any, covariates: Any) -> Any:
    return -y


def _start(y0: Any, predictors: Any, covariates: Any) -> Any:
    return y0


def _ode_model(field: Any = _field, output: Any = identity, start: Any = None) -> hm.HybridModel:
    return hm.HybridModel.from_vector_field(
        vector_field=field,
        predictors={"rate": hm.Parameter(1.0)},
        state_to_output=output,
        output_channel_names=CHANNELS,
        solver=SOLVER,
        initial_state_fn=start,
    )


@pytest.mark.parametrize(
    ("like", "named"),
    [
        (_ode_model(_other_field), "vector_field"),
        (_ode_model(output=_other_output), "state_to_output"),
        (_ode_model(start=_start), "initial_state_fn"),
        (make_model({"rate": hm.Parameter(1.0)}), "simulate_fn"),
        (_ode_model(functools.partial(_field)), "vector_field"),
    ],
)
def test_other_functions_warn_by_name(tmp_path, like, named):
    hm.save(tmp_path / "run", _ode_model())
    with pytest.warns(RuntimeWarning, match=f"other functions.*{named}"):
        hm.load(tmp_path / "run", like=like)


def test_the_same_functions_under_another_module_do_not_warn(tmp_path):
    hm.save(tmp_path / "run", _ode_model())
    path = tmp_path / "run" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["functions"]["vector_field"] = "__main__._field"
    path.write_text(json.dumps(metadata))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hm.load(tmp_path / "run", like=_ode_model())


def test_files_and_datasets_that_cannot_be_used_say_so(tmp_path: Path):
    np.savez(tmp_path / "other.npz", x=np.ones(2))
    with pytest.raises(ValueError, match="not written by save_dataset"):
        hm.load_dataset(tmp_path / "other.npz")
    np.savez(tmp_path / "newer.npz", index=np.asarray(json.dumps({"format": 2})))
    with pytest.raises(ValueError, match="newer"):
        hm.load_dataset(tmp_path / "newer.npz")
    data = decay_dataset()
    bare = hm.Dataset(data.bucket_payloads, data.output_channel_names, data.covariate_names)
    with pytest.raises(ValueError, match="has no experiments"):
        hm.save_dataset(tmp_path / "bare.npz", bare)


def test_float64_data_read_in_float32_warns(tmp_path):
    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        ts = jnp.asarray([0.1, 0.2], dtype=jnp.float64)
        obs = hm.ChannelObs(ts=ts, values=ts)
        data = hm.make_dataset(
            [hm.make_experiment(channels={"conc": obs}, y0=[1.0])], output_channel_names=CHANNELS
        )
        hm.save_dataset(tmp_path / "d.npz", data)
        _assert_same(data, hm.load_dataset(tmp_path / "d.npz"))
    with pytest.warns(RuntimeWarning, match="float32"):
        loaded = hm.load_dataset(tmp_path / "d.npz")
    assert loaded.bucket_payloads[0].ts.dtype == jnp.float32
