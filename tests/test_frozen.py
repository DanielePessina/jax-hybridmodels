"""``Frozen``: a network read with Equinox, used in a model, and never trained."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from _models import decay_dataset, make_model, network_model, simulate_network, temp_rate

import jaxhybridmodels as hm


def _network(seed: int) -> eqx.nn.MLP:
    return eqx.nn.MLP(1, 1, width_size=4, depth=1, activation=jnp.tanh, key=jr.key(seed))


def _model(inner: Any) -> hm.HybridModel:
    rate = hm.BoundedPredictor(
        inner=inner, input_keys=("temp",), input_bounds=(0.0, 2.0), output_bounds=(0.05, 3.0)
    )
    return make_model({"rate": rate, "offset": hm.Parameter(0.1)}, simulate_network)


def _weights(tree: Any) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(eqx.filter(tree, eqx.is_array))]


def _same(a: Any, b: Any) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(_weights(a), _weights(b), strict=True))


@pytest.fixture(scope="module")
def data() -> hm.Dataset:
    return decay_dataset(temp_rate)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory: pytest.TempPathFactory) -> eqx.nn.MLP:
    """Weights written and read with Equinox alone, into a network of other weights."""
    path = tmp_path_factory.mktemp("weights") / "rate.eqx"
    eqx.tree_serialise_leaves(path, _network(1))
    network = eqx.tree_deserialise_leaves(path, _network(2))
    assert _same(network, _network(1))
    return network


OPTAX = hm.OptaxTrainingConfig(
    phases=(hm.TrainingPhase(steps=5, lr=0.05),), restarts=2, restart_steps=2
)
EVOSAX = hm.EvosaxTrainingConfig(population_size=8, generations=3)


@pytest.mark.parametrize("config", [OPTAX, EVOSAX], ids=["optax-with-restarts", "evosax"])
def test_a_fit_moves_everything_but_the_frozen_network(data, loaded, config):
    model = _model(hm.Frozen(loaded))
    fitted = model.fit(data, config, key=jr.key(0), verbose=False).model
    assert _same(fitted.predictors["rate"], model.predictors["rate"])
    assert float(fitted.predictors["offset"].value) != pytest.approx(0.1)


def test_every_ensemble_member_keeps_the_frozen_network(data, loaded):
    model = _model(hm.Frozen(loaded))
    config = hm.OptaxTrainingConfig(phases=(hm.TrainingPhase(steps=3, lr=0.05),))
    members = model.fit_ensemble(data, config, key=jr.key(0), n_members=2, verbose=False)
    assert len(members) == 2
    assert all(_same(m.model.predictors["rate"].inner, loaded) for m in members)


def test_wrapping_changes_no_prediction(data, loaded):
    plain, frozen = _model(loaded).predict(data), _model(hm.Frozen(loaded)).predict(data)
    for a, b in zip(plain.buckets, frozen.buckets, strict=True):
        np.testing.assert_array_equal(a, b)


def test_one_layer_can_be_frozen_and_the_rest_fine_tuned(data, loaded):
    partly = eqx.tree_at(lambda n: n.layers[0], loaded, replace_fn=hm.Frozen)
    config = hm.OptaxTrainingConfig(phases=(hm.TrainingPhase(steps=3, lr=0.05),))
    fitted = _model(partly).fit(data, config, key=jr.key(0), verbose=False).model
    layers = fitted.predictors["rate"].inner.layers
    assert _same(layers[0], loaded.layers[0])
    assert not _same(layers[1], loaded.layers[1])


def test_a_model_with_a_frozen_network_reloads(loaded, tmp_path):
    hm.save(tmp_path / "run", _model(hm.Frozen(loaded)))
    run = hm.load(tmp_path / "run", like=_model(hm.Frozen(_network(5))))
    assert _same(run.model.predictors["rate"].inner, loaded)


def test_this_packages_predictors_can_be_frozen_whole():
    rate = network_model().predictors["rate"]
    model = make_model({"rate": hm.Frozen(rate), "offset": hm.Parameter(0.1)}, simulate_network)
    assert hm.count_trainable_params(model.predictors) == 1
    # A scaler inside stays fixed too, even when scalers train.
    mask = hm.trainable_mask(model.predictors, train_scalers=True)
    assert not any(jax.tree.leaves(mask["rate"]))


def test_sizes_come_from_the_network():
    scalar = eqx.nn.MLP("scalar", "scalar", 4, 1, key=jr.key(0))
    assert (hm.Frozen(scalar).in_size, hm.Frozen(scalar).out_size) == (None, None)
    assert (hm.Frozen(_network(0)).in_size, hm.Frozen(_network(0)).out_size) == (1, 1)
    with pytest.raises(ValueError, match="input dimension"):
        hm.BoundedPredictor(
            inner=hm.Frozen(_network(0)), input_keys=("a", "b"), output_bounds=(0, 1)
        )


@pytest.mark.parametrize("value", [1.0, jnp.ones(2), jnp.tanh, hm.Constant(1.0)])
def test_only_a_callable_module_can_be_frozen(value):
    with pytest.raises(TypeError, match="callable eqx.Module"):
        hm.Frozen(value)
