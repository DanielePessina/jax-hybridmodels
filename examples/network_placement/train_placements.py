"""One reactor, five places to put a network, one training call.

A batch reactor turns A into B. Four pieces describe it: how much active A the
charge holds, a rate constant that depends on temperature, a saturating rate
law, and a sensor that reads A nonlinearly. Each model below knows all of
them except the piece its network replaces::

    neural_ode     the whole right-hand side
    rate_law       the rate, inside a known mass balance
    parameter      the rate constant, from temperature, before the solve
    initial_state  the active A at the start, from the age of the charge
    sensor         the reading, from the state

Every model is fitted by the same call to the same runs and scored on runs it
never saw. Run it with::

    uv run python examples/network_placement/train_placements.py
"""

from __future__ import annotations

import argparse
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

import jaxhybridmodels as hm

CHANNELS = ("signal", "B")
NOISE = 0.01


# region physics
def rate_constant(temp: Any) -> Any:
    return 0.8 * jnp.exp(1.2 * (temp - 1.0))


def rate_law(k: Any, a: Any) -> Any:
    return k * a / (0.5 + a)


def active_fraction(age: Any) -> Any:
    return jnp.exp(-0.5 * age)


def sensor(a: Any) -> Any:
    return a / (1.0 + 0.4 * a)


# endregion physics


def network(key: Array, inputs: dict[str, tuple[float, float]], *outputs: tuple[float, float]):
    """A small bounded network, zeroed so it starts at the middle of its output box."""
    inner = hm.MLPPredictor(
        in_size=len(inputs), out_size=len(outputs), width_size=16, depth=2, key=key
    ).with_zero_final_head()
    return hm.BoundedPredictor(
        inner=inner,
        input_keys=tuple(inputs),
        input_bounds=tuple(inputs.values()),
        output_bounds=outputs,
    )


A_BOX, TEMP_BOX, AGE_BOX = (-0.1, 2.2), (0.4, 1.6), (-0.1, 1.6)


# region placements
def mass_balance(rate: Array) -> Array:
    return jnp.stack([-rate, rate])


def known_field(t: Any, y: Array, predictors: Any, covariates: Any) -> Array:
    return mass_balance(rate_law(rate_constant(covariates["temp"]), y[0]))


def known_start(y0: Array, predictors: Any, covariates: Any) -> Array:
    return y0.at[0].multiply(active_fraction(covariates["age"]))


def known_sensor(state: Array) -> Array:
    return state.at[:, 0].set(sensor(state[:, 0]))


def build(placement: str, key: Array) -> hm.HybridModel:
    """The reactor with one piece replaced by a network."""
    field, start, output = known_field, known_start, known_sensor

    if placement == "neural_ode":
        net = network(key, {"a": A_BOX, "b": A_BOX, "temp": TEMP_BOX}, (-3.0, 3.0), (-3.0, 3.0))

        def field(t, y, predictors, covariates):
            return predictors["net"]({"a": y[0], "b": y[1], "temp": covariates["temp"]})

    elif placement == "rate_law":
        net = network(key, {"a": A_BOX, "temp": TEMP_BOX}, (0.0, 3.0))

        def field(t, y, predictors, covariates):
            # Times y[0], so the reaction stops when A runs out whatever the network says.
            net_rate = predictors["net"]({"a": y[0], "temp": covariates["temp"]})
            return mass_balance(y[0] * net_rate)

    elif placement == "parameter":
        net = network(key, {"temp": TEMP_BOX}, (0.0, 3.0))

        def field(t, y, predictors, covariates):
            return mass_balance(rate_law(predictors["net"]({"temp": covariates["temp"]}), y[0]))

    elif placement == "initial_state":
        net = network(key, {"age": AGE_BOX}, (0.0, 1.0))

        def start(y0, predictors, covariates):
            return y0.at[0].multiply(predictors["net"]({"age": covariates["age"]}))

    elif placement == "sensor":
        net = network(key, {"a": A_BOX}, (0.0, 2.0))

        def output(state, *, predictors):
            reading = jax.vmap(lambda a: predictors["net"]({"a": a}))(state[:, 0])
            return state.at[:, 0].set(reading)

    else:
        raise ValueError(f"unknown placement {placement!r}")

    return hm.HybridModel.from_vector_field(
        vector_field=field,
        predictors={"net": net},
        initial_state_fn=start,
        state_to_output=output,
        output_channel_names=CHANNELS,
    )


# endregion placements

PLACEMENTS = ("neural_ode", "rate_law", "parameter", "initial_state", "sensor")


def make_runs(key: Array) -> tuple[list[hm.Experiment], list[hm.Experiment]]:
    """Noisy training runs, and clean held-out runs at conditions in between."""
    truth = hm.HybridModel.from_vector_field(
        vector_field=known_field,
        predictors={},
        initial_state_fn=known_start,
        state_to_output=known_sensor,
        output_channel_names=CHANNELS,
    )
    ts = jnp.linspace(0.0, 4.0, 13)

    def run(name: str, charge: float, temp: float, age: float, noise: Array) -> hm.Experiment:
        conditions: dict[str, float | Array] = {"temp": temp, "age": age}
        clean = truth.simulate(ts=ts, y0=[charge, 0.0], covariates=conditions)
        values = np.stack([clean.outputs[c] for c in CHANNELS], axis=1) + noise
        return hm.experiment_from_array(
            ts=ts,
            values=values,
            channel_names=CHANNELS,
            covariates=conditions,
            y0=[charge, 0.0],
            exp_id=name,
        )

    # Sixteen runs, each at its own temperature and age.
    temps = np.linspace(0.5, 1.5, 16)
    ages = np.linspace(0.0, 1.5, 16)[(7 * np.arange(16)) % 16]
    charges = np.tile([1.0, 2.0], 8)
    grid = list(zip(charges.tolist(), temps.tolist(), ages.tolist(), strict=True))
    keys = jr.split(key, len(grid))
    train = [
        run(f"train{i}", *conditions, NOISE * jr.normal(k, (ts.size, 2)))
        for i, (conditions, k) in enumerate(zip(grid, keys, strict=True))
    ]
    between = [(1.5, 0.75, 0.4), (1.5, 1.25, 1.1), (1.2, 0.9, 1.2), (1.8, 1.4, 0.3)]
    held_out = [run(f"test{i}", *c, jnp.zeros((ts.size, 2))) for i, c in enumerate(between)]
    return train, held_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    k_data, k_init, k_fit = jr.split(jr.key(args.seed), 3)
    train, held_out = make_runs(k_data)

    print(f"{'network replaces':<16}{'weights':>9}{'held-out RMSE':>28}")
    print(f"{'':<25}{'signal':>14}{'B':>14}")
    # region fit
    config = hm.OptaxTrainingConfig(steps=args.steps, lr=1e-2)
    for placement in PLACEMENTS:
        model = build(placement, k_init)
        fitted = model.fit(train, config, key=k_fit, verbose=False).model
        scores = hm.compute_metrics(fitted.predict(held_out))
        # endregion fit
        weights = hm.count_trainable_params(model.predictors)
        print(f"{placement:<16}{weights:>9}{scores['signal'].rmse:>14.4f}{scores['B'].rmse:>14.4f}")


if __name__ == "__main__":
    main()
