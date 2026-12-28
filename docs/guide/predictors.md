# Predictors and bounds

A predictor is a callable Equinox module that maps an input array to an
output array. `MLPPredictor`, `KANPredictor` and `NeuralNPolynomial` ship
with the library. Subclass `Predictor` to add another family; see
[Custom predictors](/guide/custom-predictors).

Four leaf types cover most models:

| Leaf | Holds | Trained by default |
| --- | --- | --- |
| `Constant` | A fixed value | No |
| `Parameter` | A physical value with optional bounds | Yes |
| `BoundedPredictor` | A network from named inputs to a bounded physical output | Yes, except its scalers |
| `Frozen` | Any Equinox network, with the weights it was given | No |

## Constants and parameters

Read both through `.value`:

```python
import jaxhybridmodels as hm

omega = hm.Constant(1.0)
omega.value                                   # Array(1.)

scalar, vector = hm.Constant((1.0, [0.1, 0.2])).value
```

Lists become arrays. Tuples keep their nested structure with array leaves.

```python
rate = hm.Parameter(0.1, bounds=(0.0, None))
offset = hm.Parameter(0.0)                    # unbounded
kinetics = hm.Parameter([0.1, 0.02], bounds=[(0.0, None), (0.0, 1.0)])
k_ref = hm.Parameter(1e-3, bounds=(1e-6, 1e2), warp="log10")
```

The initial value is in physical units and must lie strictly inside its
bounds. Every bounds argument in the library (`Parameter(bounds=)`,
`BoundedPredictor(input_bounds=, output_bounds=)`, `BoundScaler(bounds)`)
reads the same way: one `(low, high)` pair applies to every element, and a
sequence of pairs applies per element in flattened order. The optimiser updates an unbounded latent
and `.value` maps it back, so the value never leaves its bounds. Tournament
restarts draw a fresh latent for each entry with two finite bounds, and
keep one-sided and unbounded entries as they are.

## Bounds

| Bounds | Output | Input |
| --- | --- | --- |
| `(low, high)` | `squash` onto the interval | `warp`, then inverse squash |
| `(low, None)` | `low + softplus(z / temperature)` | identity |
| `(low, None)`, `warp="log"` | `low + exp(z / temperature)` | identity |
| `(None, high)` | `high - softplus(z / temperature)` | identity |
| `(None, None)` or omitted | identity | identity |

`-inf` and `inf` mean the same as `None`. Finite bounds must be ordered.
On a box, log warps need a positive lower bound. With one bound, a log warp
acts on the distance from it, so any bound works. Unbounded values need the
linear warp.

A softplus is linear far from its bound, so a large one-sided value moves by
about the learning rate per Adam step: a rate of 5000 hardly trains. With
`warp="log"` each step is a relative change instead, at any size. Use it for
positive constants of unknown scale:
`hm.Parameter(5000.0, bounds=(0.0, None), warp="log")`. For an Arrhenius law,
fit `log A` rather than `A`, and better still centre the law at a reference
temperature inside the data: written as `A exp(-E / T)`, the prefactor and the
activation energy trade off almost perfectly, and a fit crawls along that ridge.
See [identifiability](/guide/uncertainty#without-sampling).

Cover the values the solver may meet, with a small margin. Use
`warp="log10"` when a positive quantity spans decades: across
`(1e-6, 1e2)` a linear warp puts the midpoint at 50, `log10` puts it at
`1e-2`. An input warp must also hold at runtime, so a `log10` input needs
strictly positive values even when they come from the ODE state.
[Recommendations](/guide/recommendations#bounds) covers choosing the box
and the squash.

## Bounded networks

`BoundedPredictor` composes three parts: `in_scaler` maps physical inputs to
latents, `inner` evaluates the network, and `out_scaler` maps its output
back to physical units. The short form builds both scalers from bound
pairs:

```python
import jax.numpy as jnp
import jax.random as jr

rate = hm.BoundedPredictor(
    inner=hm.MLPPredictor(in_size=2, out_size=1, width_size=16, depth=2, key=jr.key(0)),
    input_keys=("temperature_C", "supersaturation"),
    input_bounds=((0.0, 100.0), (0.0, 5.0)),
    output_bounds=(0.0, None),
)
```

Pass `in_scaler=hm.BoundScaler(...)` and `out_scaler=...` instead when you
need a non-default `squash` or `warp`.

A boxed input reaches the network through the inverse squash, a logit of its
position in the box. That map is not affine: it compresses the middle of the
box and stretches the edges. An input that sits on its bound, such as a
concentration starting at 0, therefore sees the largest sensitivity, so keep
the input box a little wider than the values the solver meets.

Outside its box an input continues linearly past the edge, so the network
still returns a value and raises nothing. That value is not an extrapolation of
anything the data showed: a network rate learned at 40 to 70 °C says nothing
reliable about 25 °C. See
[comparing with a mechanistic model](/guide/recommendations#compare-a-hybrid-with-a-mechanistic-model-out-of-sample).

Call it with a mapping or a rank-1 array:

```python
rate({"temperature_C": 20.0, "supersaturation": 1.5})   # selects and orders by input_keys
rate(jnp.array([20.0, 1.5]))                            # already in input_keys order
```

A mapping may carry extra keys; a missing key raises. The output is in
physical units: a scalar when there is one output bound, as here, else a
rank-1 array with one entry per output.

To evaluate over a grid, pass arrays to `evaluate_predictor`. Inputs are
broadcast against each other and the predictor is called once per point:

```python
temps = jnp.linspace(0.0, 100.0, 50)
hm.evaluate_predictor(rate, {"temperature_C": temps, "supersaturation": 1.5})   # [50]
hm.evaluate_predictor(
    rate, {"temperature_C": temps[:, None], "supersaturation": jnp.linspace(0.0, 5.0, 20)}
)                                                                                # [50, 20]
```

A network needs at least one input. For a trainable value with no inputs,
use `Parameter`.

## Saturation

Near the edge of a finite box the output squash flattens and its gradient
vanishes. `Objective(bound_penalty_weight=...)` charges `BoundedPredictor` leaves
for sitting there. `Parameter` leaves are not charged. See
[Penalties](/guide/penalties).

## Use a network you already trained

Read the weights with Equinox, wrap the network in `Frozen`, and pass it in. Any
callable `eqx.Module` works, whether or not this package made it:

```python
import equinox as eqx
import jax.random as jr

network = eqx.nn.MLP(2, 1, width_size=32, depth=2, key=jr.key(0))
network = eqx.tree_deserialise_leaves("rate.eqx", network)

predictors = {
    "rate": hm.BoundedPredictor(
        inner=hm.Frozen(network),
        input_keys=("temp", "conc"),
        input_bounds=[(280.0, 360.0), (0.0, 2.0)],
        output_bounds=(0.0, 5.0),
    ),
    "yield": hm.Parameter(0.5, bounds=(0.0, 1.0)),
}
```

Every fit now trains `yield` and leaves the network alone, restarts and ensemble
members included. The network must expect what `BoundedPredictor` feeds it, which is
the scaled inputs. If it was trained on raw inputs, make it an entry of its own,
`"rate": hm.Frozen(network)`, and call it in your vector field with an array.

To fine-tune only the last layer, wrap the others:

```python
partly = eqx.tree_at(lambda n: n.layers[0], network, replace_fn=hm.Frozen)
partly = eqx.tree_at(lambda n: n.layers[1], partly, replace_fn=hm.Frozen)
```

Put `frozen.module` back in place of `frozen` to train a network again. If it has
dropout or batch normalisation, call `eqx.nn.inference_mode` on it first.

## Training and saving

The default mask trains `Parameter` latents and network weights, and
freezes `Constant` values, `Frozen` networks and every `BoundScaler`. `fit(freeze=...)`
freezes more; see [Freezing leaves](/guide/training#freezing-leaves), and
[Saving and loading](/guide/serialization) for checkpoints.
