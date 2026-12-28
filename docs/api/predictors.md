# Predictors: Trainable Components

A predictor is an Equinox module with an `Array → Array` call signature. [`BoundedPredictor`](#boundedpredictor) composes an input scaler, an inner predictor, and an output scaler. Any PyTree of predictor modules is accepted; the conventional single-predictor container is `(predictor,)`.

## Quick links

- [`Predictor`](#predictor)
- [`BoundScaler`](#boundscaler)
- [`BoundedPredictor`](#boundedpredictor)
- [`Parameter`](#parameter)
- [`Constant`](#constant)
- [`Frozen`](#frozen)
- [`MLPPredictor`](#mlppredictor)
- [`KANPredictor`](#kanpredictor)
- [`NeuralNPolynomial`](#neuralnpolynomial)
- [`reinitialize`](#reinitialize)
- [`reinitialize_pytree`](#reinitialize_pytree)

---

<a id="predictor"></a>

### `Predictor`

<small>`from jaxhybridmodels.predictors import Predictor` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.Predictor`</small>

```python
Predictor() -> None
```

Abstract marker for a trainable ``Array -> Array`` module.

Carries no behaviour. It exists so the rest of the framework can say
"this leaf is a trainable function approximator" and so composition
wrappers have one type to accept. The base ``__call__`` raises.

To add your own family, subclass ``Predictor``, declare trainable
arrays as ordinary fields and hyperparameters as
``eqx.field(static=True)``, and implement
``__call__(self, x: Float[Array, "in"]) -> Float[Array, "out"]``.
Dynamic leaves must be JAX float arrays and static fields must be
JSON-encodable, so the module round-trips through
``eqx.tree_serialise_leaves``. Optionally implement
``reinitialized(self, *, key) -> Self`` to control how the
tournament restarts your weights; without it,
[`reinitialize`](/api/predictors#reinitialize) replaces every float leaf with a
standard-normal sample, which skews any considered init scheme.

Do not subclass to add bound handling or named inputs.
``BoundedPredictor`` supplies both by composition.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L73)</small>

---

<a id="boundscaler"></a>

### `BoundScaler`

<small>`from jaxhybridmodels.predictors import BoundScaler` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.BoundScaler`</small>

```python
BoundScaler(
    bounds: 'Any',
    *,
    squash: 'str' = 'sigmoid',
    temperature: 'Any' = 1.0,
    warp: 'str' = 'linear',
    edge_eps: 'float' = 0.001,
    saturation_knee: 'float | None' = None,
) -> None
```

Two-way map between a physical range ``[low, high]`` and an unbounded latent.

**Why this exists**

Physical quantities have ranges, and an ODE solver handed a value
outside one either fails or returns nonsense. An optimiser knows
none of that; it proposes whatever number lowers the loss. Clipping
the proposal is not usable, because a clip has exactly zero
derivative outside the range, so a parameter that leaves the box has
no gradient to pull it back. This scaler reparameterises instead: the
inner predictor reads and writes a *latent* value, any real number,
and the scaler squashes it into the physical range. An out-of-range
physical value has no latent, so there is nothing to clip.

**Vocabulary**

latent
    The unbounded real number the inner predictor works in. Written
    ``z`` below.
physical
    The value in the units the simulator uses. Always inside
    ``[low, high]``.
warp
    Decides what "halfway between the bounds" means. ``"linear"``
    puts the midpoint of ``(1e-6, 1e2)`` at 50 and collapses the
    eight-decade low end into a sliver; ``"log10"`` puts it at
    ``1e-2``. Bounds are declared in physical units either way.
    Name-keyed registry in ``transforms.py``.
squash
    The map from latent onto ``(0, 1)``, applied before the affine
    rescale onto the box. ``"sigmoid"`` (default), ``"algebraic"``,
    ``"softsign"``. Same module, ``SQUASHES``.
temperature
    Divides the latent before the squash. A larger ``T`` spreads the
    same box over a wider latent range, so the squash saturates more
    slowly. ``T = 1.0`` is the plain squash.
knee
    The ``saturation_knee`` field. Latent magnitude past which
    `saturation` starts charging. Derived per squash from
    one physical criterion, the outer 5% of the box.

**The two maps**

`to_latent` warps the physical value, normalises it to
``[0, 1]`` against the warped bounds, applies the squash inverse, and
multiplies by ``T``. `from_latent` inverts that. With the
default ``"linear"`` warp and ``"sigmoid"`` squash they read
``z = logit((x - low) / (high - low)) * T`` and
``x = low + (high - low) * sigmoid(z / T)``.

The round trip is the identity strictly inside the open box. Outside
a narrow band at the endpoints ``to_latent`` continues linearly (see
its docstring), so it deviates there rather than hitting a pole.

**The cost**

Bounds hold by construction; the price is gradient. The squash
derivative decays as ``|z|`` grows, so a predictor pinned against a
bound has little signal left to pull it back. Sigmoid's decay is
exponential and dies at ``z = 16.8`` in float32; ``"algebraic"`` and
``"softsign"`` decay polynomially and buy far more runway (numbers in
``transforms.py``). Runway alone is not enough, since escape time
still grows fast with ``|z|``. `saturation` charges the output
end for sitting deep in the squash, `input_violation` charges
the input end for arriving outside its box. Both are pure queries;
``__call__`` invokes neither.

``temperature`` is a dynamic leaf, frozen by the default training mask.
An explicit custom mask can opt into training it. The scaler
defines the activation shape and the inner predictor learns inside
it; a trainable ``T`` moves gradient between the two and tends to
slow convergence.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `bounds` | `tuple[tuple[float, float], ...]` | Per-component ``(low, high)`` pairs in physical units. Length sets the input/output dimension and the pairs apply elementwise to the last axis. The constructor also takes one bare pair, ``BoundScaler((270.0, 350.0))``, as a one-component scaler, which acts elementwise on an array of any shape. Use None or signed infinity for a missing endpoint. Finite pairs must satisfy ``low < high``. A fully open pair requires a linear warp; a one-sided pair also takes ``"log"`` or ``"log10"``, which then warps the distance from the bound. |
| `squash` | `str` | Static. Squash name, a key of ``SQUASHES``. Register your own with ``register_squash``. |
| `temperature` | `Array` | Scalar (or per-component) latent sharpness. ``T = 1.0`` recovers the plain squash and its inverse. |
| `warp` | `str` | Static. Warp name, a key of ``WARPS``. Register your own with ``register_warp``. |
| `warped_bounds` | `tuple[tuple[float, float], ...]` | Static. ``bounds`` pushed through the warp once at construction. Resolved eagerly so no call has to warp the edges under a trace. |
| `edge_eps` | `float` | Static. Half-width of the band at each end of ``[0, 1]`` outside which ``to_latent`` continues linearly instead of running into the squash inverse's pole. Also sets the continuation slope (roughly ``1 / edge_eps``). For a one-sided bound there is no unit interval, so it is a distance from the bound in the value's own units: ``to_latent`` is exact only beyond ``edge_eps`` of the edge. ``Parameter`` uses the exact inverse and is not affected. |
| `saturation_knee` | `float` | Static. The knee. Defaults to the squash's own value, which for sigmoid is ``2.944`` (``logit(0.95)``), the outer 5% of the box. Do not share one number across transforms: 2.944 is 12.7% from the bound on softsign, which would charge 2.7x too hard. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L258)</small>

<a id="boundscalerfrom_latent"></a>

#### `BoundScaler.from_latent()`

```python
from_latent(self, z: 'Array') -> 'Array'
```

Map a latent value back into the physical box ``[low, high]``.

Squash ``z / temperature`` into ``(0, 1)``, affine rescale onto the
warped box, then unwarp. The result is finite and inside the box for
any finite ``z``, so this direction needs no guard.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L731)</small>

<a id="boundscalerinput_violation"></a>

#### `BoundScaler.input_violation()`

```python
input_violation(self, x: 'Array') -> 'Array'
```

Scalar squared hinge on how far ``x`` fell outside ``bounds``.

Zero in value *and* gradient strictly inside the box, so adding it
to a loss never perturbs the feasible interior. Outside, it grows
quadratically in the width-normalised overshoot.

The push-back half of a pair: `to_latent` keeps the forward
pass finite and differentiable near the box, this term supplies a
restoring force that keeps working far outside it. Pure, so the
caller decides whether and where to pay for it.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L658)</small>

<a id="boundscalerlatent_at_position"></a>

#### `BoundScaler.latent_at_position()`

```python
latent_at_position(self, position: 'Array', i: 'int') -> 'Array'
```

The latent of component ``i`` whose `squash_position` is ``position``.

Its exact inverse. An unbounded component has no such map.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L586)</small>

<a id="boundscalersaturation"></a>

#### `BoundScaler.saturation()`

```python
saturation(self, z: 'Array') -> 'Array'
```

Scalar squared overshoot of ``|z / temperature|`` past ``saturation_knee``.

Measures how hard the output squash is pinned against its bound.
For sigmoid the knee is ``2.944``, where ``sigmoid(2.944) = 0.95``,
the outer 5% of the physical box on each side.

The argument is the latent, never the physical value it maps to.
``from_latent``'s derivative carries a ``sigma'(z / T)`` factor that
underflows to 0.0 past ``|z / T| ~ 17``, so a penalty written
against the physical output dies exactly where saturation is worst.
Reading ``|z| / T`` gives a gradient linear in the overshoot.

Reduced with ``mean``, not ``sum``, so one weight means the same for
a one-output and a six-output predictor.

Only a component with two finite bounds is charged. One with a single
bound is ``edge + softplus(z / T)``, which near its edge behaves like
``edge + exp(z / T)``, or exactly that under a log warp: a log
parametrisation whose relative slope stays 1, so a small value there
is not stuck and costs nothing.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L689)</small>

<a id="boundscalerscale_inputs"></a>

#### `BoundScaler.scale_inputs()`

```python
scale_inputs(self, x: 'Array') -> 'Array'
```

Normalise network inputs: finite intervals map to latent, open ones pass through.

A one-sided input bound says where the input may go, not what scale
it has, so the network sees such an input unchanged.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L740)</small>

<a id="boundscalersquash_position"></a>

#### `BoundScaler.squash_position()`

```python
squash_position(self, latent: 'Array') -> 'Array'
```

Where each latent sits between its bounds, on the squash's ``[0, 1]`` scale.

0 is the lower bound and 1 the upper. A value with two finite bounds
reads off its squash. One with one finite bound uses half the sigmoid
of its latent, which follows the value's gradient into the bound: 0 at
a lower bound, rising to 0.5 far from it (and 1 down to 0.5 for an
upper bound). The far side has no bound, so it stops at the middle and
never reads as one. An unbounded value is 0.5. Near 0 or 1 the
value's gradient vanishes, whatever its physical scale or warp: that
is what "pinned" means for inference.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L556)</small>

<a id="boundscalerto_latent"></a>

#### `BoundScaler.to_latent()`

```python
to_latent(self, x: 'Array') -> 'Array'
```

Map a physical value to its latent representative.

Warp ``x``, normalise it to ``[0, 1]`` against the warped bounds,
apply the squash inverse through
[`soft_inverse`](/api/penalties#soft_inverse), multiply by
``temperature``.

The squash inverse has a pole at each end of ``[0, 1]``, guarded by
a linear continuation rather than a hard ``jnp.clip``. A clip has
zero derivative outside the box, and since the guard sits mid-graph
that zero propagates to every upstream parameter. Predictor inputs
are often state-derived (supersaturation in the crystallisation
example), so a clipped input silently drops a real sensitivity from
the adjoint.

Inside ``[edge_eps, 1 - edge_eps]`` the map is exactly the plain
inverse in value and derivative. Outside it continues linearly at
the inverse's slope at the crossing: finite values, non-zero
constant gradient, and a C^1 join so an adaptive step controller
sees no kink.

The continuation reports direction, not magnitude. Pair it with
`input_violation` when an input can leave its box.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L602)</small>

---

<a id="boundedpredictor"></a>

### `BoundedPredictor`

<small>`from jaxhybridmodels.predictors import BoundedPredictor` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.BoundedPredictor`</small>

```python
BoundedPredictor(
    *,
    inner: 'Predictor',
    in_scaler: 'BoundScaler | None' = None,
    out_scaler: 'BoundScaler | None' = None,
    input_keys: 'tuple[str, ...] | None' = None,
    input_bounds: 'Any' = None,
    output_bounds: 'Any' = None,
    input_warp: 'str' = 'linear',
    output_warp: 'str' = 'linear',
) -> None
```

A network in physical units, built from an inner network that never sees a bound.

This is the thing a user's vector field calls. It takes named inputs
in physical units, returns an output in physical units, and keeps
the output inside its declared range.

**Three stages**

1. **Normalise the input.** ``in_scaler.scale_inputs`` maps each boxed
   input from its physical range onto an unbounded latent through the
   inverse squash, a logit of its position in the box, so the network
   sees the same scale whether the input was a temperature in the tens
   or a concentration in the thousandths. The map is not affine: it
   compresses the middle of the box and stretches the edges, so an
   input sitting on its bound (a concentration starting at 0) has the
   largest sensitivity. Inputs with an open bound pass through
   unchanged. ``input_warp`` is one setting for every input, and a
   fully open input under a log warp is refused, though it would pass
   through: give it a one-sided bound, such as ``(0, None)``, or keep
   ``input_warp="linear"``.
2. **Run the network.** The trainable ``inner`` ``Predictor`` maps
   latent to latent. It is handed no bound information at all.
3. **Squash the output.** ``out_scaler.from_latent`` maps the
   network's unbounded output into the physical output range.

The network is better off never seeing a bound. Given one it would
have to enforce the range itself, with either a clip (zero gradient
outside, so a parameter that leaves cannot come back) or a final
squash it would have to learn to aim. Moving the squash into
``out_scaler`` makes an out-of-range output unrepresentable, leaves
``inner`` free to be any ``Array -> Array`` function, and lets the
same network be reused under different bounds.

For a single trainable number or array with no inputs, use
[`Parameter`](/api/predictors#parameter). For a fixed value, use [`Constant`](/api/predictors#constant).

**Calling it**

The user builds predictor inputs in the vector field by mixing
constant covariates with state-derived or exogenous time-dependent
values (CONTEXT.md, "Predictor inputs"). ``__call__`` accepts:

- A mapping from name to value. Extra keys are allowed; only the subset named
  in ``self.input_keys`` is pulled, in declared order. A missing key
  raises ``KeyError``.
- An array, rank-1 of length ``len(input_keys)``, shape-checked.

It returns a scalar ``()`` when there is one output bound, else a
rank-1 ``[n_out]`` array. To evaluate over a grid of inputs, use
[`evaluate_predictor`](/api/prediction#evaluate_predictor).

**Construction**

Give the scalers either as ``in_scaler`` / ``out_scaler`` instances or
as ``input_bounds`` / ``output_bounds`` pairs (None for a missing
endpoint; one pair broadcasts to every component). Sizes not fixed by
the bounds come from ``input_keys`` or ``inner.in_size`` /
``inner.out_size``. ``input_warp`` and ``output_warp`` set the warp of
a scaler built from bounds, such as ``output_warp="log10"`` for a rate
spanning decades; for a different squash, pass a ``BoundScaler``. At
least one input is required: a zero-input network has no training
signal, and that case is a ``Parameter``.
Omitting ``input_keys`` auto-fills ``("x1", ..., "xN")``, so a saved
predictor always describes its own input contract.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `input_keys` | `tuple[str, ...]` | Static. Declared order of the physical-units inputs; one entry per ``in_scaler.bounds`` row. Drives subset extraction when ``__call__`` receives a dict. |
| `in_scaler` | `BoundScaler` | Maps physical-space inputs into the inner network's latent space. |
| `inner` | `Predictor` | Trainable Array -> Array module operating in latent space. |
| `out_scaler` | `BoundScaler` | Maps the inner network's latent output back to physical units. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L862)</small>

<a id="boundedpredictorreinitialized"></a>

#### `BoundedPredictor.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'BoundedPredictor'
```

Re-initialise ``inner`` only, leaving both scalers untouched.

Without this method, ``reinitialize`` takes its generic
branch and replaces every inexact leaf, ``BoundScaler.temperature``
included, with a sample from ``N(0, 1)``. A temperature near zero
or negative inverts and blows up both ``to_latent`` and
``from_latent``.

Delegating to the free function also restores the inner predictor's
own init scheme rather than leaf-level normal sampling. The scalers
hold bound geometry, not learned state, so a restart has no reason
to touch them.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L1067)</small>

---

<a id="parameter"></a>

### `Parameter`

<small>`from jaxhybridmodels.predictors import Parameter` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.Parameter`</small>

```python
Parameter(
    value: 'Any',
    bounds: 'Any' = None,
    *,
    squash: 'str' = 'sigmoid',
    warp: 'str' = 'linear',
) -> None
```

A trainable physical scalar or array, read through ``.value``.

The optimiser updates ``latent``. ``.value`` maps it through ``scaler``
into physical units, so the value respects ``bounds`` at every step
without clipping.

**Parameters**

| Parameter | Type | Description |
| --- | --- | --- |
| `value` |  | Initial physical value: a scalar or an array of any shape. Must be finite and strictly inside its bounds. |
| `bounds` |  | One ``(low, high)`` pair shared by every element, or one pair per element in flattened order. None for a missing endpoint. Omit for an unbounded value. Two finite endpoints use the ``squash``. One endpoint puts the distance from it through softplus, or ``exp`` under ``warp="log"`` (``10 **`` under ``"log10"``). |
| `squash, warp` |  | Passed to [`BoundScaler`](/api/predictors#boundscaler). ``warp="log10"`` suits rate constants that span decades. With two finite bounds it warps the value and needs them positive; with one it warps the distance from the edge, as ``"log"`` does. |

**Examples**

::

    rate = Parameter(0.1, bounds=(0.0, None))
    rate.value  # Array(0.1)

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L760)</small>

<a id="parameterreinitialized"></a>

#### `Parameter.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'Parameter'
```

Draw a fresh standard-normal latent for each element with two finite bounds.

A standard-normal latent lands across the middle of a finite box,
which is a fair random restart. An element without two finite
bounds keeps its value: its latent is the value itself, or a
softplus (or log) distance from one endpoint, so a standard-normal draw
would replace a rate of 5000 with something near 1 and lose the
starting value the user chose. The scaler is left untouched.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L840)</small>

<a id="parametervalue"></a>

#### `Parameter.value`

Current value in physical units, with the shape given at construction.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L835)</small>

---

<a id="constant"></a>

### `Constant`

<small>`from jaxhybridmodels.predictors import Constant` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.Constant`</small>

```python
Constant(value: 'Any') -> 'None'
```

Fixed physical values, read through ``.value``.

Lists become arrays; tuples keep their structure and numeric leaves
become JAX arrays. The default training mask and tournament restarts
leave constants unchanged.

**Examples**

::

    damping = Constant(0.0)
    damping.value  # Array(0.)

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L146)</small>

<a id="constantreinitialized"></a>

#### `Constant.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'Constant'
```

Keep fixed values unchanged when restarting a model.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L171)</small>

---

<a id="frozen"></a>

### `Frozen`

<small>`from jaxhybridmodels.predictors import Frozen` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.Frozen`</small>

```python
Frozen(module: 'Any') -> 'None'
```

A network that is part of the model but is not trained.

Wraps any callable ``eqx.Module``: one of this package's predictors, or a
plain Equinox network trained elsewhere and read with Equinox's own
functions. Calling it calls the network. The default training mask and
restarts leave every weight as it was given, as they do for
[`Constant`](/api/predictors#constant), so there is no ``freeze=`` to remember at each fit.

It goes wherever a predictor does: as an entry of ``predictors``, as the
``inner`` of a [`BoundedPredictor`](/api/predictors#boundedpredictor), or around one layer of a larger
network, to fine-tune the rest. To train it again, put ``frozen.module``
back in its place.

A network with dropout or batch normalisation needs
``eqx.nn.inference_mode`` before it is wrapped.

**Examples**

::

    network = eqx.nn.MLP(2, 1, width_size=32, depth=2, key=key)
    network = eqx.tree_deserialise_leaves("rate.eqx", network)
    rate = BoundedPredictor(
        inner=Frozen(network),
        input_keys=("temp", "conc"),
        input_bounds=[(280.0, 360.0), (0.0, 2.0)],
        output_bounds=(0.0, 5.0),
    )

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L176)</small>

<a id="frozenin_size"></a>

#### `Frozen.in_size`

The network's own ``in_size``, or None when it does not say.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L220)</small>

<a id="frozenout_size"></a>

#### `Frozen.out_size`

The network's own ``out_size``, or None when it does not say.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L225)</small>

<a id="frozenreinitialized"></a>

#### `Frozen.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'Frozen'
```

Keep the weights unchanged when restarting a model.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L230)</small>

---

<a id="mlppredictor"></a>

### `MLPPredictor`

<small>`from jaxhybridmodels.predictors import MLPPredictor` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.MLPPredictor`</small>

```python
MLPPredictor(
    *,
    in_size: 'int',
    out_size: 'int',
    width_size: 'int',
    depth: 'int',
    key: 'Array',
    activation: 'str' = 'tanh',
) -> None
```

Multi-layer perceptron ``Float[Array, "in_size"] -> Float[Array, "out_size"]``.

Thin wrapper around ``eqx.nn.MLP`` exposing the constructor hyperparameters
as static fields (so they survive serialisation and tournament re-init).
Only the inner ``mlp`` field carries trainable weights; the rest is metadata.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `mlp` | `eqx.nn.MLP` | The actual trainable network; weights and biases are inexact-array leaves picked up by ``default_trainable``. |
| `in_size, out_size` | `int` | Input / output dimensionality (static). |
| `width_size, depth` | `int` | Hidden width and number of hidden layers (static). |
| `activation` | `str` | Key into ``_ACTIVATION_MAP``; stored as a string rather than the callable so the module is JSON-serialisable. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/mlp.py#L47)</small>

<a id="mlppredictorreinitialized"></a>

#### `MLPPredictor.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'MLPPredictor'
```

Return a fresh ``MLPPredictor`` with the same architecture, new weights.

The re-init protocol consumed by [`reinitialize`](/api/predictors#reinitialize) and
by the tournament when it restarts a stalled attempt.
Re-instantiating beats reinitialising leaves in place because
``eqx.nn.MLP`` owns its per-layer init (weights and biases
uniform in +-1/sqrt(fan_in)), which leaf-level normal sampling
would replace with a badly scaled scheme.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/mlp.py#L115)</small>

<a id="mlppredictorwith_zero_final_head"></a>

#### `MLPPredictor.with_zero_final_head()`

```python
with_zero_final_head(self) -> 'MLPPredictor'
```

Return a copy whose final ``Linear`` layer's weight and bias are zero.

Hidden layers keep their uniform init, so the feature
transformation stays non-degenerate; only the readout is zeroed.
Inside a ``BoundedPredictor`` the resulting zero latent maps
through ``out_scaler.from_latent(0)`` to the midpoint of the box in
warped space, the same start whatever the key. That is the
arithmetic midpoint under a linear warp and the geometric mean
under ``log`` or ``log10``. For a one-sided bound it is
``edge + log 2`` under a linear warp and ``edge + 1`` under ``log``.
A fixed start matters when rate bounds span decades, where an
unlucky readout draw can stall the solver on step one.

Structurally identical predictor; only the trailing
``eqx.nn.Linear``'s ``weight`` and ``bias`` change.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/mlp.py#L134)</small>

---

<a id="kanpredictor"></a>

### `KANPredictor`

<small>`from jaxhybridmodels.predictors import KANPredictor` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.KANPredictor`</small>

```python
KANPredictor(
    *,
    in_size: 'int',
    out_size: 'int',
    hidden_widths: 'tuple[int, ...]' = (8,),
    grid_size: 'int' = 5,
    basis: 'str' = 'spline',
    grid_range: 'tuple[float, float]' = (-3.0, 3.0),
    key: 'Array',
) -> None
```

Kolmogorov-Arnold network ``Float[Array, "in_size"] -> Float[Array, "out_size"]``.

A KAN learns a B-spline expansion on each edge instead of a weight matrix
per layer. Only ``layers`` carries trainable weights; the rest is metadata.

**Attributes**

| Field | Type | Description |
| --- | --- | --- |
| `layers` | `tuple` | One spline layer per consecutive pair of widths, holding the arrays ``bias``, ``c_basis``, ``c_res`` and ``c_spl``. |
| `in_size, out_size` | `int` | Input / output dimensionality (static). |
| `hidden_widths` | `tuple[int, ...]` | Widths of the hidden KAN layers in order (static). Empty for a single layer from ``in_size`` to ``out_size``. |
| `grid_size` | `int` | Number of spline grid intervals (static). |
| `basis` | `str` | ``"spline"`` or ``"base"`` (static). Both compute the same function; the second name is kept so existing code still runs. |
| `grid_range` | `tuple[float, float]` | The input interval the spline grid covers (static). The basis sums to 1 inside it and fades to 0 a few grid cells outside, leaving only the silu residual. Inside a ``BoundedPredictor`` a boxed input arrives as a logit, which reaches about +-2.9 for the inner 90% of the box, and the default ``(-3, 3)`` covers that. A KAN fed inputs already in ``[-1, 1]``, outside a ``BoundedPredictor``, fits better with ``(-1, 1)``, where its grid cells are three times finer. |

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/kan.py#L123)</small>

<a id="kanpredictorreinitialized"></a>

#### `KANPredictor.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'KANPredictor'
```

Return a same-architecture KANPredictor with freshly initialised parameters.

The re-init protocol used by the tournament. Building a new
``KANPredictor`` keeps the per-layer init of ``__init__``, which
leaf-level normal sampling would replace with a badly scaled scheme.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/kan.py#L208)</small>

<a id="kanpredictorwith_zero_final_head"></a>

#### `KANPredictor.with_zero_final_head()`

```python
with_zero_final_head(self) -> 'KANPredictor'
```

Return a copy whose final KAN layer's parameters are all zero.

Zeroing the readout layer's four trainable arrays makes it produce
``zeros(out_size)`` for any input, which inside a
``BoundedPredictor`` maps to the midpoint of the box in warped space:
the geometric mean under a ``log`` warp, and ``edge + log 2`` for a
one-sided bound under a linear warp (see
[`MLPPredictor.with_zero_final_head`](/api/predictors#mlppredictorwith_zero_final_head)).

Earlier layers keep their init, so the feature transformation stays
non-degenerate. Same intent as
[`MLPPredictor.with_zero_final_head`](/api/predictors#mlppredictorwith_zero_final_head) over a different
parameterisation.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/kan.py#L225)</small>

---

<a id="neuralnpolynomial"></a>

### `NeuralNPolynomial`

<small>`from jaxhybridmodels.predictors import NeuralNPolynomial` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.NeuralNPolynomial`</small>

```python
NeuralNPolynomial(
    *,
    coeff_net: 'Predictor',
    exponents: 'tuple[float, ...]',
    in_size: 'int',
    out_size: 'int',
) -> None
```

Polynomial-in-``sum(x)`` whose coefficients come from ``coeff_net``.

Pure composition wrapper. Only the inner ``coeff_net`` is trainable;
``exponents`` (non-empty), ``in_size`` and ``out_size`` are static
metadata, so only the inner network's float leaves reach the binary
checkpoint.

**Coefficient layout**

``coeff_net(x)`` must produce a flat ``[out_size * len(exponents)]``
vector, validated at construction. ``__call__`` reshapes it row-major
to ``[out_size, len(exponents)]``, so row ``o`` holds the coefficients
for output channel ``o``.

**Example**

A 3-term quadratic with two output channels backed by an MLP::

    coeff_net = MLPPredictor(in_size=3, out_size=6, width_size=8,
                             depth=2, activation="tanh", key=key)
    npoly = NeuralNPolynomial(coeff_net=coeff_net,
                              exponents=(0.0, 1.0, 2.0),
                              in_size=3, out_size=2)

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/neural_npoly.py#L48)</small>

<a id="neuralnpolynomialreinitialized"></a>

#### `NeuralNPolynomial.reinitialized()`

```python
reinitialized(self, *, key: 'Array') -> 'NeuralNPolynomial'
```

Re-initialise the inner ``coeff_net``; keep the polynomial structure.

Calls straight through to [`reinitialize`](/api/predictors#reinitialize), which
prefers the inner predictor's own ``reinitialized`` and falls
back to elementwise sampling only when it offers no scheme.
``exponents``, ``in_size`` and ``out_size`` are static.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/neural_npoly.py#L139)</small>

---

<a id="reinitialize"></a>

### `reinitialize()`

<small>`from jaxhybridmodels.predictors import reinitialize` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.reinitialize`</small>

```python
reinitialize(predictor: 'eqx.Module', *, key: 'Array') -> 'eqx.Module'
```

Return a fresh copy of ``predictor`` with its float leaves re-initialised.

Single-Module helper. If ``predictor`` implements
``reinitialized`` (a ``self -> key -> self`` method for classes
that want their own re-init scheme, such as a KAN that has to rebuild
its grid), this delegates to it. Otherwise every inexact-array leaf is
replaced with a standard-normal sample of matching shape and dtype.

For a *pytree* of predictors, the convention at the ``simulate_fn``
boundary, use [`reinitialize_pytree`](/api/predictors#reinitialize_pytree).

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L1088)</small>

---

<a id="reinitialize_pytree"></a>

### `reinitialize_pytree()`

<small>`from jaxhybridmodels.predictors import reinitialize_pytree` &nbsp;·&nbsp; also re-exported as `jaxhybridmodels.reinitialize_pytree`</small>

```python
reinitialize_pytree(predictors: 'Any', *, key: 'Array') -> 'Any'
```

Per-``eqx.Module``-leaf re-initialisation across a ``predictors`` pytree.

Used by the training tournament to escape bad initial weights: when
an attempt diverges or stalls, the loop draws a fresh per-attempt key,
calls this, and restarts. Each ``eqx.Module`` leaf gets its own
independent subkey, so identical-shape siblings re-init differently.

Subkeys are handed out in traversal order, which is enough because the
pytree shape is fixed across re-inits within one run. Path-derived
subkeys would be path-stable at the cost of a hash per leaf.

Accepts any pytree shape ``jax.tree_util`` can walk, including a bare
``eqx.Module``. Returns a structurally identical pytree with fresh
weights on every unit it finds. A unit is a ``Predictor``, a module with
its own ``reinitialized``, or a module holding neither, such as an
``eqx.nn.MLP``. A plain container module of predictors is walked into,
as a dict is, so a ``Parameter`` inside it keeps its own rule: only
boxed entries are redrawn.

<small>[Source](https://github.com/DanielePessina/jax-hybridmodels/blob/main/src/jaxhybridmodels/predictors/base.py#L1131)</small>
