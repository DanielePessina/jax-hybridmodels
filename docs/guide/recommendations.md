# Recommendations

Defaults that worked in the shipped examples. None are enforced.

## Bounds

### Centre the box on your guess

A fresh network outputs a latent near zero, which maps to the middle of the
output box. If the middle is physically absurd, the first solve can be so
stiff that it hits `max_steps` before training starts. A log10 nucleation
box of `(0, 15)` starts at `J ≈ 3e7` whatever the data say, about 600 times
below the `1.85e10` the [crystallisation example](/examples/crystallisation)
learns at 17 °C. Pick the
order of magnitude you would guess by hand and allow a few decades either
side, with `warp="log10"` if the box spans decades.

### Leave a margin on input boxes

Make input boxes slightly wider than the data, for example
`(13.0, 27.0)` for temperatures measured from 14 to 26 °C. The squash is
flattest at the edges, so a margin keeps the gradient usable across the
measured range.

Outside the box an input continues linearly and the network still returns a
value, with no warning. A network does not extrapolate past the data, so do not
read a prediction at a condition the data never reached, such as a storage
temperature below an accelerated study, from a network rate. Use a mechanistic
law there, compared out of sample as below.

### Zero the readout when the box is very wide

The last layer's random weights can still push the starting output far
from the middle of a wide box, such as the crystallisation example's
`LOG10_NUCLEATION_BOUNDS = (-6.5, 20.0)`. `with_zero_final_head()` on an
`MLPPredictor` or `KANPredictor` zeroes the last layer, so the initial
output is exactly the midpoint whatever the key. Hidden layers stay random.

```python
inner = hm.MLPPredictor(
    in_size=2, out_size=1, width_size=64, depth=1, activation="relu", key=key
).with_zero_final_head()
```

Use it when Diffrax reports `max_steps` on some seeds and not others.

### Pick the squash for how close to the edge you will sit

In float32, `squash="sigmoid"` loses its gradient at a latent of about
17, `"algebraic"` at about `3e3`, and `"softsign"` at about `1e7`.
`softsign` has a kink at the box midpoint, which solver steps cross often.
Use `sigmoid` by default and `algebraic` for a learned term inside a vector
field: those visit their bounds early in training, and a sigmoid can be
saturated before the rest of the model catches up.

## Solver

### Per-state `atol` when states span decades

Population-balance moments span about 18 decades, so one `atol` is wrong
for most of them. Pass one entry per state:

```python
solver = hm.SolverConfig(
    rtol=1e-4,
    atol=(1e3, 1e-2, 1e-6, 1e-10, 1e-14, 1e-5),   # about 9 decades below each state's scale
    max_steps=500_000,
)
```

`solver.diffeqsolve` and `solver.stepsize_controller()` convert the tuple
to the array Diffrax needs. A hand-built `PIDController` would not.

### Solver choice

`SolverConfig()` starts with `diffrax.Tsit5()`, `rtol=1e-5`, `atol=1e-7`,
4096 steps and `dt0=None`, which lets the controller choose the first step.
Switch to the implicit `diffrax.Kvaerno3()` when `Tsit5` keeps hitting
`max_steps`. `diffrax.Heun()` is cheap and fine for checking the wiring.

### Adjoint

The default `DirectAdjoint` keeps the whole forward pass in memory and its
compile time grows with `max_steps`. When a network runs inside the vector
field, memory usually runs out first; use
`adjoint=diffrax.RecursiveCheckpointAdjoint()`. `solver.diffeqsolve`
passes the adjoint on; a hand-written `diffrax.diffeqsolve` call must pass
`adjoint=solver.adjoint` itself.

### Fits that do not fit in memory

Every experiment of a bucket is solved at once by default. If that runs out of memory,
first change the adjoint as above, then cap how many are solved together:

```python
solver = hm.SolverConfig(batch_size=32)
```

This is not minibatching. The loss still covers the whole dataset, so the fit follows
the same path up to rounding, and it applies to validation, prediction and inference too.
It costs time: batches run one after another, and each is solved twice when a gradient
is needed. `hm.load` ignores a different `batch_size`, so a run can be reloaded on
another machine.

For an Evosax search, `EvosaxTrainingConfig(population_batch_size=16)` caps how many
candidates are evaluated together. The two settings combine.

### 64-bit floats for stiff problems

Enable x64 before anything else imports JAX:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

In float32, mass balance in the crystallisation model drifts within one
experiment, typically showing up as `mu0` going negative. The harmonic
oscillator does not need x64.

## Structuring predictors

### Direct rates or kinetic parameters

A rate can be a network of the conditions, emitting a bounded log-rate, or
a classical rate law with a few `Parameter`s. The network commits to no
mechanism. The rate law has a much smaller search space and fitted values
with physical meaning. The crystallisation examples show both:
[`train_kinetic.py`](/examples/crystallisation) trains networks with Optax,
and
[`train_crystallisation_mechanistic.py`](/examples/crystallisation-mechanistic)
fits four scalars with CMA-ES.

### Compare a hybrid with a mechanistic model out of sample

In-sample metrics favour the more flexible model: a network with hundreds of
weights fits the training runs better than a two-constant law even when the law
is right. Hold out whole conditions instead, for example leave one temperature
out, fit on the rest, and compare predictions on the held-out runs. Count the
parameters each model spends, and prefer the mechanistic law where it predicts
the held-out conditions as well, especially when you need to extrapolate.

For a positive rate spanning decades that is exactly zero below a threshold, warp
the output and gate it in the vector field:

```python
nucleation = hm.BoundedPredictor(
    inner=mlp, input_keys=("S",), input_bounds=(1.0, 3.0),
    output_bounds=(1e-12, 1e-2), output_warp="log10",
)
# In the vector field. Keep the gate outside the network, and its input warp linear,
# since both branches of jnp.where are evaluated.
rate = jnp.where(S > 1.0 + 1e-5, predictors["nucleation"]({"S": S}), 0.0)
```

### One input dict per step

Build one dict of inputs in the vector field and pass it to every
predictor. Each one takes the keys in its `input_keys` and ignores the
rest:

```python
inputs = {
    "temperature_C": covariates["temperature_C"],
    "supersaturation": y[CONC_IDX] / covariates["c_sat"],
}
log10_G = predictors["growth"](inputs)       # one output, so a scalar
log10_J = predictors["nucleation"](inputs)
```

Index vector covariates into named entries (`composition[0]`), or pass a
rank-1 array straight to a predictor that takes the whole vector.

## Training

Start with one phase, `OptaxTrainingConfig(steps=1000, lr=1e-3)`, for a model
with networks. Add a lower-rate phase when the loss plateaus, or a first phase
with `loss_horizon=0.5` when the tail of each trajectory diverges early on.

A model of a few `Parameter` scalars usually wants a larger rate: the shelf-life
and Arrhenius examples use `lr=0.05` for 1500 steps. Adam still stops short of
the maximum along a correlated direction, so finish a mechanistic fit with
`hm.inference.make_problem(model, data, log_prior=None, noise_sd="data").optimize()`,
which runs BFGS to the maximum likelihood.

Turn on restarts (`restarts=7, restart_steps=20`) when
`max_steps` errors appear on some seeds, or when several seeds all settle
at a poor loss.

Use Evosax for roughly 4 to 10 kinetic scalars, then refine with Optax.
See [Training](/guide/training#evosax-then-optax).

When channels differ in scale, plain MSE fits the largest and ignores the rest. Put
measurement variances in the data and use `Objective(loss="mle")`, which divides
each residual by them.

### Check the wiring with everything frozen

Freeze every network and count what is left. Only the `Parameter` scalars
should remain; anything more is training without your intent.

```python
from jaxhybridmodels.trainable import freeze_mask

mask = freeze_mask(model.predictors, hm.BoundedPredictor)
hm.count_trainable_params(model.predictors, mask=mask)
```

Adding `hm.Parameter` to the entries must bring the count to 0. `fit`
refuses a mask with nothing left to train, so the count is the check.

## Traps

### Guard the divisor, not the result

`jnp.where(d > eps, num / d, 0.0)` still computes `num / d` on the branch it
discards. That `inf` or `nan` reaches the gradient through `jnp.where`.
Replace the divisor first:

```python
safe_d = jnp.where(d > eps, d, 1.0)
result = jnp.where(d > eps, num / safe_d, 0.0)
```

The crystallisation example does this for `d43 = mu4 / mu3`. The same goes
for `log`: clip the argument, not the result.

### Missing channels

Every experiment must list every channel in `output_channel_names`. For a
channel that was not measured, pass an empty observation; it is masked
out of the loss. Do not pad with zeros, which would be fitted as data.

```python
channels["d43"] = hm.ChannelObs(ts=jnp.array([]), values=jnp.array([]))
```

`experiment_from_array` and `experiments_from_dataframe` do this for a
column that is all `NaN`.

### One time unit everywhere

Observation times, the `ts` that `simulate_fn` receives, and the rate
constants in the vector field must share a unit. If you convert inside the
vector field, say so in a comment.
