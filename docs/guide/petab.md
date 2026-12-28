# PEtab SciML problems

[PEtab](https://petab.readthedocs.io) is a file format for parameter estimation
problems: an SBML model plus tables of parameters, conditions, observables and
measurements. The [PEtab SciML](https://petab-sciml.readthedocs.io) extension adds
neural networks. A network can stand in a rate, set a parameter or an initial value,
or appear in an observable.

`load_petab` reads such a problem, so a model published for another tool can be
trained here and its results compared. It needs Python 3.12 and
`pip install "jax-hybridmodels[petab]"`.

```python
import jax

jax.config.update("jax_enable_x64", True)

import diffrax
import jaxhybridmodels as hm
from jaxhybridmodels.petab import load_petab

problem = load_petab(
    "problem.yaml",
    solver=hm.SolverConfig(solver=diffrax.Kvaerno3(), rtol=1e-8, atol=1e-8, max_steps=100_000),
)
problem.log_likelihood()  # at the nominal parameter values

result = problem.model.fit(
    problem.data,
    hm.OptaxTrainingConfig(steps=1000, lr=1e-3),
    key=jax.random.key(0),
    objective=problem.objective,
    trainable=problem.trainable,
)
problem.log_likelihood(result.model)
```

The SBML file is turned into Python code and run, so load files you trust.

PEtab does not name a solver. The default `SolverConfig()` is for problems that are
not stiff; many biochemical models are stiff and need an implicit solver, as above.
Turn x64 on before you compare a likelihood with a published value.

## What comes back

- `problem.model` is a `HybridModel`. Its `predictors` are keyed by PEtab id: a
  `Parameter` for each estimated number, a `Constant` for each fixed one, and a
  `GraphNetwork` for each network. Bounds come from the parameter table. If they are
  positive and span three decades or more, the parameter is searched on a log scale.
- `problem.data` is a `Dataset` with one experiment per PEtab experiment and one
  channel per observable. Repeated measurements go into further experiments under the
  same conditions, named `<experiment>#2` and so on.
- `problem.objective` is the negative log-likelihood, with PEtab's `normal`,
  `log-normal`, `laplace` or `log-laplace` noise.
- `problem.trainable` marks what the parameter table estimates, down to one layer or
  one array of a network. Pass it to `fit`. The default mask would also train weights
  that the problem holds fixed.

A noise level given by a formula or an estimated parameter becomes an extra output
channel, `<observable>.sd`, so predictions show it.

## Swap a network

The model looks a network up in `predictors` by name, so any callable that takes the
same input vector and returns the same number of outputs can replace it. Here a KAN
whose output stays between 0 and 5 takes the place of a two-input network:

```python
predictors = dict(problem.model.predictors)
predictors["net1"] = hm.BoundedPredictor(
    inner=hm.KANPredictor(in_size=2, out_size=1, hidden_widths=(4,), key=key),
    input_bounds=((0.0, 15.0), (0.0, 15.0)),
    output_bounds=(0.0, 5.0),
)
model = hm.HybridModel(
    predictors=predictors,
    simulate_fn=problem.model.simulate_fn,
    state_to_output=problem.model.state_to_output,
    output_channel_names=problem.model.output_channel_names,
    solver=problem.model.solver,
)
```

Leave `trainable` out when you fit it, or build a new mask, since the old one
describes the old network.

## Uncertainty

When every noise level is a number, `make_problem(model, data, noise_sd="data")` works
as in [Uncertainty](/guide/uncertainty). Otherwise pass the problem's own likelihood,
which reads the noise from the predictions:

```python
loss = problem.objective.loss
inference = hm.inference.make_problem(
    problem.model,
    problem.data,
    noise_sd={},
    log_likelihood=lambda predicted, bucket, noise: -loss(predicted, bucket),
)
```

## What is not read

These raise `UnsupportedPetabError`: SBML events, experiments with several periods or a
pre-equilibration, steady-state measurements, batch normalisation, and networks not
given as YAML. Priors and bounds on network weights are ignored with a warning.

Dropout layers are left out with a warning, as they are when a trained network is used.
Every other layer in the format is read: `Linear`, `Bilinear`, `Conv`, `ConvTranspose`,
`Flatten`, `LayerNorm`, `InstanceNorm` and the pooling layers, in 1, 2 or 3 dimensions.

## How it was checked

Of the 26 import problems in the
[PEtab SciML test suite](https://github.com/PEtab-dev/petab_sciml_testsuite), all load
and match the reference log-likelihoods and gradients within the suite's tolerances.

Layers were compared with PyTorch over strides, paddings, dilations and groups, and with
the suite's network cases that have weights and no dropout or batch normalisation.

Three problems from the PEtab SciML benchmark collection were compared at their nominal
parameters, with the solver converged:

| Problem | Published | Here |
| --- | --- | --- |
| Dandekar_Patterns2020 | -118.34925 | -118.34925 |
| Ko_NeurIPS2023 | -740.83653 | -740.88459 |
| Philipps_NPJSystBiolAppl2025 | -83.97549 | -83.94920 |

The Ko network uses `gelu`. PyTorch, whose names the format follows, computes it
exactly, and so does `load_petab`. With the `tanh` approximation instead, the result is
the published one to seven decimals. For Philipps, an explicit and an implicit solver
agree on the value here to six decimals. Solving at `rtol=1e-3` moves it by up to 0.016,
so a loose tolerance may explain part of the gap, but this has not been confirmed.

## Training from random starts

The same three problems were trained from 16 random starts each, never from the published
values. One schedule served all of them: 4000 Adam steps at a learning rate of 0.01, the
second half with cosine decay. The `single` plan fits whole trajectories throughout. The
`horizon` plan spends the same steps on the first tenth of each trajectory, then a quarter,
a half and all of it, with [`loss_horizon`](/guide/training).

Log-likelihood on the training data, where higher is better:

| Problem | Plan | Published | Best | Median | Reach published |
| --- | --- | --- | --- | --- | --- |
| Dandekar_Patterns2020 | horizon | -118.3 | -124.2 | -156.5 | 0 of 16 |
| Dandekar_Patterns2020 | single | -118.3 | -148.7 | -668.6 | 0 of 16 |
| Ko_NeurIPS2023 | horizon | -740.8 | -648.1 | -656.8 | 16 of 16 |
| Ko_NeurIPS2023 | single | -740.8 | -671.5 | -687.7 | 16 of 16 |
| Philipps_NPJSystBiolAppl2025 | horizon | -84.0 | -84.4 | -99.4 | 0 of 16 |
| Philipps_NPJSystBiolAppl2025 | single | -84.0 | -62.3 | -92.8 | 2 of 16 |

Log-likelihood on the held-out data, which chose neither the step nor the start:

| Problem | Plan | Published | Start with the best fit | Median start |
| --- | --- | --- | --- | --- |
| Dandekar_Patterns2020 | horizon | -30.4 | -42.9 | -80.1 |
| Dandekar_Patterns2020 | single | -30.4 | -29.7 | -233.5 |
| Ko_NeurIPS2023 | horizon | -271.8 | -1790.9 | -1264.9 |
| Ko_NeurIPS2023 | single | -271.8 | -819.1 | -718.6 |
| Philipps_NPJSystBiolAppl2025 | horizon | -28.4 | -217.3 | -51.7 |
| Philipps_NPJSystBiolAppl2025 | single | -28.4 | -4579.7 | -94.2 |

- A growing horizon helped on Dandekar and Ko, where its median and best starts both fit
  better. On Philipps it did not: plain training fit slightly better.
- No start reached the published fit on Dandekar. Every start passed it on Ko, whose
  authors say the published values are not an optimal fit.
- A better fit was often a worse prediction. The best fits on Ko and Philipps predict the
  held-out data far worse than the published values do, and nothing here guards against
  that. In practice, pass `validation=` to `fit`, or add a [penalty](/guide/penalties).
- The published Philipps values were picked by their score on the held-out data, so that
  comparison favours them.

This compares fits, not speed, and no other package was run. The script is
`benchmarks/petab_sciml.py` and every start is in `benchmarks/results`.
