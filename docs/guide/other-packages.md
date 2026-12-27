# Other packages

The predictors are an Equinox pytree and the model is a pure JAX function, so most
JAX tools work on them directly. This page shows the two joins that need a little code:
running a model over many inputs, and putting a symbolic expression in a network's place.

## Sensitivity analysis and design

Packages for sensitivity analysis, experiment design or black-box optimisation hand
you a table of inputs and want a table of outputs. `HybridModel.sweep` does that in
one compiled call. With [jaxgsa](https://github.com/DanielePessina/jaxgsa):

```python
import jaxgsa

problem = jaxgsa.Problem(names=["rate", "temperature"], bounds=[(0.1, 2.0), (280.0, 340.0)])
design = jaxgsa.sobol.sample(problem, n_samples=4096, seed=0)

outputs = model.sweep(dict(zip(problem.names, design.samples.T)), experiment)   # [n, T, D]
result = jaxgsa.sobol.analyze(design, outputs, on_invalid="drop")
result.ST   # total-order index of each input, for every time and channel
```

A name is the path of a `Parameter` or `Constant`, as `model.named_values()` prints it,
or a covariate. Values are in physical units. `experiment` supplies everything that is
not swept; without one, pass `ts=`, `y0=` and `covariates=` as for `simulate`.

A run whose solve fails comes back as `nan` and does not stop the others, which is
what `on_invalid="drop"` is for. If `n` runs do not fit in memory together, set
`batch_size=`.

An index describes the ranges you chose, not the data. To ask what the data say about a
parameter, use [Uncertainty](/guide/uncertainty).

## From a network to a formula

Once a network has learned a rate, symbolic regression can look for a formula that
matches it. Sample the network, search, then put the formula back and refit its
constants inside the ODE. The last step matters: the constants were fitted to the
network, not to the data.

Sample the network over the inputs the data reached:

```python
inputs = {"conc": conc_samples, "temperature": temperature_samples}
rates = hm.evaluate_predictor(result.model.predictors["rate"], inputs)
```

Search with [PySR](https://github.com/MilesCranmer/PySR), which returns a SymPy
expression:

```python
from pysr import PySRRegressor

search = PySRRegressor(binary_operators=["+", "*"], unary_operators=["exp"])
search.fit(np.column_stack(list(inputs.values())), rates, variable_names=list(inputs))
expression = search.sympy()
```

Turn it into an Equinox module with
[sympy2jax](https://github.com/patrick-kidger/sympy2jax), whose constants are ordinary
trainable arrays:

```python
import sympy2jax


class Formula(eqx.Module):
    expression: sympy2jax.SymbolicModule
    names: tuple[str, ...] = eqx.field(static=True)

    def __call__(self, inputs):
        return self.expression(**{name: inputs[name] for name in self.names})


formula = Formula(
    sympy2jax.SymbolicModule(expression),
    tuple(str(symbol) for symbol in expression.free_symbols),
)
model = result.model.with_predictors({**result.model.predictors, "rate": formula})
refit = model.fit(data, config, key=key)
refit.model.predictors["rate"].expression.sympy()   # the formula with its refitted constants
```

A formula has no output bounds, so a poor one can make the ODE blow up. If that
happens, start from better constants or a smaller learning rate.

## Published models

PEtab SciML problems load directly; see [PEtab SciML problems](/guide/petab).
