---
aside: false
outline: false
---

# Examples

Each example is a script you run from a repository checkout. Install the
example dependencies once:

```bash
uv sync --extra examples
```

| Example | What it teaches | Run it |
| --- | --- | --- |
| [Harmonic oscillator](/examples/pendulum) | `HybridModel` fit, predict and simulate on a one-`Parameter` problem with a known answer. Start here. | `uv run python examples/pendulum/train_harmonic.py --no-plot` |
| [Crystallisation](/examples/crystallisation) | Irregular multi-channel data, two bounded neural rates, and a population-balance ODE. | `uv run python examples/crystallisation/train_kinetic.py` |
| [Network placement](/examples/network-placement) | One reactor with a network in five places: the whole right-hand side, a rate law, a parameter, the initial state and the sensor. | `uv run python examples/network_placement/train_placements.py` |
| [Hybrid ODE](/examples/hybrid-ode) | One network above the solver and one inside the vector field, log warps, and the saturation penalty. | `uv run python examples/hybrid_ode/train_hybrid_ode.py` |
| [Tubular reactor](/examples/tubular-reactor) | A PDE by the method of lines: a learned rate law in a 50-cell tube observed by four sensors. | `uv run python examples/tubular_reactor/train_tubular_reactor.py` |
| [Batch reactor](/examples/batch-reactor) | Evosax search, then Optax refinement, on an Arrhenius trunk with a learned residual, compared against per-pH Arrhenius fits on held-out runs. | `uv run python examples/batch_reactor/train_hybrid.py`, then `compare_baselines.py` |
| [Batch reactor RL](/examples/batch-reactor-rl) | A bounded controller trained with PPO around a frozen hybrid model. | `uv run python examples/batch_reactor/train_rl_deactivation.py` |
| [SBML hybrid kinetics](/examples/sbml-hybrid) | An external SBML mechanism with one rate law learned by a predictor. | `uv run python examples/sbml_hybrid/train_sbml_hybrid.py` |
| [Neural polynomial kinetics](/examples/supersaturation-poly) | A structured `NeuralNPolynomial` rate law in place of a black-box MLP. | `uv run python examples/supersaturation_poly/train_supersaturation_poly.py` |
| [Custom predictor](/examples/custom-predictor) | Writing a predictor family, freezing some of its arrays, and saving it. | `uv run python examples/custom_predictor/train_custom_predictor.py` |
| [Custom training loop](/examples/custom-loop) | A hand-written training loop built from the public gradient kernels. | `uv run python examples/custom_loop/train_custom_loop.py` |
| [Shelf life](/examples/shelf-life) | A label claim from an accelerated stability study: extrapolating a rate to a temperature never measured, and setting the claim from the one-sided 95% lower bound. Uncertainty decides the answer. | `uv run python examples/shelf_life/shelf_life.py` |
| [Identifiability](/guide/uncertainty#without-sampling) | Maximum likelihood, Fisher standard errors and correlations, profile likelihood intervals, a reparametrisation that removes the correlation, and a Laplace posterior, with no sampler. | `uv run python examples/identifiability/arrhenius.py` |
| [Multiple shooting](/examples/multiple-shooting) | Fitting a frequency single shooting gets wrong: segments started from trainable states, then single shooting, with the gap term in the history and summary. | `uv run python examples/multiple_shooting/oscillator.py` |
| [Mechanistic crystallisation](/examples/crystallisation-mechanistic) | Four kinetic constants fitted with CMA-ES, no neural predictors. | `uv run python examples/crystallisation/train_crystallisation_mechanistic.py` |

Read the [harmonic oscillator](/examples/pendulum) first, then
[crystallisation](/examples/crystallisation) for a full model on real
data. [Hybrid ODE](/examples/hybrid-ode) covers where a network sits
relative to the solver. The [custom predictor](/examples/custom-predictor)
and [custom loop](/examples/custom-loop) pages are for when the stock
components no longer fit your model.
