# One reactor, five places for a network

A neural ODE and a network that predicts one kinetic parameter look like different kinds of model. Here they are the same reactor with a different piece replaced, and the call that trains them does not change. Read this to choose where a network should go in your own model.

## Run it

```bash
uv run python examples/network_placement/train_placements.py
```

Prints one row per model. It takes a minute or two on CPU.

## The reactor

A turns into B in a batch reactor. Four pieces describe it:

<<< @/../examples/network_placement/train_placements.py#physics

`active_fraction` sets how much of the charged A is active at the start, and `sensor` is the reading the instrument gives for it. Sixteen runs with different temperatures, ages and charges are synthesised with noise of 0.01 on both channels.

## The five models

Each model knows every piece except the one its network replaces:

| Placement | The network maps | Where it is called |
| --- | --- | --- |
| `neural_ode` | state and temperature to the whole right-hand side | `vector_field` |
| `rate_law` | state and temperature to a rate, inside the mass balance | `vector_field` |
| `parameter` | temperature to the rate constant | `vector_field`, with a constant input |
| `initial_state` | age to the active fraction at the start | `initial_state_fn` |
| `sensor` | state to the reading | `state_to_output` |

<<< @/../examples/network_placement/train_placements.py#placements

The `rate_law` network is multiplied by the amount of A. Without that factor it can predict a rate when no A is left, which drives A negative, and the held-out error goes from under 0.01 to over 1.

## Fit and compare

<<< @/../examples/network_placement/train_placements.py#fit

The error is measured on four noise-free runs at conditions between the training ones:

```text
network replaces  weights               held-out RMSE
                                 signal             B
neural_ode            370        0.0063        0.0067
rate_law              337        0.0029        0.0045
parameter             321        0.0009        0.0012
initial_state         321        0.0006        0.0011
sensor                321        0.0099        0.0000
```

All five predict new runs to within the noise. The `parameter` and `initial_state` models do best: their networks learn a function of one condition and the physics does the rest. The `sensor` model predicts B exactly because its dynamics are the true ones, so only its reading of A is learned.

These models are told the truth about everything else, so the table compares placements and does not say which piece of your own model is wrong. The runs also stay inside the training conditions. A model that keeps more physics usually extrapolates better, but check that on held-out conditions of your own.
