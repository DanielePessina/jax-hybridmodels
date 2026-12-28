"""``load_petab`` against the same problem written out with NumPy and SciPy.

The problem below uses most of what the importer reads at once: a network in the
right-hand side, one that runs before the solve, conditions that are numbers and
formulas, an initial assignment, an SBML rule, repeats, placeholders, estimated
noise and two noise distributions.
"""

from __future__ import annotations

import shutil

import jax
import jax.random as jr
import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp
from scipy.stats import laplace, lognorm, norm

import jaxhybridmodels as hm

pytest.importorskip("sbmlode")
pytest.importorskip("petab")
h5py = pytest.importorskip("h5py")

from jaxhybridmodels.petab import (  # noqa: E402
    _FUNCTIONS,
    GraphNetwork,
    UnsupportedPetabError,
    _read_network,
    load_petab,
)

# A -> B at rate k * A in a vessel of volume 2, with B(0) = 2 * b0 and total = A + B.
SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments>
      <compartment id="v" spatialDimensions="3" size="2" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="v" initialConcentration="1" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
      <species id="B" compartment="v" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.3" constant="true"/>
      <parameter id="b0" value="0.1" constant="true"/>
      <parameter id="scale" value="1" constant="true"/>
      <parameter id="total" constant="false"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="B"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><cn>2</cn><ci>b0</ci></apply></math></initialAssignment>
    </listOfInitialAssignments>
    <listOfRules>
      <assignmentRule variable="total"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><plus/><ci>A</ci><ci>B</ci></apply></math></assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="r" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>v</ci><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""

TABLES = {
    "mapping.tsv": """petabEntityId modelEntityId
rate_a rate.inputs[0][0]
rate_temp rate.inputs[0][1]
rate_out rate.outputs[0][0]
rate_ps rate.parameters
rate_first rate.parameters[layer1]
start_temp start.inputs[0][0]
start_out start.outputs[0][0]
start_ps start.parameters""",
    "hybridization.tsv": """targetId targetValue
rate_a A
rate_temp temp
k rate_out^2
start_temp temp
b0 start_out^2""",
    "conditions.tsv": """conditionId targetId targetValue
warm temp 1.5
warm A 1.8
cold temp cold_temp""",
    "experiments.tsv": """experimentId time conditionId
e1 0 warm
e2 1 cold
e3 0 warm""",
    "parameters.tsv": """parameterId lowerBound upperBound nominalValue estimate
scale 0.001 1000 1.3 true
sd_b 0.01 1 0.2 true
cold_temp -1 1 0.4 true
offset 0 1 0.25 false
rate_ps -inf inf array true
rate_first -inf inf array false
start_ps -inf inf array false""",
    "observables.tsv": """observableId observableFormula noiseFormula noiseDistribution \
observablePlaceholders
obs_b scale*B+shift sd_b*(1+B) normal shift
obs_total total 0.1 laplace """,
    "measurements.tsv": """observableId experimentId time measurement observableParameters
obs_b e1 0 0.9 offset
obs_b e1 2 1.7 offset
obs_b e1 2 1.9 offset
obs_total e1 1 2.0 
obs_b e2 3 1.1 0.5
obs_total e2 4 1.2 
obs_total e3 1 1.6 """,
}

MEASURED = [
    # observable, experiment, time, value, shift
    ("obs_b", "e1", 0.0, 0.9, 0.25),
    ("obs_b", "e1", 2.0, 1.7, 0.25),
    ("obs_b", "e1", 2.0, 1.9, 0.25),
    ("obs_total", "e1", 1.0, 2.0, None),
    ("obs_b", "e2", 3.0, 1.1, 0.5),
    ("obs_total", "e2", 4.0, 1.2, None),
    # Never measures obs_b, so nothing gives its placeholder a value there.
    ("obs_total", "e3", 1.0, 1.6, None),
]


def _network(sizes: tuple[int, int, int]) -> dict:
    n_in, n_hidden, n_out = sizes

    def linear(name, a, b):
        args = {"in_features": a, "out_features": b, "bias": True}
        return {"layer_id": name, "layer_type": "Linear", "args": args}

    def node(name, op, target, *args):
        return {"name": name, "op": op, "target": target, "args": list(args), "kwargs": {}}

    return {
        "nn_model_id": "net",
        "inputs": [{"input_id": "input0"}],
        "layers": [linear("layer1", n_in, n_hidden), linear("layer2", n_hidden, n_out)],
        "forward": [
            node("x", "placeholder", "x"),
            node("layer1", "call_module", "layer1", "x"),
            node("tanh", "call_method", "tanh", "layer1"),
            node("layer2", "call_module", "layer2", "tanh"),
            node("output", "output", "output", "layer2"),
        ],
    }


WEIGHTS = {
    name: {
        "layer1": {"weight": rng.normal(size=(3, n_in)), "bias": rng.normal(size=3)},
        "layer2": {"weight": rng.normal(size=(1, 3)), "bias": rng.normal(size=1)},
    }
    for name, n_in, rng in (
        ("rate", 2, np.random.default_rng(0)),
        ("start", 1, np.random.default_rng(1)),
    )
}


def _write(root, *, tables=None, config=None, networks=None):
    """The problem's files, with any table or part of the YAML replaced."""
    for name, text in {**TABLES, **(tables or {})}.items():
        lines = [line.split(" ") for line in text.splitlines()]
        (root / name).write_text("\n".join("\t".join(line) for line in lines) + "\n")
    (root / "model.xml").write_text(SBML)
    for name, size in (("rate", (2, 3, 1)), ("start", (1, 3, 1))):
        spec = {**_network(size), **(networks or {}).get(name, {})}
        (root / f"{name}.yaml").write_text(yaml.safe_dump(spec))
    with h5py.File(root / "weights.hdf5", "w") as file:
        for network, layers in WEIGHTS.items():
            for layer, parts in layers.items():
                for part, value in parts.items():
                    file[f"parameters/{network}/{layer}/{part}"] = value
    problem = {
        "format_version": "2.0.0",
        "model_files": {"m": {"location": "model.xml", "language": "sbml"}},
        **{
            f"{kind}_files": [f"{table}.tsv"]
            for kind, table in (
                ("parameter", "parameters"),
                ("measurement", "measurements"),
                ("observable", "observables"),
                ("condition", "conditions"),
                ("experiment", "experiments"),
                ("mapping", "mapping"),
            )
        },
        "extensions": {
            "sciml": {
                "version": "0.1.0",
                "required": True,
                "hybridization_files": ["hybridization.tsv"],
                "array_files": ["weights.hdf5"],
                "neural_networks": {
                    "rate": {
                        "location": "rate.yaml",
                        "format": "YAML",
                        "pre_initialization": False,
                    },
                    "start": {
                        "location": "start.yaml",
                        "format": "YAML",
                        "pre_initialization": True,
                    },
                },
            }
        },
        **(config or {}),
    }
    (root / "problem.yaml").write_text(yaml.safe_dump(problem))
    return root / "problem.yaml"


ARRAY_TABLES = {
    "mapping.tsv": TABLES["mapping.tsv"].replace("start.inputs[0][0]", "start.inputs[0]"),
    "hybridization.tsv": TABLES["hybridization.tsv"].replace("start_temp temp", "start_temp array"),
}
"""The same problem, with the ``start`` network's input read from an array file."""


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    solver = hm.SolverConfig(rtol=1e-6, atol=1e-7)
    return load_petab(_write(tmp_path_factory.mktemp("petab")), solver=solver)


EXPERIMENTS = (("e1", 0.0, 1.5, 1.8), ("e2", 1.0, 0.4, 1.0), ("e3", 0.0, 1.5, 1.8))
"""Id, start time, temp and A(0)."""


def _by_hand() -> dict[tuple[str, str, float], tuple[float, float]]:
    """Each distinct measurement's simulated value and noise level, without this library."""

    def net(name, *x):
        first, second = WEIGHTS[name]["layer1"], WEIGHTS[name]["layer2"]
        hidden = np.tanh(first["weight"] @ np.array(x) + first["bias"])
        return (second["weight"] @ hidden + second["bias"])[0]

    out = {}
    for experiment, start, temp, a0 in EXPERIMENTS:

        def rates(t, y, temp=temp):
            flow = net("rate", y[0], temp) ** 2 * y[0]
            return [-flow, flow]

        y0 = [a0, 2.0 * net("start", temp) ** 2]
        solution = solve_ivp(rates, (start, 5.0), y0, rtol=1e-10, atol=1e-10, dense_output=True)
        for observable, of, time, _, shift in MEASURED:
            if of != experiment:
                continue
            a, b = solution.sol(time)
            if observable == "obs_b":
                out[observable, of, time] = (1.3 * b + shift, 0.2 * (1.0 + b))
            else:
                out[observable, of, time] = (a + b, 0.1)
    return out


def test_likelihood_and_predictions_match_the_problem_written_by_hand(problem):
    expected = _by_hand()
    total = 0.0
    for observable, experiment, time, value, _ in MEASURED:
        mean, sd = expected[observable, experiment, time]
        noise = norm if observable == "obs_b" else laplace
        total += noise(mean, sd).logpdf(value)
    assert problem.log_likelihood() == pytest.approx(total, rel=1e-4)

    predicted = problem.model.predict(problem.data)
    # The repeat at t = 2 is a second experiment under the same conditions.
    assert list(predicted) == ["e1", "e1#2", "e2", "e3"]
    assert problem.data.output_channel_names == ("obs_b", "obs_total", "obs_b.sd")
    for (observable, experiment, time), (mean, sd) in expected.items():
        row = int(np.argmin(np.abs(np.asarray(predicted[experiment].ts) - time)))
        outputs = predicted[experiment].outputs
        assert float(outputs[observable][row]) == pytest.approx(mean, rel=1e-4)
        if observable == "obs_b":
            assert float(outputs["obs_b.sd"][row]) == pytest.approx(sd, rel=1e-4)


@pytest.mark.parametrize("change", ["per condition", "for all"])
def test_a_network_input_can_come_from_an_array_file(tmp_path, problem, change):
    path = _write(tmp_path, tables=ARRAY_TABLES)
    with h5py.File(tmp_path / "weights.hdf5", "a") as file:
        if change == "per condition":
            file["inputs/start_temp/warm"], file["inputs/start_temp/cold"] = [1.5], [0.4]
        else:
            file["inputs/start_temp/0"] = [1.5]
    arrays = load_petab(path, solver=problem.model.solver)
    a, b = arrays.model.predict(arrays.data), problem.model.predict(problem.data)
    np.testing.assert_allclose(a["e1"].outputs["obs_b"], b["e1"].outputs["obs_b"], rtol=1e-5)
    same = np.allclose(a["e2"].outputs["obs_b"], b["e2"].outputs["obs_b"], rtol=1e-5)
    assert same == (change == "per condition")


def test_other_layers_read_and_dropout_is_left_out(tmp_path):
    layers = [
        {"layer_id": "u", "layer_type": "Flatten", "args": {"start_dim": 0}},
        {"layer_id": "d", "layer_type": "Dropout", "args": {"p": 0.5}},
        *_network((1, 3, 1))["layers"],
    ]
    forward = _network((1, 3, 1))["forward"]
    names = [("u", "x"), ("d", "u")]
    extra = [
        {"name": n, "op": "call_module", "target": n, "args": [a], "kwargs": {}} for n, a in names
    ]
    forward = [forward[0], *extra, {**forward[1], "args": ["d"]}, *forward[2:]]
    path = _write(tmp_path, networks={"start": {"layers": layers, "forward": forward}})
    with pytest.warns(UserWarning, match="Dropout is left out"):
        changed = load_petab(path)
    network = changed.model.predictors["start"]
    assert jax.tree.structure(network.reinitialized(key=jr.key(0))) == jax.tree.structure(network)
    assert not any(jax.tree.leaves(changed.trainable["start"]))
    np.testing.assert_allclose(
        network(np.asarray([0.4])),
        load_petab(_write(tmp_path)).model.predictors["start"](np.asarray([0.4])),
        rtol=1e-6,
    )


def test_predictors_follow_the_parameter_table(problem):
    predictors = problem.model.predictors
    assert isinstance(predictors["scale"], hm.Parameter)
    # Six decades wide, so searched on a log scale; the noise is two and is not.
    assert predictors["scale"].scaler.warp == "log10"
    assert predictors["sd_b"].scaler.warp == "linear"
    assert isinstance(predictors["offset"], hm.Constant)
    assert isinstance(predictors["rate"], GraphNetwork)

    # The row for one layer wins over the row for the whole network.
    mask = problem.trainable
    assert not any(jax.tree.leaves(mask["rate"].layers["layer1"]))
    assert mask["rate"].layers["layer2"].weight and mask["rate"].layers["layer2"].bias
    assert not any(jax.tree.leaves(mask["start"]))


def test_fit_moves_only_what_the_problem_estimates(problem, tmp_path):
    config = hm.OptaxTrainingConfig(phases=(hm.TrainingPhase(steps=15, lr=0.02),))
    result = problem.model.fit(
        problem.data,
        config,
        key=jr.key(0),
        objective=problem.objective,
        trainable=problem.trainable,
        verbose=False,
    )
    assert problem.log_likelihood(result.model) > problem.log_likelihood()
    before, after = problem.model.predictors, result.model.predictors
    for name in ("layer1", "layer2"):
        same = np.array_equal(before["rate"].layers[name].weight, after["rate"].layers[name].weight)
        assert same == (name == "layer1")
    assert np.array_equal(
        before["start"].layers["layer1"].bias, after["start"].layers["layer1"].bias
    )
    assert float(after["cold_temp"].value) != float(before["cold_temp"].value)

    hm.save(tmp_path / "run", result)
    loaded = hm.load(tmp_path / "run", like=problem.model).model
    assert problem.log_likelihood(loaded) == problem.log_likelihood(result.model)


def test_a_fresh_start_scales_a_network_to_its_width():
    spec = _network((4, 400, 1))
    arrays = {
        "layer1": {"weight": np.zeros((400, 4)), "bias": np.zeros(400)},
        "layer2": {"weight": np.zeros((1, 400)), "bias": np.zeros(1)},
    }
    network = _read_network(spec, arrays)
    fresh = hm.reinitialize_pytree({"net": network}, key=jr.key(0))["net"]
    assert fresh.graph == network.graph
    # Uniform within 1 / sqrt(inputs), where a standard normal would saturate the layer.
    for name, n_in in (("layer1", 4), ("layer2", 400)):
        weight = np.asarray(fresh.layers[name].weight)
        assert weight.shape == network.layers[name].weight.shape
        assert np.abs(weight).max() <= n_in**-0.5
        assert weight.std() == pytest.approx((3 * n_in) ** -0.5, rel=0.1)


def test_a_network_can_be_replaced(problem):
    predictors = dict(problem.model.predictors)
    predictors["rate"] = hm.MLPPredictor(
        in_size=2, out_size=1, width_size=4, depth=1, key=jr.key(0)
    )
    model = hm.HybridModel(
        predictors=predictors,
        simulate_fn=problem.model.simulate_fn,
        state_to_output=problem.model.state_to_output,
        output_channel_names=problem.model.output_channel_names,
    )
    assert np.isfinite(problem.log_likelihood(model))
    assert problem.log_likelihood(model) != problem.log_likelihood()


def test_plain_petab_uses_the_built_in_likelihood(tmp_path):
    path = _write(
        tmp_path,
        config={"extensions": {}, "mapping_files": [], "condition_files": []},
        tables={
            "experiments.tsv": "experimentId time conditionId\ne1 0 ",
            "parameters.tsv": "parameterId lowerBound upperBound nominalValue estimate\n"
            "k 0 1 0.5 true",
            "observables.tsv": "observableId observableFormula noiseFormula\nobs A 0.1",
            "measurements.tsv": "observableId experimentId time measurement\nobs e1 2 0.4",
        },
    )
    problem = load_petab(path)
    assert problem.objective.loss == "mle"
    expected = norm(np.exp(-0.5 * 2.0), 0.1).logpdf(0.4)
    assert problem.log_likelihood() == pytest.approx(expected, rel=1e-4)


def test_log_normal_noise(tmp_path):
    tables = {
        "observables.tsv": TABLES["observables.tsv"].replace("laplace", "log-normal"),
        "measurements.tsv": "observableId experimentId time measurement observableParameters\n"
        "obs_total e1 1 2.0 ",
    }
    with pytest.warns(UserWarning, match="'obs_b'.*placeholders and no measurements"):
        problem = load_petab(_write(tmp_path, tables=tables))
    mean, sd = _by_hand()["obs_total", "e1", 1.0]
    assert problem.log_likelihood() == pytest.approx(lognorm(sd, scale=mean).logpdf(2.0), rel=1e-4)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (
            {"tables": {"experiments.tsv": "experimentId time conditionId\ne1 0 warm\ne1 1 cold"}},
            UnsupportedPetabError,
            "more than one period",
        ),
        (
            {"tables": {"hybridization.tsv": TABLES["hybridization.tsv"] + "\nghost A"}},
            ValueError,
            "sets 'ghost', which nothing uses",
        ),
        (
            {
                "tables": {
                    "hybridization.tsv": TABLES["hybridization.tsv"].replace(
                        "start_temp temp", "start_temp A"
                    )
                }
            },
            ValueError,
            "'start' runs before the simulation",
        ),
        (
            {
                "tables": {
                    "hybridization.tsv": TABLES["hybridization.tsv"].replace(
                        "rate_a A", "rate_a rate_out"
                    )
                }
            },
            ValueError,
            "in terms of itself",
        ),
        (
            {"tables": {"observables.tsv": TABLES["observables.tsv"].replace("total 0", "gone 0")}},
            ValueError,
            "nothing defines 'gone'",
        ),
        (
            {"networks": {"rate": {"layers": [{"layer_id": "c", "layer_type": "BatchNorm1d"}]}}},
            UnsupportedPetabError,
            "BatchNorm1d is not read: its output",
        ),
        (
            {
                "networks": {
                    "rate": {
                        "layers": [
                            {
                                "layer_id": "c",
                                "layer_type": "MaxPool1d",
                                "args": {"kernel_size": 2, "ceil_mode": True},
                            }
                        ]
                    }
                }
            },
            UnsupportedPetabError,
            "MaxPool1d with ceil_mode=True",
        ),
        (
            {"tables": ARRAY_TABLES},
            ValueError,
            "no array file has the network input 'start_temp'",
        ),
        ({"config": {"format_version": 1}}, UnsupportedPetabError, "only 2.x"),
        (
            {"config": {"extensions": {"other": {"required": True}}}},
            UnsupportedPetabError,
            "'other'",
        ),
    ],
)
def test_what_cannot_be_read_says_so(tmp_path, change, error, message):
    with pytest.raises(error, match=message):
        load_petab(_write(tmp_path, **change)).log_likelihood()
    shutil.rmtree(tmp_path)


def test_activations_follow_pytorch():
    x = np.array([-1.5, 0.5])
    # torch.nn.functional.gelu(x) and gelu(x, approximate="tanh")
    assert np.allclose(_FUNCTIONS["gelu"](x), [-0.10021080, 0.34573123], atol=1e-6)
    assert np.allclose(
        _FUNCTIONS["gelu"](x, approximate="tanh"), [-0.10042843, 0.34571400], atol=1e-6
    )
