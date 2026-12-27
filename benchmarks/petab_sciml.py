"""Train the published PEtab SciML benchmark problems from random starts.

The problems are real data sets with a hybrid model and reference likelihoods, from
https://github.com/sebapersson/Benchmark-Models-PEtab-SciML. Clone it, then::

    uv run --extra petab python benchmarks/petab_sciml.py fit \\
        path/to/Benchmark-Models Ko_NeurIPS2023 --plan horizon --out results
    uv run python benchmarks/petab_sciml.py table results path/to/Benchmark-Models

``fit`` starts every estimated number and every weight afresh, never from the published
values, and writes one CSV row per start, failures included. The same schedule and
learning rate serve every problem. The held-out data are only scored: they choose neither
the step nor the start.

Two plans spend the same number of steps:

- ``single`` fits whole trajectories throughout;
- ``horizon`` fits the first tenth, then a quarter, then a half, then all of them.

``--seed`` changes the starts, so several processes can share the work.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import diffrax  # noqa: E402
import jax.random as jr  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import jaxhybridmodels as hm  # noqa: E402

LEARNING_RATE = 1e-2
# The one setting that differs by problem: rate constants drawn from ten decades are stiff.
STIFF = {"Philipps_NPJSystBiolAppl2025"}
FIELDS = ("problem", "plan", "steps", "seed", "start", "train_llh", "held_out_llh", "stop")


def clipped_adam(learning_rate: optax.ScalarOrSchedule) -> optax.GradientTransformation:
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))


def schedule(plan: str, steps: int) -> tuple[hm.TrainingPhase, ...]:
    """Half the steps at a constant rate, then half on whole trajectories as it decays."""
    parts = {
        "single": ((0.5, 1.0),),
        "horizon": ((0.1, 0.1), (0.15, 0.25), (0.25, 0.5)),
    }[plan]
    last = steps // 2
    warm = [
        hm.TrainingPhase(
            steps=round(share * steps),
            lr=LEARNING_RATE,
            loss_horizon=horizon,
            optimizer=clipped_adam,
            reset_optimizer=True,
        )
        for share, horizon in parts
    ]
    return (
        *warm,
        hm.TrainingPhase(
            steps=last,
            lr=optax.cosine_decay_schedule(LEARNING_RATE, last),
            optimizer=clipped_adam,
            reset_optimizer=True,
        ),
    )


def fit(args: argparse.Namespace) -> None:
    from jaxhybridmodels.petab import load_petab

    solver = hm.SolverConfig(
        solver=diffrax.Kvaerno3() if args.problem in STIFF else diffrax.Tsit5(),
        rtol=1e-6,
        atol=1e-6,
        max_steps=4096,
    )
    root = args.models / args.problem
    problem = load_petab(root / "problem.yaml", solver=solver)
    held_out = load_petab(root / "metadata" / "problem_validation.yaml", solver=solver)
    results = problem.model.fit_ensemble(
        problem.data,
        hm.OptaxTrainingConfig(phases=schedule(args.plan, args.steps)),
        key=jr.key(args.seed),
        n_members=args.starts,
        objective=problem.objective,
        trainable=problem.trainable,
        verbose=False,
    )

    def score(data: object, model: hm.HybridModel) -> float:
        try:
            return data.log_likelihood(model)
        except Exception as error:  # a solve that fails has no likelihood
            print(f"not scored: {type(error).__name__}")
            return -math.inf

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.problem}-{args.plan}-{args.seed}.csv"
    with path.open("w", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(FIELDS)
        head = (args.problem, args.plan, args.steps, args.seed)
        for i in range(args.starts):
            if i >= len(results):  # a start whose first step failed is dropped by fit_ensemble
                rows.writerow((*head, i, -math.inf, -math.inf, "failed"))
                continue
            model = results[i].model
            scores = (score(problem, model), score(held_out, model))
            rows.writerow((*head, i, *scores, results[i].stop_reason))
    print(path)


def table(args: argparse.Namespace) -> None:
    import yaml

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for path in sorted(args.results.glob("*.csv")):
        with path.open() as file:
            for row in csv.DictReader(file):
                groups.setdefault((row["problem"], row["plan"]), []).append(row)
    print("| Problem | Plan | Published | Best | Median | Reach published |")
    print("| --- | --- | --- | --- | --- | --- |")
    held_out = []
    for (name, plan), rows in sorted(groups.items()):
        known = yaml.safe_load((args.models / name / "metadata/expected.yaml").read_text())["llh"]
        train = np.array([float(row["train_llh"]) for row in rows])
        unseen = np.array([float(row["held_out_llh"]) for row in rows])
        reached = int((train >= known["training"]).sum())
        print(
            f"| {name} | {plan} | {known['training']:.1f} | {train.max():.1f} "
            f"| {np.median(train):.1f} | {reached} of {len(rows)} |"
        )
        # The start is chosen on the training data, as it would be without held-out data.
        held_out.append(
            f"| {name} | {plan} | {known['validation']:.1f} | {unseen[int(np.argmax(train))]:.1f} "
            f"| {np.median(unseen):.1f} |"
        )
    print("\n| Problem | Plan | Published | Start with the best fit | Median start |")
    print("| --- | --- | --- | --- | --- |")
    print("\n".join(held_out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("fit", help="train one problem from random starts")
    run.add_argument("models", type=Path)
    run.add_argument("problem")
    run.add_argument("--plan", choices=("single", "horizon"), default="horizon")
    run.add_argument("--starts", type=int, default=16)
    run.add_argument("--steps", type=int, default=4000)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, default=Path("results"))
    run.set_defaults(command=fit)
    show = commands.add_parser("table", help="summarise the CSV files as a Markdown table")
    show.add_argument("results", type=Path)
    show.add_argument("models", type=Path)
    show.set_defaults(command=table)
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
