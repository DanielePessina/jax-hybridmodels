"""How the ODE gets integrated, in a form that can be saved to JSON.

``SolverConfig`` holds the settings handed to diffrax. Every field is
``eqx.field(static=True)``, so the config carries no JAX arrays: compiled
kernels close over it as configuration, and it round-trips through JSON.

JSON cannot hold a Python object, so the concrete diffrax class must be
findable by name. ``SOLVER_REGISTRY`` and ``ADJOINT_REGISTRY`` are those
name tables. Add a custom class with :func:`register_solver` or
:func:`register_adjoint` before saving a config that references it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

SOLVER_REGISTRY: dict[str, type[diffrax.AbstractSolver[Any]]] = {
    "Tsit5": diffrax.Tsit5,
    "Kvaerno3": diffrax.Kvaerno3,
    "Dopri5": diffrax.Dopri5,
    "Heun": diffrax.Heun,
}
"""Name → diffrax solver class. Extend via :func:`register_solver`."""


ADJOINT_REGISTRY: dict[str, type[diffrax.AbstractAdjoint]] = {
    "RecursiveCheckpoint": diffrax.RecursiveCheckpointAdjoint,
    "Direct": diffrax.DirectAdjoint,
    "Backsolve": diffrax.BacksolveAdjoint,
    "ForwardMode": diffrax.ForwardMode,
}
"""Name to diffrax adjoint class. Extend via :func:`register_adjoint`.

An *adjoint* is the method used to get gradients back through an ODE
solve. The choices trade memory against recomputation and accuracy, and
for a neural ODE memory is usually the binding constraint.

- ``Direct`` stores the whole forward tape. Cheapest to differentiate,
  most memory. The default here because every example wrote it by hand
  before this field existed.
- ``RecursiveCheckpoint`` stores O(log n) checkpoints and recomputes the
  rest. Diffrax's own default and the right choice for long trajectories
  or a network inside the vector field.
- ``Backsolve`` re-integrates the adjoint ODE backwards in constant
  memory. Cheapest in memory, but the reversed solve accumulates its own
  error, so gradients can be wrong for stiff or chaotic systems. It
  differentiates only through ``args`` and ``y0``: differentiating a value
  the vector field closes over raises, so pass the predictors as ``args``.
- ``ForwardMode`` is for forward-mode differentiation, which wins only
  when parameters are far fewer than outputs. Training takes reverse-mode
  gradients and refuses it; inference with ``ad_mode="forward"`` can use
  it.
"""


def register_adjoint(name: str, cls: type[diffrax.AbstractAdjoint]) -> None:
    """Register a diffrax adjoint class under ``name`` for round-trip serialisation.

    Same contract as :func:`register_solver`. Re-registering an existing
    name overwrites without warning.
    """
    ADJOINT_REGISTRY[name] = cls


def register_solver(name: str, cls: type[diffrax.AbstractSolver[Any]]) -> None:
    """Register a custom diffrax solver class under ``name`` for round-trip serialisation.

    After registration, ``SolverConfig(solver=cls(), ...).to_dict()`` emits
    ``{"solver": name, ...}`` and ``SolverConfig.from_dict`` accepts it.
    Re-registering an existing name overwrites without warning. Calling code
    owns the naming.
    """
    SOLVER_REGISTRY[name] = cls


def _registry_name(
    registry: dict[str, Any],
    instance: Any,
    *,
    kind: str,
    registry_name: str,
    register_fn: str,
) -> str:
    """Reverse-lookup ``instance``'s class in ``registry`` and return its name.

    Matches on exact type rather than ``isinstance``. A subclass of a
    registered solver is a different solver, and serialising it under the
    parent's name would make ``from_dict`` silently hand back the wrong
    class.

    Raises rather than guessing at a name. A config that does not round trip
    is worse than a refusal at save time, when the caller can still fix it
    with ``register_solver`` or ``register_adjoint``.
    """
    for name, cls in registry.items():
        if type(instance) is cls:
            return name
    raise ValueError(
        f"{kind} class {type(instance).__name__!r} is not in {registry_name}; "
        f"register it via {register_fn}(name, cls) before calling to_dict."
    )


class SolverConfig(eqx.Module):
    """Everything the ODE solve needs, held as static configuration.

    Every field is ``eqx.field(static=True)``, so the config carries no JAX
    array leaves. Compiled functions close over it, so changing a value
    recompiles rather than reusing the old kernel. That is intended: a
    tolerance change must change the compiled solve.

    Attributes
    ----------
    solver : diffrax.AbstractSolver
        Concrete solver instance, default ``diffrax.Tsit5()``. Its class
        must appear in ``SOLVER_REGISTRY`` for ``to_dict`` to round-trip.
    rtol, atol : float | tuple[float, ...]
        Relative and absolute error tolerances for the adaptive step-size
        controller, default ``1e-5`` and ``1e-7``. ``atol`` may be set per
        state component, as a tuple whose length matches ``S``, the full
        state dimension the user's ``simulate_fn`` integrates.
    max_steps : int
        Upper limit on solver steps, default 4096. The solve errors rather
        than running forever if it needs more.
    dt0 : float | None
        Initial step size. ``None`` (default) lets diffrax pick one.
    adjoint : diffrax.AbstractAdjoint
        How gradients are taken back through the solve. See
        ``ADJOINT_REGISTRY`` for what each choice costs.
    pcoeff, icoeff, dcoeff : float
        Gains of the PID step-size controller. The defaults ``(0, 1, 0)``
        are diffrax's own and give plain I-control. See
        :meth:`stepsize_controller`.
    throw : bool
        Whether a failed solve raises, default ``True``. With ``False``, diffrax
        returns non-finite states after the failure instead, which is what a
        sampler needs: :mod:`jaxhybridmodels.inference` turns them into a rejected
        proposal. A hand-written ``diffrax.diffeqsolve`` call must forward it.
    batch_size : int | None
        How many experiments to solve at once. ``None`` (default) solves a whole
        bucket together, which is fastest and needs the most memory. A number
        solves a bucket that many at a time, everywhere the model is solved:
        fitting, validation, prediction and inference. Gradients solve each batch
        a second time instead of keeping every batch in memory. The result is the
        same up to rounding, since the loss still sees the whole bucket.
    """

    solver: diffrax.AbstractSolver[Any] = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float | tuple[float, ...] = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    dt0: float | None = eqx.field(static=True)
    adjoint: diffrax.AbstractAdjoint = eqx.field(static=True, default_factory=diffrax.DirectAdjoint)
    pcoeff: float = eqx.field(static=True, default=0.0)
    icoeff: float = eqx.field(static=True, default=1.0)
    dcoeff: float = eqx.field(static=True, default=0.0)
    throw: bool = eqx.field(static=True, default=True)
    batch_size: int | None = eqx.field(static=True, default=None)

    def __init__(
        self,
        *,
        solver: diffrax.AbstractSolver[Any] | None = None,
        rtol: float = 1e-5,
        atol: float | tuple[float, ...] = 1e-7,
        max_steps: int = 4096,
        dt0: float | None = None,
        adjoint: diffrax.AbstractAdjoint | None = None,
        pcoeff: float = 0.0,
        icoeff: float = 1.0,
        dcoeff: float = 0.0,
        throw: bool = True,
        batch_size: int | None = None,
    ) -> None:
        """Construct and validate a solver configuration at the host boundary.

        ``SolverConfig()`` is a usable default for non-stiff problems:
        ``Tsit5`` at ``rtol=1e-5``, ``atol=1e-7``, at most 4096 steps, and
        diffrax's own choice of first step.
        """
        if not math.isfinite(float(rtol)) or float(rtol) <= 0.0:
            raise ValueError(f"SolverConfig.rtol must be finite and positive; got {rtol}")

        atol_values = atol if isinstance(atol, tuple) else (atol,)
        if not atol_values or any(
            not math.isfinite(float(value)) or float(value) <= 0.0 for value in atol_values
        ):
            raise ValueError(f"SolverConfig.atol values must be finite and positive; got {atol}")

        try:
            valid_max_steps = int(max_steps) == max_steps and int(max_steps) > 0
        except (TypeError, ValueError, OverflowError):
            valid_max_steps = False
        if not valid_max_steps:
            raise ValueError(f"SolverConfig.max_steps must be a positive integer; got {max_steps}")

        if dt0 is not None and (not math.isfinite(float(dt0)) or float(dt0) <= 0.0):
            raise ValueError(f"SolverConfig.dt0 must be finite and positive or None; got {dt0}")

        check_batch_size(batch_size, "SolverConfig.batch_size")

        self.solver = diffrax.Tsit5() if solver is None else solver
        self.rtol = rtol
        self.atol = atol
        self.max_steps = max_steps
        self.dt0 = dt0
        self.adjoint = diffrax.DirectAdjoint() if adjoint is None else adjoint
        self.pcoeff = pcoeff
        self.icoeff = icoeff
        self.dcoeff = dcoeff
        self.throw = throw
        self.batch_size = batch_size

    def stepsize_controller(
        self, *, jump_ts: ArrayLike | None = None
    ) -> diffrax.AbstractStepSizeController:
        """Build the adaptive step-size controller this config describes.

        Removes a coercion every caller had to remember: diffrax broadcasts
        ``atol`` against the state pytree, and a Python tuple is not an
        array, so per-state tolerances misbehaved unless the caller wrapped
        them in ``jnp.asarray`` first.

        The ``(0, 1, 0)`` coefficient defaults are diffrax's own plain
        I-control, so this reproduces the ``PIDController(rtol, atol)`` the
        examples wrote by hand. Raise ``pcoeff`` to 0.3 or 0.4 to damp
        step-size oscillation on stiff problems.

        ``jump_ts`` are times where the vector field jumps or bends. The
        controller is wrapped in ``diffrax.ClipStepSizeController``, which
        ends a step exactly on each and restarts the solver there.
        """
        atol = jnp.asarray(self.atol) if isinstance(self.atol, tuple) else self.atol
        controller = diffrax.PIDController(
            rtol=self.rtol,
            atol=atol,
            pcoeff=self.pcoeff,
            icoeff=self.icoeff,
            dcoeff=self.dcoeff,
        )
        times = None if jump_ts is None else jnp.ravel(jnp.asarray(jump_ts))
        if times is None or times.size == 0:
            return controller
        return diffrax.ClipStepSizeController(controller, jump_ts=times)

    def diffeqsolve(
        self,
        term: diffrax.AbstractTerm,
        ts: Array,
        y0: Array,
        args: Any = None,
        *,
        jump_ts: ArrayLike | None = None,
    ) -> diffrax.Solution:
        """Run the solve this config describes, so ``simulate_fn`` stays thin.

        Calls ``diffrax.diffeqsolve`` with this config's solver, ``dt0``,
        ``stepsize_controller()``, ``max_steps`` and ``adjoint``, saving at
        ``ts``. Forwarding ``adjoint`` matters: a hand-written call that
        hardcodes ``diffrax.DirectAdjoint()`` silently ignores
        ``SolverConfig.adjoint``. The Backsolve caveat (it cannot
        differentiate through values closed over in the vector field) is
        documented in ``ADJOINT_REGISTRY``.

        Call ``diffrax.diffeqsolve`` yourself when you need something this
        helper does not pass, such as a per-trajectory ``dt0``. The
        crystallisation example does this.

        Parameters
        ----------
        term
            The diffrax term, usually ``diffrax.ODETerm(vector_field)``
            where ``vector_field`` is the user's physics. The user still
            owns the physics; this folds only the invocation.
        ts
            The observation times ``[T]``. The solver integrates from
            ``ts[0]`` to ``ts[-1]`` and saves at exactly ``ts``.
        y0
            Full initial state ``[S]``.
        args
            Optional static-or-traced value passed to the vector field's
            ``args`` (e.g. the predictors pytree, for Backsolve).
        jump_ts
            Times where the vector field jumps or bends, such as a
            :class:`~jaxhybridmodels.profiles.Profile`'s ``jump_ts``. The
            solver ends a step on each instead of stepping across it, which
            a short pulse would otherwise pass unseen. May be traced, so a
            breakpoint can come from a covariate. Times outside ``ts`` are
            ignored.

        Returns
        -------
        diffrax.Solution
            The diffrax solution; ``.ys`` is the state trajectory
            ``[T, S]`` ``simulate_fn`` must return.
        """
        if jump_ts is not None:
            # In the time axis's dtype, which diffrax requires, and dropped when
            # empty, as for a smooth profile, which diffrax cannot take.
            jump_ts = jnp.ravel(jnp.asarray(jump_ts, dtype=jnp.asarray(ts).dtype))
            if jump_ts.size == 0:
                jump_ts = None
        return diffrax.diffeqsolve(
            term,
            self.solver,
            t0=ts[0],
            t1=ts[-1],
            dt0=self.dt0,
            y0=y0,
            args=args,
            saveat=diffrax.SaveAt(ts=ts),
            stepsize_controller=self.stepsize_controller(jump_ts=jump_ts),
            adjoint=self.adjoint,
            max_steps=self.max_steps,
            throw=self.throw,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict via the two registries.

        Solver and adjoint instances become their registered names, and a
        tuple ``atol`` becomes a list. An unregistered class raises rather
        than being guessed at.
        """
        solver_name = _registry_name(
            SOLVER_REGISTRY,
            self.solver,
            kind="Solver",
            registry_name="SOLVER_REGISTRY",
            register_fn="register_solver",
        )
        adjoint_name = _registry_name(
            ADJOINT_REGISTRY,
            self.adjoint,
            kind="Adjoint",
            registry_name="ADJOINT_REGISTRY",
            register_fn="register_adjoint",
        )
        atol_serialised: float | list[float] = (
            list(self.atol) if isinstance(self.atol, tuple) else self.atol
        )
        record = {
            "solver": solver_name,
            "rtol": self.rtol,
            "atol": atol_serialised,
            "max_steps": self.max_steps,
            "dt0": self.dt0,
            "adjoint": adjoint_name,
            "pcoeff": self.pcoeff,
            "icoeff": self.icoeff,
            "dcoeff": self.dcoeff,
        }
        # Only when off, so a default config writes the record it always did and
        # hm.load does not warn about a solver mismatch on an older save.
        if not self.throw:
            record["throw"] = False
        if self.batch_size is not None:
            record["batch_size"] = self.batch_size
        return record

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SolverConfig:
        """Reconstruct a ``SolverConfig`` from ``to_dict`` output.

        Instantiates the registered class with no arguments, so a solver
        that needs constructor arguments cannot round-trip this way. A
        list-valued ``atol`` is coerced back to a tuple. An unknown name
        raises, listing what is registered.
        """
        name = d["solver"]
        if name not in SOLVER_REGISTRY:
            raise ValueError(
                f"Unknown solver name {name!r}; available: {sorted(SOLVER_REGISTRY.keys())}"
            )
        solver_cls = SOLVER_REGISTRY[name]
        atol_in = d["atol"]
        atol: float | tuple[float, ...]
        if isinstance(atol_in, list):
            atol = tuple(atol_in)
        else:
            atol = atol_in
        # Absent keys fall back to the field defaults so configs written
        # before these fields existed still load.
        adjoint_name = d.get("adjoint", "Direct")
        if adjoint_name not in ADJOINT_REGISTRY:
            raise ValueError(
                f"Unknown adjoint name {adjoint_name!r}; "
                f"available: {sorted(ADJOINT_REGISTRY.keys())}"
            )
        return cls(
            solver=solver_cls(),
            rtol=d["rtol"],
            atol=atol,
            max_steps=d["max_steps"],
            dt0=d["dt0"],
            adjoint=ADJOINT_REGISTRY[adjoint_name](),
            pcoeff=d.get("pcoeff", 0.0),
            icoeff=d.get("icoeff", 1.0),
            dcoeff=d.get("dcoeff", 0.0),
            throw=d.get("throw", True),
            batch_size=d.get("batch_size"),
        )


def check_batch_size(value: Any, name: str) -> None:
    """Raise unless ``value`` is None or a positive int."""
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive int or None; got {value!r}")


def map_rows(fn: Callable[..., Any], rows: tuple[Any, ...], batch_size: int | None) -> Any:
    """``jax.vmap(fn)(*rows)``, solving at most ``batch_size`` rows at once.

    Batches run one after another. Reverse-mode differentiation of a loop keeps
    what every iteration needs for the backward pass, which would hold the whole
    bucket in memory again, so each batch is checkpointed: only its inputs are
    kept, and it is solved again when its gradient is taken.
    """
    n = jax.tree.leaves(rows)[0].shape[0]
    if batch_size is None or batch_size >= n:
        return jax.vmap(fn)(*rows)
    kept = jax.checkpoint(fn)
    return jax.lax.map(lambda row: kept(*row), rows, batch_size=batch_size)


def simulation_state(result: Any) -> Array:
    """The ``[T, S]`` state array from whatever ``simulate_fn`` returned.

    ``simulate_fn`` may return the state array itself or the
    ``diffrax.Solution`` of its solve, whose ``ys`` holds the state. A
    solution saved with ``SaveAt(ts=...)`` has ``ys``; one saved without it
    has none, and that is an error here rather than a ``None`` reaching
    ``state_to_output``. Runs at trace time, so it is free under ``jit``.
    """
    if isinstance(result, diffrax.Solution):
        if result.ys is None:
            raise ValueError(
                "simulate_fn returned a diffrax.Solution with ys=None; save the state at the "
                "requested times (SaveAt(ts=ts), which SolverConfig.diffeqsolve does) or "
                "return the [T, S] array"
            )
        return jnp.asarray(result.ys)
    return jnp.asarray(result)
