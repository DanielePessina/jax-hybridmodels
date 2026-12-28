"""Generate VitePress API reference markdown from jaxhybridmodels docstrings.

Walks the symbols listed in ``PAGES`` (every top-level export plus the
lower-level names in ``SUBMODULE_SYMBOLS``), and emits one markdown page per
group under ``docs/api/``.

Each entry contains:

- An anchor heading (``### `name()```)
- The runtime signature, lifted via ``inspect.signature`` and wrapped in a
  Python code fence
- The parsed numpy-style docstring rendered as markdown — Parameters,
  Returns, Attributes, and Raises become two-column tables; Notes /
  Examples are passed through with VitePress-safe cross-references
- A source-code link pointing at the GitHub blob

Run via ``npm run docs:gen`` (which is ``uv run python scripts/gen_api_docs.py``)
or directly with ``uv run python scripts/gen_api_docs.py``. Passing
``--check`` exits non-zero if any generated file would change, suitable
for CI.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jaxhybridmodels

# --------------------------------------------------------------------------- #
# Module groupings → output pages                                             #
# --------------------------------------------------------------------------- #

# Each output page maps to a list of public-API symbols (drawn from
# ``jaxhybridmodels.__all__``) that should appear on it. Ordering inside a
# group controls the rendered order on the page; pages are emitted in the
# tuple order of ``PAGES``.
PAGES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "model",
        "Models and Results",
        (
            "HybridModel",
            "FitResult",
            "FitHistory",
            "PredictionResult",
            "ExperimentPrediction",
        ),
    ),
    (
        "data",
        "Data: Experiments, Channels, Datasets",
        (
            "ChannelObs",
            "Experiment",
            "Signal",
            "make_experiment",
            "experiment_from_array",
            "experiments_from_dataframe",
            "experiments_from_long_dataframe",
            "BucketPayload",
            "Dataset",
            "make_dataset",
            "make_bootstrap_dataset",
            "split_dataset",
            "describe_buckets",
        ),
    ),
    (
        "predictors",
        "Predictors: Trainable Components",
        (
            "Predictor",
            "BoundScaler",
            "BoundedPredictor",
            "Parameter",
            "Constant",
            "Frozen",
            "MLPPredictor",
            "KANPredictor",
            "NeuralNPolynomial",
            "reinitialize",
            "reinitialize_pytree",
        ),
    ),
    (
        "penalties",
        "Penalties: Gradient-Safe Bound Handling",
        (
            "PenaltyPointSource",
            "bounded_predictor_paths",
            "resolve_penalty_points",
            "attach_penalty_state",
            "bound_penalty",
            "box_grid",
            "box_violation",
            "clip_ste",
            "data_penalty_points",
            "length_mask_keep",
            "penalty_integral",
            "penalty_vector_field",
            "select_penalty_points",
            "soft_inverse",
            "soft_logit",
            "softclip",
            "strip_penalty_state",
            "trajectory_saturation_penalty",
            "validate_penalty_points",
        ),
    ),
    (
        "transforms",
        "Transforms: Squash Shapes and Axis Warps",
        (
            "Squash",
            "SQUASHES",
            "register_squash",
            "Warp",
            "WARPS",
            "register_warp",
        ),
    ),
    (
        "solver",
        "Solver: ODE Integration",
        (
            "SolverConfig",
            "SOLVER_REGISTRY",
            "register_solver",
            "ADJOINT_REGISTRY",
            "register_adjoint",
        ),
    ),
    (
        "training",
        "Training: Optax & Evosax Loops",
        (
            "Objective",
            "OptaxTrainingConfig",
            "TrainingPhase",
            "train_with_optax",
            "EvosaxTrainingConfig",
            "train_with_evosax",
            "register_algorithm",
        ),
    ),
    (
        "kernels",
        "Training Kernels: Build Your Own Loop",
        (
            "apply_length_mask",
            "predict_bucket_obs",
            "build_bucket_step",
            "build_score_bucket",
            "build_penalty_step",
            "build_apply_update",
        ),
    ),
    (
        "losses",
        "Losses: Masked & Balanced Objectives",
        (
            "masked_mse",
            "masked_mle",
            "per_experiment_mse",
            "per_experiment_mle",
            "LOSS_REGISTRY",
            "resolve_loss_fn",
            "loss_pooling",
            "Pooling",
            "POOLING_KINDS",
        ),
    ),
    (
        "trainable",
        "Trainable Masks: Freezing Leaves",
        (
            "default_trainable",
            "trainable_mask",
            "freeze_mask",
            "count_trainable_params",
        ),
    ),
    (
        "prediction",
        "Prediction: Forward Simulation",
        (
            "predict_ensemble",
            "evaluate_predictor",
        ),
    ),
    (
        "metrics",
        "Metrics: Per-Channel Evaluation",
        (
            "ChannelMetrics",
            "compute_metrics",
            "print_metrics",
        ),
    ),
    (
        "profiles",
        "Profiles: Time-Varying Inputs",
        (
            "Profile",
            "constant_profile",
            "step_profile",
            "ramp_profile",
            "piecewise_linear_profile",
        ),
    ),
    (
        "schedules",
        "Schedules: Epoch-Scaled Annealing",
        ("annealing_schedule",),
    ),
    (
        "serialise",
        "Serialise: Save & Load Runs",
        (
            "save",
            "load",
            "SavedRun",
            "save_dataset",
            "load_dataset",
            "save_predictors",
            "load_predictors",
        ),
    ),
    (
        "ui",
        "UI: Training Dashboards",
        (
            "TrainingUI",
            "EvosaxUI",
            "SilentUI",
            "PlainTrainingUI",
            "PlainEvosaxUI",
            "RichTrainingUI",
            "RichEvosaxUI",
        ),
    ),
    (
        "rng",
        "RNG: Named-Fold Keys",
        ("fold",),
    ),
    (
        "inference",
        "Inference: Log-Density, Fisher, Laplace and Profiles",
        (
            "make_problem",
            "InferenceProblem",
            "OptimizeResult",
            "ExperimentRanking",
            "FisherResult",
            "LaplaceResult",
            "DerivedQuantity",
            "ProfileResult",
            "flat_prior",
        ),
    ),
    (
        "petab",
        "PEtab SciML Import",
        ("load_petab", "PetabProblem", "GraphNetwork"),
    ),
)

# Documented names that are not top-level exports, with the module to import
# them from. Top-level names resolve through ``jaxhybridmodels._EXPORTS``.
SUBMODULE_SYMBOLS: dict[str, str] = {
    "GraphNetwork": "jaxhybridmodels.petab",
    "PetabProblem": "jaxhybridmodels.petab",
    "load_petab": "jaxhybridmodels.petab",
    "DerivedQuantity": "jaxhybridmodels.inference",
    "ExperimentRanking": "jaxhybridmodels.inference",
    "FisherResult": "jaxhybridmodels.inference",
    "InferenceProblem": "jaxhybridmodels.inference",
    "LaplaceResult": "jaxhybridmodels.inference",
    "OptimizeResult": "jaxhybridmodels.inference",
    "ProfileResult": "jaxhybridmodels.inference",
    "flat_prior": "jaxhybridmodels.inference",
    "make_problem": "jaxhybridmodels.inference",
    "LOSS_REGISTRY": "jaxhybridmodels.losses",
    "per_experiment_mle": "jaxhybridmodels.losses",
    "per_experiment_mse": "jaxhybridmodels.losses",
    "masked_mle": "jaxhybridmodels.losses",
    "masked_mse": "jaxhybridmodels.losses",
    "resolve_loss_fn": "jaxhybridmodels.losses",
    "loss_pooling": "jaxhybridmodels.losses",
    "Profile": "jaxhybridmodels.profiles",
    "Pooling": "jaxhybridmodels.losses",
    "POOLING_KINDS": "jaxhybridmodels.losses",
    "PenaltyPointSource": "jaxhybridmodels.penalties",
    "attach_penalty_state": "jaxhybridmodels.penalties",
    "bound_penalty": "jaxhybridmodels.penalties",
    "box_grid": "jaxhybridmodels.penalties",
    "box_violation": "jaxhybridmodels.penalties",
    "bounded_predictor_paths": "jaxhybridmodels.penalties",
    "resolve_penalty_points": "jaxhybridmodels.penalties",
    "clip_ste": "jaxhybridmodels.penalties",
    "data_penalty_points": "jaxhybridmodels.penalties",
    "length_mask_keep": "jaxhybridmodels.penalties",
    "penalty_integral": "jaxhybridmodels.penalties",
    "penalty_vector_field": "jaxhybridmodels.penalties",
    "select_penalty_points": "jaxhybridmodels.penalties",
    "soft_inverse": "jaxhybridmodels.penalties",
    "soft_logit": "jaxhybridmodels.penalties",
    "softclip": "jaxhybridmodels.penalties",
    "strip_penalty_state": "jaxhybridmodels.penalties",
    "trajectory_saturation_penalty": "jaxhybridmodels.penalties",
    "validate_penalty_points": "jaxhybridmodels.penalties",
    "reinitialize_pytree": "jaxhybridmodels.predictors",
    "reinitialize": "jaxhybridmodels.predictors",
    "fold": "jaxhybridmodels.rng",
    "annealing_schedule": "jaxhybridmodels.schedules",
    "ADJOINT_REGISTRY": "jaxhybridmodels.solver",
    "SOLVER_REGISTRY": "jaxhybridmodels.solver",
    "register_adjoint": "jaxhybridmodels.solver",
    "register_solver": "jaxhybridmodels.solver",
    "default_trainable": "jaxhybridmodels.trainable",
    "freeze_mask": "jaxhybridmodels.trainable",
    "load_predictors": "jaxhybridmodels.serialise",
    "save_predictors": "jaxhybridmodels.serialise",
    "train_with_evosax": "jaxhybridmodels.training",
    "train_with_optax": "jaxhybridmodels.training",
    "register_algorithm": "jaxhybridmodels.training.evosax",
    "apply_length_mask": "jaxhybridmodels.training.kernels",
    "build_apply_update": "jaxhybridmodels.training.kernels",
    "build_bucket_step": "jaxhybridmodels.training.kernels",
    "build_penalty_step": "jaxhybridmodels.training.kernels",
    "build_score_bucket": "jaxhybridmodels.training.kernels",
    "predict_bucket_obs": "jaxhybridmodels.training.kernels",
    "SQUASHES": "jaxhybridmodels.transforms",
    "Squash": "jaxhybridmodels.transforms",
    "WARPS": "jaxhybridmodels.transforms",
    "Warp": "jaxhybridmodels.transforms",
    "register_squash": "jaxhybridmodels.transforms",
    "register_warp": "jaxhybridmodels.transforms",
    "EvosaxUI": "jaxhybridmodels.ui",
    "RichEvosaxUI": "jaxhybridmodels.ui",
    "RichTrainingUI": "jaxhybridmodels.ui",
    "PlainEvosaxUI": "jaxhybridmodels.ui",
    "PlainTrainingUI": "jaxhybridmodels.ui",
    "SilentUI": "jaxhybridmodels.ui",
    "TrainingUI": "jaxhybridmodels.ui",
}


def _module_of(name: str) -> str:
    """Module a documented symbol is imported from."""
    return jaxhybridmodels._EXPORTS.get(name) or SUBMODULE_SYMBOLS[name]


# Repository GitHub URL prefix for source-code links.
GITHUB_BLOB = "https://github.com/DanielePessina/jax-hybridmodels/blob/main"


# --------------------------------------------------------------------------- #
# Numpy-style docstring parser                                                #
# --------------------------------------------------------------------------- #

# Section names treated as "parameter-like" (rendered as a table).
# Anything else is rendered as a plain `**Heading**` block followed by the
# body with source cross-references normalised for VitePress — Notes, Examples,
# See Also, Construction, Pipeline, etc.
_PARAM_SECTIONS = {"Parameters", "Returns", "Yields", "Attributes", "Raises", "Other Parameters"}

# Source docstrings use a few Sphinx roles because they are useful when
# reading the source in an IDE. VitePress does not render those roles, so the
# generator converts them to ordinary Markdown links (when the target is a
# public API symbol) or inline code.
_RST_ROLE_RE = re.compile(r":(?P<role>func|class|meth|attr|mod|ref):`(?P<target>~?[^`]+)`")

# Match a section header: a line whose next line is a row of dashes of the
# same length. Captures the header name. Multiline / non-greedy.
_SECTION_RE = re.compile(r"(?m)^(?P<title>[A-Z][A-Za-z ]+)\n-{3,}\n")


@dataclass
class ParsedDoc:
    summary: str
    body: str
    sections: list[tuple[str, str]]


def parse_docstring(doc: str | None) -> ParsedDoc:
    """Split a numpy-style docstring into summary, body, and named sections."""
    if not doc:
        return ParsedDoc(summary="", body="", sections=[])
    doc = inspect.cleandoc(doc)

    matches = list(_SECTION_RE.finditer(doc))
    if not matches:
        # No sections: the whole docstring is summary + body.
        lines = doc.split("\n", 1)
        summary = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        return ParsedDoc(summary=summary, body=body, sections=[])

    # Everything before the first section header is summary + body.
    head = doc[: matches[0].start()].strip()
    head_lines = head.split("\n", 1)
    summary = head_lines[0].strip()
    body = head_lines[1].strip() if len(head_lines) > 1 else ""

    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        title = m.group("title").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc)
        section_body = doc[start:end].strip("\n")
        sections.append((title, section_body))

    return ParsedDoc(summary=summary, body=body, sections=sections)


def parse_param_section(body: str) -> list[tuple[str, str, str]]:
    """Parse a numpy-style parameter section into ``(name, type, desc)`` rows.

    Numpy convention is::

        name : type
            description (one or more indented lines)
        other_name : type
            description

    Names without a ``:`` separator are typeless (Returns/Yields with bare
    type-only entries also occur — those get reported with name = type and
    an empty type column).
    """
    rows: list[tuple[str, str, str]] = []
    if not body.strip():
        return rows

    # Tokenize: a new entry begins on any non-indented, non-blank line.
    lines = body.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.startswith((" ", "\t")):
            i += 1
            continue
        # Header line: "name : type" or "name" or just "type".
        header = line.strip()
        if " : " in header:
            name, type_str = header.split(" : ", 1)
        elif header.endswith(":"):
            # Accept the colon-only spelling used by the UI classes' docstrings
            # as well as strict NumPy ``name : type`` entries.
            name, type_str = header[:-1], ""
        else:
            name, type_str = header, ""
        # Collect indented description lines.
        desc_lines: list[str] = []
        i += 1
        while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
            desc_lines.append(lines[i])
            i += 1
        desc = textwrap.dedent("\n".join(desc_lines)).strip()
        rows.append((name.strip(), type_str.strip(), desc))
    return rows


# --------------------------------------------------------------------------- #
# Markdown rendering                                                          #
# --------------------------------------------------------------------------- #


def _escape_table_cell(text: str) -> str:
    """Make a string safe to embed in a single markdown table cell.

    Pipes are escaped; newlines collapse to ``<br>`` so multi-line
    descriptions remain on one logical row. We deliberately avoid trying
    to preserve code fences inside cells — they don't render reliably; we
    inline backtick spans instead.
    """
    text = _normalise_doc_markup(text)
    return text.replace("|", "\\|").replace("\n\n", "<br><br>").replace("\n", " ")


def render_param_table(rows: list[tuple[str, str, str]], header: str = "Parameter") -> str:
    if not rows:
        return ""
    out: list[str] = [
        f"| {header} | Type | Description |",
        "| --- | --- | --- |",
    ]
    for name, type_str, desc in rows:
        out.append(
            f"| `{name}` | {f'`{type_str}`' if type_str else ''} | {_escape_table_cell(desc)} |"
        )
    return "\n".join(out)


def _slugify(name: str) -> str:
    """Anchor slug used for ``[link](#slug)`` cross-references inside a page."""
    return re.sub(r"[^a-zA-Z0-9_-]", "", name).lower()


def _api_page_for_symbol(name: str) -> str | None:
    for slug, _title, symbols in PAGES:
        if name in symbols:
            return slug
    return None


def _normalise_doc_markup(text: str) -> str:
    """Convert the small subset of Sphinx roles used in source docstrings."""

    def replace(match: re.Match[str]) -> str:
        target = match.group("target").lstrip("~")
        parts = target.split(".")
        name = parts[-1]
        page = _api_page_for_symbol(name)
        if page is not None:
            return f"[`{name}`](/api/{page}#{_slugify(name)})"

        # Methods and attributes are emitted below their public class entry.
        # Give them an explicit anchor so source-level references remain
        # useful in the generated VitePress page.
        if len(parts) >= 2 and match.group("role") in {"meth", "attr"}:
            owner = parts[-2]
            owner_page = _api_page_for_symbol(owner)
            if owner_page is not None:
                display = f"{owner}.{name}"
                return f"[`{display}`](/api/{owner_page}#{_slugify(display)})"

        return f"`{target}`"

    return _RST_ROLE_RE.sub(replace, text)


def render_signature(name: str, obj: Any) -> str | None:
    """Best-effort signature extraction; returns None for non-callables."""
    if not callable(obj):
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    # Replace any callable defaults (whose ``repr`` includes an unstable
    # memory address) with a stable, qualified-name form so generator
    # output is deterministic across runs.
    sig = _stabilise_signature(sig)
    sig_text = f"{name}{sig}"
    if len(sig_text) > 88:
        sig_text = _wrap_signature(name, sig)
    return sig_text


def _stabilise_signature(sig: inspect.Signature) -> inspect.Signature:
    new_params: list[inspect.Parameter] = []
    for p in sig.parameters.values():
        # A private parameter, such as a result dataclass's internal field, is
        # filled in by the package and is not part of what a reader calls.
        if p.name.startswith("_"):
            continue
        if p.default is not inspect.Parameter.empty and callable(p.default):
            stable = _StableDefault(getattr(p.default, "__qualname__", repr(p.default)))
            new_params.append(p.replace(default=stable))
        else:
            new_params.append(p)
    return sig.replace(parameters=new_params)


class _StableDefault:
    """Stand-in for a callable default; ``repr`` returns the qualified name."""

    def __init__(self, qualname: str) -> None:
        self._qualname = qualname

    def __repr__(self) -> str:
        return f"<{self._qualname}>"


def _wrap_signature(name: str, sig: inspect.Signature) -> str:
    params = list(sig.parameters.values())
    parts: list[str] = []
    for i, p in enumerate(params):
        before = params[i - 1].kind if i else None
        # ``str(sig)`` adds these markers itself; joining parameters does not.
        if p.kind is p.KEYWORD_ONLY and before not in (p.KEYWORD_ONLY, p.VAR_POSITIONAL):
            parts.append("*")
        if before is p.POSITIONAL_ONLY and p.kind is not p.POSITIONAL_ONLY:
            parts.append("/")
        parts.append(f"{p}")
    if params and params[-1].kind is inspect.Parameter.POSITIONAL_ONLY:
        parts.append("/")
    indent = "    "
    body = (",\n" + indent).join(parts)
    ret = (
        ""
        if sig.return_annotation is inspect.Signature.empty
        else f" -> {_format_annotation(sig.return_annotation)}"
    )
    return f"{name}(\n{indent}{body},\n){ret}"


def _format_annotation(ann: Any) -> str:
    if isinstance(ann, str):
        return ann
    if hasattr(ann, "__qualname__"):
        return ann.__qualname__
    return str(ann)


def render_value_repr(name: str, obj: Any) -> str:
    """For non-callables (registries), render the public contents."""
    if isinstance(obj, dict):
        rows = "\n".join(f"  {k!r}: {type(v).__name__}" for k, v in sorted(obj.items()))
        return f"```python\n{name} = {{\n{rows}\n}}\n```"
    return f"```python\n{name} = {obj!r}\n```"


def get_source_link(obj: Any) -> str | None:
    """Return a ``GITHUB_BLOB`` URL to the symbol's source definition."""
    try:
        source_file = inspect.getsourcefile(obj)
        _, lineno = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    if source_file is None:
        return None
    src_path = Path(source_file).resolve()
    try:
        rel = src_path.relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        return None
    return f"{GITHUB_BLOB}/{rel.as_posix()}#L{lineno}"


def render_entry(name: str, module_name: str) -> str:
    """Render a single API entry — heading, signature, parsed docstring, link."""
    obj = getattr(importlib.import_module(module_name), name)
    parsed = parse_docstring(inspect.getdoc(obj))

    parts: list[str] = []
    parts.append(f'<a id="{_slugify(name)}"></a>')
    # Heading uses backticks for monospace; classes get no parens, callables get ().
    if inspect.isclass(obj):
        parts.append(f"### `{name}`")
    elif callable(obj):
        parts.append(f"### `{name}()`")
    else:
        parts.append(f"### `{name}`")

    # Module line (so users know the canonical import path).
    if name in jaxhybridmodels._EXPORTS:
        parts.append(
            f"<small>`from {module_name} import {name}` &nbsp;·&nbsp; "
            f"also re-exported as `jaxhybridmodels.{name}`</small>"
        )
    else:
        parts.append(f"<small>`from {module_name} import {name}`</small>")

    # Signature or value block.
    sig = render_signature(name, obj)
    if sig is not None:
        parts.append(f"```python\n{sig}\n```")
    elif not callable(obj):
        parts.append(render_value_repr(name, obj))

    # Summary + body prose.
    if parsed.summary:
        parts.append(_normalise_doc_markup(parsed.summary))
    if parsed.body:
        parts.append(_normalise_doc_markup(parsed.body))

    # Sections.
    for title, body in parsed.sections:
        if title in _PARAM_SECTIONS:
            rows = parse_param_section(body)
            header = (
                "Parameter"
                if title == "Parameters"
                else "Field"
                if title == "Attributes"
                else "Item"
            )
            table = render_param_table(rows, header=header)
            parts.append(
                f"**{title}**\n\n{table}"
                if table
                else f"**{title}**\n\n{_normalise_doc_markup(body)}"
            )
        else:
            parts.append(f"**{title}**\n\n{_normalise_doc_markup(body)}")

    # Source link.
    link = get_source_link(obj)
    if link is not None:
        parts.append(f"<small>[Source]({link})</small>")

    # For classes, emit a sub-entry per public method and property, so their
    # docstrings, like ``MLPPredictor.with_zero_final_head``, sit on the API
    # page rather than only in the source.
    if inspect.isclass(obj):
        for method_name, method_obj in _public_methods(obj):
            parts.append(_render_method_entry(name, method_name, method_obj))

    return "\n\n".join(parts)


def _public_methods(cls: type) -> list[tuple[str, Any]]:
    """Return ``(name, member)`` pairs for the documentable methods and properties of ``cls``.

    A member is documentable when it satisfies all of:

    - public name (no leading underscore: dunder methods are noisy and
      typically restate framework conventions)
    - has a docstring (no point emitting a heading with nothing under it)
    - is defined on ``cls`` itself, or on a private base class of this
      package. A private base, such as ``_GaussianSummary``, has no entry of
      its own, so its methods would otherwise appear nowhere. A public base
      documents its own methods, and repeating them on every subclass would
      only bloat the page.
    """
    out: list[tuple[str, Any]] = []
    for name, member in inspect.getmembers(cls):
        if name.startswith("_"):
            continue
        if not (inspect.isfunction(member) or isinstance(member, property)):
            continue
        if not inspect.getdoc(member):
            continue
        owner = next(base for base in cls.__mro__ if name in vars(base))
        private_base = owner.__name__.startswith("_") and owner.__module__.startswith(
            "jaxhybridmodels"
        )
        if owner is not cls and not private_base:
            continue
        out.append((name, member))
    return out


def _render_method_entry(class_name: str, method_name: str, method_obj: Any) -> str:
    """Render one ``#### ClassName.method()`` sub-entry inside a class entry.

    A property gets its name without parentheses and no signature.
    """
    is_property = isinstance(method_obj, property)
    parsed = parse_docstring(inspect.getdoc(method_obj))
    parts: list[str] = []
    parts.append(f'<a id="{_slugify(f"{class_name}.{method_name}")}"></a>')
    parts.append(f"#### `{class_name}.{method_name}{'' if is_property else '()'}`")

    sig = None if is_property else render_signature(method_name, method_obj)
    if sig is not None:
        parts.append(f"```python\n{sig}\n```")

    if parsed.summary:
        parts.append(_normalise_doc_markup(parsed.summary))
    if parsed.body:
        parts.append(_normalise_doc_markup(parsed.body))

    for title, body in parsed.sections:
        if title in _PARAM_SECTIONS:
            rows = parse_param_section(body)
            header = (
                "Parameter"
                if title == "Parameters"
                else "Field"
                if title == "Attributes"
                else "Item"
            )
            table = render_param_table(rows, header=header)
            parts.append(
                f"**{title}**\n\n{table}"
                if table
                else f"**{title}**\n\n{_normalise_doc_markup(body)}"
            )
        else:
            parts.append(f"**{title}**\n\n{_normalise_doc_markup(body)}")

    link = get_source_link(method_obj.fget if is_property else method_obj)
    if link is not None:
        parts.append(f"<small>[Source]({link})</small>")

    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# Page assembly                                                               #
# --------------------------------------------------------------------------- #

PAGE_INTROS: dict[str, str] = {
    "data": (
        "Build [`Experiment`](#experiment) records from sparse observations, "
        "then pass them to [`make_dataset`](#make_dataset). The data layer "
        "creates masks and groups experiments by union-axis length. Scalar "
        "and rank-1 vector covariates are stacked along the bucket's leading "
        "axis.\n\n"
        "**Typical flow:** build `ChannelObs` → call "
        "[`make_experiment`](#make_experiment) → call "
        "[`make_dataset`](#make_dataset) → optionally call "
        "[`split_dataset`](#split_dataset)."
    ),
    "predictors": (
        "A predictor is an Equinox module with an `Array → Array` call "
        "signature. [`BoundedPredictor`](#boundedpredictor) composes an input "
        "scaler, an inner predictor, and an output scaler. Any PyTree of "
        "predictor modules is accepted; the conventional single-predictor "
        "container is `(predictor,)`."
    ),
    "solver": (
        "[`SolverConfig`](#solverconfig) bundles a `diffrax` solver instance "
        "with its tolerances and step controls. Every field is static, so the "
        "config is closed over by jitted functions without re-tracing on value "
        "changes (a tolerance change does trigger a recompile, which is what "
        "we want).\n\n"
        "Solvers are looked up by name through [`SOLVER_REGISTRY`](#solver_registry); "
        "[`register_solver`](#register_solver) extends the registry with custom "
        "implementations so saved configs round-trip cleanly."
    ),
    "training": (
        "`HybridModel.fit` and `HybridModel.fit_ensemble` are the entry points. "
        "[`Objective`](#objective) says what is minimised; "
        "[`OptaxTrainingConfig`](#optaxtrainingconfig) or "
        "[`EvosaxTrainingConfig`](#evosaxtrainingconfig) says how to search. "
        "[`train_with_optax`](#train_with_optax) and "
        "[`train_with_evosax`](#train_with_evosax) are the functions `fit` "
        "dispatches to: they take the model first, then `fit`'s arguments, "
        "and return a `FitResult`."
    ),
    "losses": (
        "Loss functions consume a model's predicted output `[N, T, D]` and "
        "the bucket payload, return a scalar, and respect the bucket mask. "
        "Two families: `masked_*` weights every observation equally; `per_experiment_*` "
        "normalises per-experiment so duplication of one experiment can't "
        "dominate the gradient.\n\n"
        'Pass them by name via training-config `loss="mse"` (resolved through '
        "[`LOSS_REGISTRY`](#loss_registry)) or as a callable for custom losses."
    ),
    "kernels": (
        "The compiled pieces the stock trainers are assembled from. "
        "`build_bucket_step` is the jitted per-bucket `(loss, grads)` kernel "
        "(one trace per bucket shape); `build_score_bucket` is a forward-only "
        "scorer; `build_penalty_step` charges a regulariser once per step "
        "outside the bucket loop; `build_apply_update` is the single optimiser "
        "update. Write your own loop by composing these over "
        "`dataset.bucket_payloads` in Python."
    ),
    "metrics": (
        "Per-channel evaluation of trained predictions, mirroring the loss "
        "mask discipline: only cells the bucket mask marks as real "
        "measurements count. `compute_metrics(predictions)` takes the result "
        "of `model.predict(data)` and returns one `ChannelMetrics` per output "
        "channel with MSE, RMSE, MAE and R^2; "
        "`print_metrics` renders them as a table."
    ),
    "trainable": (
        "Trainability is a boolean pytree mask with the structure of the "
        "predictors. Training partitions the predictors on it once and "
        "optimises only the `True` leaves.\n\n"
        "[`trainable_mask`](#trainable_mask) builds the default mask (every "
        "inexact-array leaf except `Constant`s, `Frozen` networks and scalers). "
        "[`freeze_mask`](#freeze_mask) is what `fit(freeze=...)` calls: it "
        "sets the leaves matched by paths, classes or predicates to `False`, "
        "on top of an optional `mask=`. Pass its result as `fit(trainable=...)` "
        "when `freeze=` is not enough."
    ),
    "prediction": (
        "`HybridModel.predict` and `HybridModel.simulate` cover one model. "
        "[`predict_ensemble`](#predict_ensemble) predicts with several and "
        "returns the member mean as a `PredictionResult`, with the "
        "per-channel spread in each experiment's `std` and each member's own "
        "result in `members`. [`evaluate_predictor`](#evaluate_predictor) "
        "calls one predictor outside any ODE."
    ),
    "serialise": (
        "[`save`](#save) writes a `HybridModel` or a `FitResult` to a "
        "directory, with the solver, and optionally the training config and "
        "objective. [`load`](#load) reads it back into a "
        "[`SavedRun`](#savedrun).\n\n"
        "**Loading needs a template.** Equinox cannot rebuild module shapes "
        "from the leaf file, so `load(path, like=model)` takes a model built "
        "the same way and fills its leaves. The template also supplies "
        "`simulate_fn` and `state_to_output`, which are code and are not "
        "saved. [`save_predictors`](#save_predictors) / "
        "[`load_predictors`](#load_predictors) do the same for a bare "
        "predictor tree.\n\n"
        "[`save_dataset`](#save_dataset) / [`load_dataset`](#load_dataset) store "
        "the experiments of a `Dataset` in one `.npz` file and need no template."
    ),
    "ui": (
        "Training UIs are protocols implemented by `RichTrainingUI` / "
        "`RichEvosaxUI` (live dashboards) and `SilentUI` (no-op). Pass via "
        "the `ui=` keyword of `fit` or `fit_ensemble`; the "
        "trainer calls lifecycle hooks (`on_phase_start`, `on_step_end`, "
        "`on_run_end`, ...) at the right points. Custom UIs implement the "
        "matching protocol — useful for piping training metrics into your "
        "own logger."
    ),
    "rng": (
        "Reproducibility is built on named folds: every random operation "
        "derives its key from a single root `key` via "
        "[`fold(root, name)`](#fold). Reordering operations or reorganising "
        "code doesn't change the keys downstream of unchanged names — "
        "compare to `jax.random.split`, which is positional and very "
        "fragile under refactors.\n\n"
        'Names used internally: `"tournament"`, `"tournament_attempt_{i}"`, '
        '`"evosax_init"`, `"evosax_ask_{gen}"`, `"evosax_tell_{gen}"`. User '
        "code can fold its own names off the same root without collisions."
    ),
}


def render_page(slug: str, title: str, symbols: tuple[str, ...]) -> str:
    """Render one full API reference page as a markdown string."""
    intro = PAGE_INTROS.get(slug, "")
    parts: list[str] = [f"# {title}", ""]
    if intro:
        parts.append(intro)
        parts.append("")
    parts.append("## Quick links")
    parts.append("")
    for name in symbols:
        parts.append(f"- [`{name}`](#{_slugify(name)})")
    parts.append("")
    parts.append("---")
    parts.append("")

    # Resolve module path per symbol — used for the import line in each entry.
    for name in symbols:
        parts.append(render_entry(name, _module_of(name)))
        parts.append("")
        parts.append("---")
        parts.append("")
    # Strip the trailing separator.
    while parts and parts[-1] in ("---", ""):
        parts.pop()
    return "\n".join(parts).rstrip() + "\n"


def render_index() -> str:
    """Render the API landing page (`docs/api/index.md`)."""
    parts = [
        "# API Reference",
        "",
        "The public surface is split across the pages below, grouped by concern. "
        "The modelling workflow is re-exported at the top level, so "
        "`from jaxhybridmodels import MLPPredictor` works like "
        "`from jaxhybridmodels.predictors import MLPPredictor`. Lower-level "
        "pieces (kernels, penalties, losses, transforms, registries, UI) are "
        "imported from their submodule; each entry shows its import line.",
        "",
    ]
    for slug, title, symbols in PAGES:
        parts.append(f"## [{title}](/api/{slug})")
        parts.append("")
        # Two-column inline list of symbols, comma-separated.
        items = ", ".join(f"[`{s}`](/api/{slug}#{_slugify(s)})" for s in symbols)
        parts.append(items)
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Coverage check                                                              #
# --------------------------------------------------------------------------- #


def check_coverage() -> list[str]:
    """Return public-API symbols that appear in ``__all__`` but no PAGES group.

    A non-empty list means the docs are missing a symbol. CI fails if so.
    """
    documented: set[str] = set()
    for _, _, symbols in PAGES:
        documented.update(symbols)
    return sorted(set(jaxhybridmodels.__all__) - documented)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "docs" / "api",
        help="Output directory for generated markdown.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if generated content differs from on-disk files.",
    )
    args = parser.parse_args()

    missing = check_coverage()
    if missing:
        print(
            f"error: {len(missing)} public symbol(s) in __all__ have no docs entry: "
            f"{', '.join(missing)}",
            file=sys.stderr,
        )
        return 2

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    pages: dict[Path, str] = {out_dir / "index.md": render_index()}
    for slug, title, symbols in PAGES:
        pages[out_dir / f"{slug}.md"] = render_page(slug, title, symbols)

    if args.check:
        diffs: list[Path] = []
        for path, content in pages.items():
            if not path.exists() or path.read_text() != content:
                diffs.append(path)
        if diffs:
            print(
                "error: API docs out of sync; run `npm run docs:gen`. "
                f"Diffs in: {', '.join(str(p) for p in diffs)}",
                file=sys.stderr,
            )
            return 1
        print("API docs are up to date.")
        return 0

    for path, content in pages.items():
        path.write_text(content)
        print(f"wrote {path.relative_to(out_dir.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
