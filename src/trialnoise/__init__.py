"""Variance components of agent evals, and how many trials, repeats and tasks you need."""

from trialnoise._evalnoise.components import (
    Bootstrap,
    Components,
    Estimate,
    RunTerm,
    bootstrap,
    estimate,
)
from trialnoise._evalnoise.data import DataError, describe, load_trials, read_table, to_trials
from trialnoise._evalnoise.power import (
    Design,
    Resolved,
    mde,
    naive_false_positive_rate,
    optimal_repeats,
    plan,
    power_at,
    resolve,
    se_difference,
    tasks_needed,
)
from trialnoise._evalnoise.reml import reml
from trialnoise._evalnoise.simulate import simulate
from trialnoise.adapters import from_inspect, from_lm_eval

__version__ = "0.1.0"

__all__ = [
    "Bootstrap",
    "Components",
    "DataError",
    "Design",
    "Estimate",
    "Resolved",
    "RunTerm",
    "__version__",
    "bootstrap",
    "describe",
    "estimate",
    "from_inspect",
    "from_lm_eval",
    "load_trials",
    "mde",
    "naive_false_positive_rate",
    "optimal_repeats",
    "plan",
    "power_at",
    "read_table",
    "reml",
    "resolve",
    "se_difference",
    "simulate",
    "tasks_needed",
    "to_trials",
]
