"""FT-JMP: fixed-total joint Euclidean projection for AIM+GReM marginal release."""
from .solver import FTJMP, helmert
from .postprocess import (
    simplex_project,
    clip_only,
    apply_per_table,
    overlap_discrepancies,
    utility,
)

__all__ = [
    "FTJMP",
    "helmert",
    "simplex_project",
    "clip_only",
    "apply_per_table",
    "overlap_discrepancies",
    "utility",
]
