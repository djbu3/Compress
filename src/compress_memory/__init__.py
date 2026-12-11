"""Verified memory selection over a finite, externally grounded candidate pool."""

from .core import (
    Candidate,
    CoverInfeasible,
    CoverageState,
    CoverSolution,
    DualSolution,
    EdgeRequest,
    Fact,
    Label,
    PatchPlan,
    SearchResult,
    SerializationError,
    SerializationSpec,
    canonical_jsonl,
    lazy_verify,
    lp_duals,
    make_patch_plan,
    record_jsonl,
    record_view,
    solve_cover,
)

__version__ = "0.1.0"

__all__ = [
    "Candidate", "CoverInfeasible", "CoverageState", "CoverSolution",
    "DualSolution", "EdgeRequest", "Fact", "Label", "PatchPlan", "SearchResult",
    "SerializationError", "SerializationSpec", "canonical_jsonl", "lazy_verify",
    "lp_duals", "make_patch_plan", "record_jsonl", "record_view", "solve_cover",
]
