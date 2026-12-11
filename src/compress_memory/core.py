"""Provider-free reference kernel for verified conversational-memory selection.

All guarantees concern a fixed fact universe, a finite candidate pool, and the
supplied judgments. They do not certify extraction completeness or truth. The
caller must bind ``context`` to the permitted evidence, dates, verifier/model,
and rubric versions, and independently audit every candidate's grounding.
No metadata citation is treated as entailment. No historical ledger is read.
Only record text and session scope enter semantic judgments; essential speaker,
modality, and event information must be explicit in that text. Supporting typed
semantic fields requires extending the verifier view and cache key together.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from numbers import Integral
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


class Label(str, Enum):
    ENTAILED = "ENTAILED"
    PARTIAL = "PARTIAL"
    PLAUSIBLE = "PLAUSIBLE"
    ABSENT = "ABSENT"
    CONTRADICTED = "CONTRADICTED"
    UNKNOWN = "UNKNOWN"


class CoverInfeasible(ValueError):
    """No conservative feasible cover exists; supply audited fallback records."""


class SerializationError(ValueError):
    """Measured costs do not match the declared additive serialization model."""


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if value > 2**52:
        raise ValueError(f"{name} is too large for exact integer-cost accounting")
    return int(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _scope(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("sessions must be a nonempty list or tuple")
    return tuple(sorted({_text(s, "session") for s in value}))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("JSON object keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def record_jsonl(record: Mapping[str, Any]) -> str:
    """Canonical, sorted-key, compact UTF-8-compatible JSON plus one newline."""
    return json.dumps(_plain(record), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n"


def record_view(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The exact immutable semantic view shared by oracle requests and cache keys."""
    return MappingProxyType({"text": record["text"], "sessions": _scope(record["sessions"])})


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    sessions: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.id, "fact id")
        _text(self.text, "fact text")
        object.__setattr__(self, "sessions", _scope(self.sessions))


@dataclass(frozen=True)
class Candidate:
    id: str
    record: Mapping[str, Any]
    cost: int
    grounded_context: str

    def __post_init__(self) -> None:
        _text(self.id, "candidate id")
        _text(self.grounded_context, "grounded_context")
        obj = json.loads(record_jsonl(self.record))
        _text(obj.get("text"), "record text")
        _scope(obj.get("sessions"))
        object.__setattr__(self, "record", _freeze(obj))
        object.__setattr__(self, "cost", _integer(self.cost, "candidate cost"))


def canonical_jsonl(header: Mapping[str, Any], records: Iterable[Any]) -> str:
    return record_jsonl(header) + "".join(
        record_jsonl(r.record if isinstance(r, Candidate) else r) for r in records)


@dataclass(frozen=True)
class SerializationSpec:
    header: Mapping[str, Any]
    measure: Callable[[str], int]
    unit: str

    def __post_init__(self) -> None:
        _text(self.unit, "cost unit")
        object.__setattr__(self, "header", _freeze(json.loads(record_jsonl(self.header))))

    def validate_costs(self, candidates: Sequence[Candidate]) -> None:
        for c in candidates:
            if _integer(self.measure(record_jsonl(c.record)), "measurement") != c.cost:
                raise SerializationError(f"record cost mismatch: {c.id}")

    def check(self, candidates: Sequence[Candidate]) -> int:
        """Measure this complete stream and reject mismatch with its additive cost.

        Passing this check does not prove additivity for every alternative subset.
        Matrix bounds refer to the supplied additive-cost model; interpreting them
        as complete-stream bounds additionally requires global additivity.
        """
        self.validate_costs(candidates)
        header_cost = _integer(self.measure(record_jsonl(self.header)), "header cost")
        actual = _integer(self.measure(canonical_jsonl(self.header, candidates)), "stream cost")
        if actual != header_cost + sum(c.cost for c in candidates):
            raise SerializationError("complete-stream cost is not additive")
        return actual


@dataclass(frozen=True)
class EdgeRequest:
    candidate_id: str
    fact_id: str
    record: Mapping[str, Any]
    fact: Fact


class CoverageState:
    """Explicit immutable judgments; aliases share text/scope/context cache keys.

    UNKNOWN remains an upper-bound possibility, never a negative judgment.
    Attempted unresolved edges are remembered to prevent automatic retry-until-
    favorable behavior. Context must change for a deliberately new adjudication.
    """

    def __init__(self, facts: Iterable[Fact], candidates: Iterable[Candidate],
                 context: str, labels: Mapping[tuple[str, str], Label | str] | None = None):
        self.facts, self.candidates = tuple(facts), tuple(candidates)
        self.context = _text(context, "context")
        self.by_fact = {f.id: f for f in self.facts}
        self.by_candidate = {c.id: c for c in self.candidates}
        if len(self.by_fact) != len(self.facts) or len(self.by_candidate) != len(self.candidates):
            raise ValueError("fact and candidate IDs must be unique within their namespaces")
        if any(c.grounded_context != self.context for c in self.candidates):
            raise ValueError("candidate grounding context mismatch")
        if sum(c.cost for c in self.candidates) > 2**52:
            raise ValueError("pool cost exceeds exact integer-cost accounting range")
        self._labels: dict[str, Label] = {}
        self._attempted: set[str] = set()
        self._commit(labels or {})

    def semantic_key(self, candidate_id: str, fact_id: str) -> str:
        c, f = self.by_candidate[candidate_id], self.by_fact[fact_id]
        data = {"context": self.context, "record": record_view(c.record),
                "fact_text": f.text, "fact_sessions": f.sessions}
        return sha256(record_jsonl(data).encode("utf-8")).hexdigest()

    def label_for(self, candidate_id: str, fact_id: str) -> Label:
        return self._labels.get(self.semantic_key(candidate_id, fact_id), Label.UNKNOWN)

    def set_label(self, candidate_id: str, fact_id: str, label: Label | str) -> None:
        """Record an explicit external judgment; contradictory relabeling is forbidden."""
        self._commit({(candidate_id, fact_id): label})

    def _commit(self, labels: Mapping[tuple[str, str], Label | str]) -> None:
        pending: dict[str, Label] = {}
        for pair, raw in labels.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("judgment keys must be (candidate_id, fact_id) pairs")
            key, label = self.semantic_key(*pair), Label(raw)
            if label == Label.UNKNOWN:
                continue
            prior = pending.get(key, self._labels.get(key))
            if prior is not None and prior != label:
                raise ValueError("conflicting judgments for identical semantic input")
            pending[key] = label
        self._labels.update(pending)  # One atomic commit after all validation succeeds.

    def matrix(self, optimistic: bool = False) -> np.ndarray:
        return np.array([[self.label_for(c.id, f.id) == Label.ENTAILED or
                          (optimistic and self.label_for(c.id, f.id) == Label.UNKNOWN)
                          for c in self.candidates] for f in self.facts], dtype=float
                        ).reshape(len(self.facts), len(self.candidates))


@dataclass(frozen=True)
class CoverSolution:
    ids: tuple[str, ...]
    cost: int


def _selection(state: CoverageState, ids: Iterable[str]) -> CoverSolution:
    chosen = tuple(ids)
    if len(chosen) != len(set(chosen)) or any(i not in state.by_candidate for i in chosen):
        raise ValueError("selection must contain distinct existing candidate IDs")
    if any(not any(state.label_for(c, f.id) == Label.ENTAILED for c in chosen)
           for f in state.facts):
        raise CoverInfeasible("selection has unverified or uncovered obligations")
    return CoverSolution(chosen, sum(state.by_candidate[c].cost for c in chosen))


def solve_cover(state: CoverageState, optimistic: bool = False) -> CoverSolution:
    """Exact integer optimum of the current finite lower or upper coverage matrix."""
    if not state.facts:
        return CoverSolution((), 0)
    a = state.matrix(optimistic)
    if not state.candidates or np.any(a.sum(axis=1) == 0):
        raise CoverInfeasible("at least one fact has no admissible covering candidate")
    costs = np.array([c.cost for c in state.candidates], dtype=float)
    r = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(0, 1),
             constraints=LinearConstraint(a, 1, np.inf), options={"mip_rel_gap": 0.0})
    if r.status != 0 or r.x is None:
        raise RuntimeError(f"MILP did not certify an optimum: {r.message}")
    x = np.rint(r.x)
    if np.max(np.abs(r.x - x)) > 1e-6 or np.any(a @ x < 1 - 1e-7):
        raise RuntimeError("MILP returned an invalid integer cover")
    ids = tuple(c.id for c, v in zip(state.candidates, x) if v == 1)
    cost = sum(state.by_candidate[i].cost for i in ids)
    if not np.isclose(cost, r.fun, atol=1e-6, rtol=1e-12):
        raise RuntimeError("MILP objective failed independent recomputation")
    return CoverSolution(ids, cost)


@dataclass(frozen=True)
class DualSolution:
    objective: float
    prices: Mapping[str, float]


def lp_duals(state: CoverageState, optimistic: bool = False) -> DualSolution:
    """LP dual prices in the same supplied cost units; not intrinsic fact importance."""
    if not state.facts:
        return DualSolution(0.0, {})
    a = state.matrix(optimistic)
    if not state.candidates or np.any(a.sum(axis=1) == 0):
        raise CoverInfeasible("LP has an uncovered fact")
    c = np.array([v.cost for v in state.candidates], dtype=float)
    r = linprog(c, A_ub=-a, b_ub=-np.ones(len(state.facts)),
                bounds=(0, None), method="highs")
    if not r.success:
        raise RuntimeError(f"LP failed: {r.message}")
    y = -r.ineqlin.marginals
    if (np.any(y < -1e-7) or np.any(a.T @ y > c + 1e-6) or
            np.any(a @ r.x < 1 - 1e-7) or
            not np.isclose(y.sum(), r.fun, atol=1e-6, rtol=1e-10)):
        raise RuntimeError("LP primal/dual certificate failed")
    return DualSolution(float(r.fun), {f.id: float(v) for f, v in zip(state.facts, y)})


@dataclass(frozen=True)
class PatchPlan:
    removed_ids: tuple[str, ...]
    fixed_ids: tuple[str, ...]
    residual_fact_ids: tuple[str, ...]
    removable_cost: int
    priority: float


def make_patch_plan(state: CoverageState, incumbent_ids: Iterable[str],
                    remove_ids: Iterable[str], repeat_count: int = 0) -> PatchPlan:
    """Residual obligations after freezing the outside records; no new-fact anchor.

    Priority is a simple removable-cost-per-obligation heuristic discounted for
    repeated attempts. It is not a prediction or proof of compression savings.
    """
    incumbent = _selection(state, incumbent_ids)
    removed = tuple(remove_ids)
    repeat = _integer(repeat_count, "repeat_count")
    if len(removed) != len(set(removed)) or not set(removed) <= set(incumbent.ids):
        raise ValueError("removed IDs must be a distinct subset of the incumbent")
    fixed = tuple(c for c in incumbent.ids if c not in set(removed))
    residual = tuple(f.id for f in state.facts if not any(
        state.label_for(c, f.id) == Label.ENTAILED for c in fixed))
    cost = sum(state.by_candidate[c].cost for c in removed)
    return PatchPlan(removed, fixed, residual, cost,
                     cost / max(1, len(residual)) / (1 + repeat))


@dataclass(frozen=True)
class SearchResult:
    solution: CoverSolution
    matrix_solution: CoverSolution
    lower_bound: int
    gap: int
    matrix_gap: int
    pair_checks: int
    status: str
    reason: str
    serialization_cost: int | None = None
    cost_unit: str = "caller_units"


def lazy_verify(state: CoverageState,
                oracle: Callable[[tuple[EdgeRequest, ...]], Mapping[tuple[str, str], Label | str]],
                pair_budget: int, batch_size: int = 8,
                deployment_guard: Callable[[tuple[Candidate, ...], tuple[Fact, ...]], bool] | None = None,
                serialization: SerializationSpec | None = None,
                baseline_ids: Iterable[str] | None = None) -> SearchResult:
    """Conservative active verification with a hard *attempted pair* budget.

    A caller-supplied feasible baseline is assumed deployable. Otherwise the
    initial conservative optimum is that baseline. A cheaper final selection may
    undergo an optional whole-memory operational audit. A veto returns baseline.
    Invalid oracle batches change no labels; failed and UNKNOWN attempts consume
    budget and are not automatically retried. Optimistic bounds are conditional
    on existing judgments being correct and cannot establish global language
    optimality. Serialization mismatch raises before any deployment is approved.
    The returned stream is measured exactly when a SerializationSpec is supplied.
    Lower bounds and gaps certify the additive record-cost model; complete-stream
    interpretations additionally assume additivity for every candidate selection.
    """
    budget, batch = _integer(pair_budget, "pair_budget"), _integer(batch_size, "batch_size")
    if batch == 0:
        raise ValueError("batch_size must be positive")
    baseline = _selection(state, baseline_ids) if baseline_ids is not None else solve_cover(state)
    if serialization:
        serialization.validate_costs(state.candidates)
        serialization.check(tuple(state.by_candidate[i] for i in baseline.ids))
    best, used, reason = baseline, 0, "pair_budget_exhausted"
    while True:
        verified, optimistic = solve_cover(state), solve_cover(state, optimistic=True)
        if verified.cost < best.cost:
            best = verified  # Preserve the current incumbent on equal-cost ties.
        if verified.cost == optimistic.cost:
            reason = "bound_closed"
            break
        if used >= budget:
            break
        requests, semantic_keys = [], set()
        for f in state.facts:
            if any(state.label_for(cid, f.id) == Label.ENTAILED for cid in optimistic.ids):
                continue  # This row is already certified by the optimistic selection.
            for cid in optimistic.ids:
                key = state.semantic_key(cid, f.id)
                if (state.label_for(cid, f.id) == Label.UNKNOWN and
                        key not in state._attempted and key not in semantic_keys):
                    requests.append(EdgeRequest(cid, f.id, record_view(state.by_candidate[cid].record), f))
                    semantic_keys.add(key)
                    break  # Try one edge per uncovered row, then re-solve the master.
        requests = requests[:min(batch, budget - used)]
        if not requests:
            reason = "unresolved_attempted_edges"
            break
        state._attempted.update(state.semantic_key(r.candidate_id, r.fact_id) for r in requests)
        used += len(requests)  # Reserve the budget before calling external code.
        try:
            response = oracle(tuple(requests))
        except Exception as exc:
            reason = f"oracle_error:{type(exc).__name__}"
            break
        expected = {(r.candidate_id, r.fact_id) for r in requests}
        try:
            if not isinstance(response, Mapping) or set(response) != expected:
                raise ValueError("oracle must return exactly the requested pair keys")
            state._commit(response)
        except (ValueError, TypeError, KeyError) as exc:
            reason = f"oracle_invalid:{type(exc).__name__}"
            break
    verified, optimistic = solve_cover(state), solve_cover(state, optimistic=True)
    if verified.cost < best.cost:
        best = verified
    chosen = tuple(state.by_candidate[i] for i in best.ids)
    full_cost = serialization.check(chosen) if serialization else None
    veto = False
    if deployment_guard is not None and best.cost < baseline.cost:
        try:
            accepted = deployment_guard(chosen, state.facts)
            veto = type(accepted) is not bool or not accepted
            if veto:
                reason = "deployment_veto"
        except Exception as exc:
            veto, reason = True, f"deployment_guard_error:{type(exc).__name__}"
        if veto:
            best = baseline
            chosen = tuple(state.by_candidate[i] for i in best.ids)
            full_cost = serialization.check(chosen) if serialization else None
    _selection(state, best.ids)
    gap = best.cost - optimistic.cost
    if gap < 0:
        raise RuntimeError("optimistic bound exceeds verified incumbent")
    closed = gap == 0 and not veto
    return SearchResult(best, verified, optimistic.cost, gap,
                        verified.cost - optimistic.cost, used,
                        "closed" if closed else "partial", "bound_closed" if closed else reason,
                        full_cost, serialization.unit if serialization else "caller_units")
