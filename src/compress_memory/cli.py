"""JSON command-line interface for finite-pool memory optimization.

This command operates on caller-audited candidates and supplied semantic labels.
It never calls an LLM. Optional oracle files replay fixed labels for a scheduling
experiment; they are not hidden historical ledgers for a live constructor.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from .core import (
    Candidate, CoverageState, Fact, Label, SerializationSpec,
    canonical_jsonl, lazy_verify, record_jsonl,
)
from .demo import run_demo


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON value: {value}")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=_reject_constant)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _rows(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _labels(value: Any, candidate_ids: set[str], fact_ids: set[str],
            source: str) -> dict[tuple[str, str], Label]:
    result: dict[tuple[str, str], Label] = {}
    for index, value in enumerate(_rows(value, source)):
        row = _mapping(value, f"{source}[{index}]")
        if set(row) != {"candidate_id", "fact_id", "label"}:
            raise ValueError(f"{source}[{index}] requires candidate_id, fact_id, label only")
        cid, fid = row["candidate_id"], row["fact_id"]
        if not isinstance(cid, str) or cid not in candidate_ids:
            raise ValueError(f"unknown candidate_id in {source}: {cid!r}")
        if not isinstance(fid, str) or fid not in fact_ids:
            raise ValueError(f"unknown fact_id in {source}: {fid!r}")
        pair = (cid, fid)
        if pair in result:
            raise ValueError(f"duplicate candidate/fact pair in {source}: {pair!r}")
        result[pair] = Label(row["label"])
    return result


def _measurement(name: str):
    if name == "utf8-bytes":
        return lambda text: len(text.encode("utf-8")), "UTF-8 bytes"
    try:
        import tiktoken
    except ImportError as exc:
        raise ValueError("cl100k_base requires the optional tiktoken tokenizer; install with "
                         "pip install -e '.[tokens]'") from exc
    encoding = tiktoken.get_encoding("cl100k_base")
    return lambda text: len(encoding.encode(text)), "cl100k_base tokens"


def _problem(data: Any, measure_name: str):
    obj = _mapping(data, "problem")
    required = {"context", "header", "facts", "candidates", "labels"}
    allowed = required | {"baseline_ids"}
    if not required <= set(obj) or set(obj) - allowed:
        raise ValueError("problem requires context, header, facts, candidates, labels; "
                         "only baseline_ids is optional")
    context = obj["context"]
    if not isinstance(context, str) or not context.strip():
        raise ValueError("context must be a nonempty evidence/verifier version identifier")
    header = _mapping(obj["header"], "header")
    dates = _mapping(header.get("sessions"), "header.sessions")
    if any(not isinstance(s, str) or not s or not isinstance(d, str) or not d.strip()
           for s, d in dates.items()):
        raise ValueError("header.sessions must map nonempty session IDs to date strings")
    # Bind the actual date/header context, not only an arbitrary caller label.
    bound_context = sha256(record_jsonl({
        "declared_context": context, "header": header,
        "semantic_view_version": "text-and-sessions-v1",
    }).encode("utf-8")).hexdigest()
    measure, unit = _measurement(measure_name)
    facts = []
    for index, value in enumerate(_rows(obj["facts"], "facts")):
        row = _mapping(value, f"facts[{index}]")
        if set(row) != {"id", "text", "sessions"}:
            raise ValueError(f"facts[{index}] requires id, text, sessions only")
        fact = Fact(row["id"], row["text"], row["sessions"])
        if not set(fact.sessions) <= set(dates):
            raise ValueError(f"unknown session scope for fact {fact.id}")
        facts.append(fact)
    candidates = []
    for index, value in enumerate(_rows(obj["candidates"], "candidates")):
        row = _mapping(value, f"candidates[{index}]")
        required_candidate = {"id", "record", "grounded_context"}
        if not required_candidate <= set(row) or set(row) - required_candidate - {"cost"}:
            raise ValueError(f"candidates[{index}] requires id, record, grounded_context; "
                             "only cost is optional")
        if row["grounded_context"] != context:
            raise ValueError(f"candidate grounding context mismatch: {row['id']}")
        record = _mapping(row["record"], f"candidates[{index}].record")
        cost = measure(record_jsonl(record))
        if "cost" in row and (type(row["cost"]) is not int or row["cost"] != cost):
            raise ValueError(f"candidate cost does not match {unit}: {row['id']}")
        candidate = Candidate(row["id"], record, cost, bound_context)
        if not set(candidate.record["sessions"]) <= set(dates):
            raise ValueError(f"unknown session scope for candidate {candidate.id}")
        candidates.append(candidate)
    labels = _labels(obj["labels"], {c.id for c in candidates}, {f.id for f in facts}, "labels")
    state = CoverageState(facts, candidates, bound_context, labels)
    baseline = obj.get("baseline_ids")
    if baseline is not None:
        _rows(baseline, "baseline_ids")
        if any(not isinstance(cid, str) for cid in baseline):
            raise ValueError("baseline_ids must contain candidate IDs")
    return state, SerializationSpec(header, measure, unit), baseline


def solve_problem(args: argparse.Namespace) -> dict[str, Any]:
    if args.pair_budget < 0 or args.batch_size <= 0:
        raise ValueError("pair-budget must be nonnegative and batch-size must be positive")
    if args.pair_budget and args.oracle_labels is None:
        raise ValueError("a positive pair-budget requires --oracle-labels for offline replay; "
                         "this CLI has no live verifier")
    state, spec, baseline = _problem(_load(args.problem), args.measure)
    oracle_labels = {}
    if args.oracle_labels is not None:
        oracle_labels = _labels(_load(args.oracle_labels), set(state.by_candidate),
                                set(state.by_fact), "oracle labels")

    def oracle(requests):
        return {(r.candidate_id, r.fact_id):
                oracle_labels.get((r.candidate_id, r.fact_id), Label.UNKNOWN)
                for r in requests}

    result = lazy_verify(state, oracle, pair_budget=args.pair_budget,
                         batch_size=args.batch_size, serialization=spec,
                         baseline_ids=baseline)
    chosen = tuple(state.by_candidate[cid] for cid in result.solution.ids)
    header = json.loads(record_jsonl(spec.header))
    return {
        "schema_version": 1,
        "verification_mode": "offline-label-replay" if args.oracle_labels else "known-labels",
        "status": result.status,
        "reason": result.reason,
        "selected_ids": list(result.solution.ids),
        "records": [json.loads(record_jsonl(c.record)) for c in chosen],
        "header": header,
        "memory_jsonl": canonical_jsonl(spec.header, chosen),
        "cost_unit": result.cost_unit,
        "record_cost": result.solution.cost,
        "serialized_cost": result.serialization_cost,
        "matrix_record_cost": result.matrix_solution.cost,
        "optimistic_record_cost": result.lower_bound,
        "gap": result.gap,
        "matrix_gap": result.matrix_gap,
        "attempted_pair_checks": result.pair_checks,
        "deployment_audit": "not_run",
        "context_digest": state.context,
        "scope": "fixed candidate pool, supplied grounding and judgments, additive record costs",
    }


def _write_result(data: Any, output: Path | None, protected: Sequence[Path]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(text, end="")
        return
    resolved = output.resolve()
    if any(resolved == path.resolve() for path in protected):
        raise ValueError("output must not overwrite an input problem or oracle file")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         prefix="." + output.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verified memory cover optimization; no live model calls.")
    commands = p.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run the synthetic fixed-label example")
    demo.add_argument("--output", type=Path)
    solve = commands.add_parser("solve", help="select from caller-audited JSON candidates")
    solve.add_argument("problem", type=Path)
    solve.add_argument("--output", type=Path)
    solve.add_argument("--measure", choices=("utf8-bytes", "cl100k_base"), default="utf8-bytes")
    solve.add_argument("--pair-budget", type=int, default=0)
    solve.add_argument("--batch-size", type=int, default=8)
    solve.add_argument("--oracle-labels", type=Path,
                       help="static pair labels for an offline scheduler replay")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "demo":
            result, protected = run_demo(), []
        else:
            protected = [args.problem] + ([args.oracle_labels] if args.oracle_labels else [])
            if args.output is not None and any(args.output.resolve() == p.resolve() for p in protected):
                raise ValueError("output must not overwrite an input problem or oracle file")
            result = solve_problem(args)
        _write_result(result, args.output, protected)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
