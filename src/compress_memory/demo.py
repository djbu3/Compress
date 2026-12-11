"""Synthetic scheduling demo. No model calls; units are UTF-8 bytes, not tokens."""
import json
from .core import (
    Candidate, CoverageState, Fact, Label, SerializationSpec,
    lazy_verify, record_jsonl, solve_cover,
)


def run_demo():
    context = "synthetic-only|scope:s1|date:2026-12-11|oracle:fixed-v1|rubric:full-v1"
    facts = (
        Fact("A", "Rae prefers blue.", ("s1",)),
        Fact("B", "Rae prefers green.", ("s1",)),
        Fact("C", "Rae prefers jazz.", ("s1",)),
        Fact("D", "Rae prefers classical music.", ("s1",)),
    )
    measure = lambda s: len(s.encode("utf-8"))
    header = {"group_id": "synthetic_demo", "sessions": {"s1": "2026-12-11"}}
    serializer = SerializationSpec(header, measure, "UTF-8 bytes")

    def candidate(cid, text):
        payload = {"text": text, "sessions": ["s1"], "fact_ids": [],
                   "source_ids": ["synthetic"], "entities": ["Rae"], "hashtags": []}
        return Candidate(cid, payload, measure(record_jsonl(payload)), context)

    atoms = tuple(candidate("atom_" + f.id, f.text) for f in facts)
    proposals = (
        candidate("blue_green", "Rae prefers blue and green."),
        candidate("jazz_classical", "Rae prefers jazz and classical music."),
    )
    # Deliberately expensive distractors show that irrelevant coverage requests
    # can be skipped. This fixture is not evidence of a real LLM speedup.
    distractors = tuple(candidate("unused_" + str(i),
        "Synthetic irrelevant record " + str(i) + ": " + "padding " * 100)
        for i in range(20))
    all_candidates = atoms + proposals + distractors
    truth = {"atom_" + f.id: {f.id} for f in facts}
    truth.update({"blue_green": {"A", "B"}, "jazz_classical": {"C", "D"}})
    truth.update({c.id: set() for c in distractors})
    initial = {(c.id, f.id): (Label.ENTAILED if f.id in truth[c.id] else Label.ABSENT)
               for c in atoms for f in facts}
    state = CoverageState(facts, all_candidates, context, initial)
    baseline_ids = tuple(c.id for c in atoms)
    initial_unknown = sum(state.label_for(c.id, f.id) == Label.UNKNOWN
                          for c in all_candidates for f in facts)
    requests = []

    def oracle(batch):
        requests.extend((r.candidate_id, r.fact_id) for r in batch)
        return {(r.candidate_id, r.fact_id):
                (Label.ENTAILED if r.fact_id in truth[r.candidate_id] else Label.ABSENT)
                for r in batch}

    def fixture_guard(chosen, required):
        covered = set().union(*(truth[c.id] for c in chosen))
        return all(f.id in covered for f in required)

    result = lazy_verify(state, oracle, pair_budget=12, batch_size=4,
                         deployment_guard=fixture_guard,
                         serialization=serializer, baseline_ids=baseline_ids)
    fully_labeled = CoverageState(facts, all_candidates, context,
        {(c.id, f.id): Label.ENTAILED if f.id in truth[c.id] else Label.ABSENT
         for c in all_candidates for f in facts})
    exhaustive = solve_cover(fully_labeled)
    assert result.solution.cost == exhaustive.cost
    assert result.gap == 0
    assert not any(cid.startswith("unused_") for cid, fid in requests)
    return {
        "status": "synthetic_fixture_only_no_live_models",
        "cost_unit": serializer.unit,
        "facts": len(facts),
        "candidate_records": len(all_candidates),
        "baseline_complete_bytes": serializer.check(atoms),
        "selected_ids": list(result.solution.ids),
        "selected_complete_bytes": result.serialization_cost,
        "unknown_pairs_if_eagerly_checked": initial_unknown,
        "attempted_pair_checks": result.pair_checks,
        "unused_candidate_checks": sum(cid.startswith("unused_") for cid, fid in requests),
        "same_additive_optimum_as_full_matrix": result.solution.cost == exhaustive.cost,
        "remaining_gap_in_bytes": result.gap,
        "solver_status": result.status,
        "interpretation": "Validates control flow on a constructed fixed-label fixture; does not measure semantic accuracy, tokens, API latency, or research improvement.",
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
