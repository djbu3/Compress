"""Independent contract tests for the finite-matrix memory-search prototype.

These tests use synthetic labels and local callbacks. They do not contact a
model service and do not establish that an LLM's entailment judgments are true.
Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import itertools
import json
import random
import unittest

import compress_memory as vm


CONTEXT = "independent-test-context-v1"
SESSION = ("session_1",)


def fact(fid, text=None, sessions=SESSION):
    return vm.Fact(fid, text or f"Proposition {fid}.", tuple(sessions))


def candidate(cid, cost, text=None, sessions=SESSION, **metadata):
    record = {"text": text or f"Stored proposition in {cid}.",
              "sessions": list(sessions), **metadata}
    return vm.Candidate(cid, record, cost, CONTEXT)


def state_from_sets(sets, costs, fact_ids=("a", "b", "c"), unknown=()):
    """Build a specified binary oracle matrix without using the solver."""
    facts = tuple(fact(fid) for fid in fact_ids)
    candidates = tuple(candidate(cid, costs[cid]) for cid in sets)
    unknown = set(unknown)
    labels = {
        (cid, fid): (vm.Label.UNKNOWN if (cid, fid) in unknown else
                     vm.Label.ENTAILED if fid in covered else vm.Label.ABSENT)
        for cid, covered in sets.items() for fid in fact_ids
    }
    return vm.CoverageState(facts, candidates, CONTEXT, labels)


def fallback_state(extra_cost=25):
    sets = {"atom_a": {"a"}, "atom_b": {"b"}, "atom_c": {"c"},
            "combined": {"a", "b", "c"}}
    costs = {"atom_a": 10, "atom_b": 10, "atom_c": 10,
             "combined": extra_cost}
    return state_from_sets(sets, costs,
                           unknown={("combined", f) for f in ("a", "b", "c")})


def known_coverage(state, selected_ids, fact_ids):
    return all(any(state.label_for(cid, fid) == vm.Label.ENTAILED
                   for cid in selected_ids) for fid in fact_ids)


def exhaustive_optimum(sets, costs, fact_ids):
    """Independent enumeration of all subsets, suitable only for tiny tests."""
    wanted = set(fact_ids)
    names = tuple(sets)
    best = float("inf")
    for bits in itertools.product((False, True), repeat=len(names)):
        chosen = [cid for cid, bit in zip(names, bits) if bit]
        covered = set().union(*(sets[cid] for cid in chosen))
        if wanted <= covered:
            best = min(best, sum(costs[cid] for cid in chosen))
    return best


def wire(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"


class IntegerCoverTests(unittest.TestCase):
    def test_positive_lp_reduced_cost_can_improve_integer_solution(self):
        # Three pairs cost 10 each: LP=15, integer optimum=20. A triple
        # costing 18 has positive LP reduced cost (+3), yet improves the IP.
        pairs = {"ab": {"a", "b"}, "ac": {"a", "c"}, "bc": {"b", "c"}}
        base = state_from_sets(pairs, {cid: 10 for cid in pairs})
        self.assertEqual(vm.solve_cover(base).cost, 20)
        added = dict(pairs, abc={"a", "b", "c"})
        state = state_from_sets(added, {**{cid: 10 for cid in pairs}, "abc": 18})
        dual = vm.lp_duals(state)
        self.assertAlmostEqual(dual.objective, 15.0)
        reduced_cost = 18 - sum(dual.prices[f] for f in ("a", "b", "c"))
        self.assertAlmostEqual(reduced_cost, 3.0)
        solution = vm.solve_cover(state)
        self.assertEqual(solution.cost, 18)
        self.assertEqual(set(solution.ids), {"abc"})

        # The lazy verifier must discover this integer improvement as well;
        # filtering candidates solely by LP reduced cost would miss it.
        lazy_state = state_from_sets(
            added, {**{cid: 10 for cid in pairs}, "abc": 18},
            unknown={("abc", fid) for fid in ("a", "b", "c")})

        def oracle(requests):
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        lazy_result = vm.lazy_verify(lazy_state, oracle, pair_budget=3)
        self.assertEqual(lazy_result.solution.cost, 18)
        self.assertEqual(set(lazy_result.solution.ids), {"abc"})

    def test_unknown_edge_cannot_satisfy_a_required_fact(self):
        sets = {"all": {"a", "b", "c"}, "b_atom": {"b"}}
        state = state_from_sets(sets, {"all": 1, "b_atom": 10},
                                unknown={("all", "b")})
        conservative = vm.solve_cover(state)
        optimistic = vm.solve_cover(state, optimistic=True)
        self.assertEqual(conservative.cost, 11)
        self.assertEqual(set(conservative.ids), {"all", "b_atom"})
        self.assertEqual(optimistic.cost, 1)
        self.assertTrue(known_coverage(state, conservative.ids, ("a", "b", "c")))

    def test_small_complete_matrices_match_independent_enumeration(self):
        rng = random.Random(90210)
        for case in range(12):
            fids = tuple(f"f{i}" for i in range(4))
            sets = {f"atom_{i}": {fid} for i, fid in enumerate(fids)}
            costs = {cid: rng.randint(4, 9) for cid in sets}
            for j in range(4):
                cid = f"group_{j}"
                sets[cid] = {fid for fid in fids if rng.random() < 0.6}
                costs[cid] = rng.randint(1, 15)
            with self.subTest(case=case):
                state = state_from_sets(sets, costs, fids)
                solution = vm.solve_cover(state)
                self.assertEqual(solution.cost, exhaustive_optimum(sets, costs, fids))
                self.assertTrue(known_coverage(state, solution.ids, fids))

    def test_partial_matrix_bounds_bracket_known_hidden_oracle_optimum(self):
        rng = random.Random(1776)
        for case in range(6):
            fids = tuple(f"f{i}" for i in range(4))
            sets = {f"atom_{i}": {fid} for i, fid in enumerate(fids)}
            costs = {cid: 8 for cid in sets}
            unknown = set()
            for j in range(3):
                cid = f"group_{j}"
                sets[cid] = {fid for fid in fids if rng.random() < 0.6}
                costs[cid] = rng.randint(2, 13)
                unknown.update((cid, fid) for fid in fids if rng.random() < 0.75)
            state = state_from_sets(sets, costs, fids, unknown)

            def forbidden_oracle(_):
                raise AssertionError("A zero budget must not call the verifier")

            with self.subTest(case=case):
                result = vm.lazy_verify(state, forbidden_oracle, pair_budget=0)
                hidden_optimum = exhaustive_optimum(sets, costs, fids)
                self.assertLessEqual(result.lower_bound, hidden_optimum + 1e-8)
                self.assertGreaterEqual(result.solution.cost, hidden_optimum)
                self.assertTrue(known_coverage(state, result.solution.ids, fids))
                self.assertEqual(result.pair_checks, 0)


class LazyVerificationTests(unittest.TestCase):
    def test_does_not_query_unknown_edge_for_an_already_covered_row(self):
        # The fixed column is needed for C and already certifies A. Querying
        # pending->A wastes the only available pair check; only B is unresolved.
        state = state_from_sets(
            {"fixed": {"a", "c"}, "b_atom": {"b"}, "pending": {"b"}},
            {"fixed": 3, "b_atom": 10, "pending": 4},
            unknown={("pending", "a"), ("pending", "b")})
        seen = []

        def oracle(requests):
            seen.extend((r.candidate_id, r.fact_id) for r in requests)
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        result = vm.lazy_verify(state, oracle, pair_budget=1, batch_size=8)
        self.assertEqual(seen, [("pending", "b")])
        self.assertEqual(result.solution.cost, 7)
        self.assertEqual(set(result.solution.ids), {"fixed", "pending"})
        self.assertEqual(state.label_for("pending", "a"), vm.Label.UNKNOWN)

    def test_hard_pair_budget_returns_feasible_incumbent(self):
        state = fallback_state()
        requested = []

        def oracle(requests):
            requested.extend(requests)
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        result = vm.lazy_verify(state, oracle, pair_budget=2, batch_size=8)
        self.assertLessEqual(len(requested), 2)
        self.assertLessEqual(result.pair_checks, 2)
        self.assertEqual(result.solution.cost, 30)
        self.assertTrue(known_coverage(state, result.solution.ids, ("a", "b", "c")))
        self.assertTrue(any(state.label_for("combined", fid) == vm.Label.UNKNOWN
                            for fid in ("a", "b", "c")))

    def test_incomplete_batch_does_not_commit_partial_favorable_labels(self):
        state = fallback_state()

        def incomplete(requests):
            r = requests[0]
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED}

        result = vm.lazy_verify(state, incomplete, pair_budget=3, batch_size=3)
        self.assertEqual(result.solution.cost, 30)
        self.assertEqual(result.status, "partial")
        self.assertTrue(all(state.label_for("combined", f) == vm.Label.UNKNOWN
                            for f in ("a", "b", "c")))
        self.assertEqual(result.pair_checks, 3)

    def test_failed_batch_returns_baseline_and_keeps_labels_unknown(self):
        state = fallback_state()

        def failed(_):
            raise RuntimeError("simulated verifier transport failure")

        result = vm.lazy_verify(state, failed, pair_budget=3, batch_size=3)
        self.assertEqual(result.solution.cost, 30)
        self.assertEqual(result.status, "partial")
        self.assertTrue(all(state.label_for("combined", f) == vm.Label.UNKNOWN
                            for f in ("a", "b", "c")))

    def test_unknown_responses_are_not_automatically_resampled_until_favorable(self):
        state = fallback_state()
        seen = []

        def undecided(requests):
            seen.extend((r.candidate_id, r.fact_id) for r in requests)
            return {(r.candidate_id, r.fact_id): vm.Label.UNKNOWN for r in requests}

        result = vm.lazy_verify(state, undecided, pair_budget=20, batch_size=3)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), 3)
        self.assertEqual(result.solution.cost, 30)
        self.assertTrue(all(state.label_for("combined", f) == vm.Label.UNKNOWN
                            for f in ("a", "b", "c")))

        def should_not_retry(_):
            raise AssertionError("An unresolved cached attempt must not be resampled")

        again = vm.lazy_verify(state, should_not_retry, pair_budget=20, batch_size=3)
        self.assertEqual(again.pair_checks, 0)
        self.assertEqual(again.solution.cost, 30)

    def test_oracle_evidence_view_excludes_citation_metadata(self):
        facts = (fact("a", "A fact."),)
        candidates = (candidate("baseline", 20, "A fact."),
                      candidate("compact", 5, "A.", fact_ids=["a"],
                                source_ids=["untrusted_claim"], entities=["A"]))
        state = vm.CoverageState(facts, candidates, CONTEXT,
                                {("baseline", "a"): vm.Label.ENTAILED})
        observed = []

        def oracle(requests):
            for req in requests:
                observed.append(req.record)
                self.assertEqual(set(req.record), {"text", "sessions"})
                with self.assertRaises(TypeError):
                    req.record["text"] = "mutated"
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        result = vm.lazy_verify(state, oracle, pair_budget=1)
        self.assertEqual(len(observed), 1)
        self.assertEqual(result.solution.cost, 5)

    def test_deployment_audit_veto_retains_original_baseline(self):
        state = fallback_state()
        audited = []

        def oracle(requests):
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        def veto(candidates, facts):
            audited.append((tuple(c.id for c in candidates), tuple(f.id for f in facts)))
            return False

        result = vm.lazy_verify(state, oracle, pair_budget=3, batch_size=3,
                                deployment_guard=veto)
        self.assertTrue(audited)
        self.assertEqual(result.solution.cost, 30)
        self.assertEqual(set(result.solution.ids), {"atom_a", "atom_b", "atom_c"})
        self.assertGreater(result.gap, 0)
        self.assertEqual(result.matrix_solution.cost, 25)

    def test_false_oracle_entailed_is_not_a_semantic_truth_certificate(self):
        # The synthetic oracle lies. The separate deployment auditor is allowed
        # to reject that result; a solved matrix cannot override its decision.
        facts = (fact("city", "John lives in Seoul."),)
        candidates = (candidate("baseline", 30, "John lives in Seoul."),
                      candidate("wrong", 5, "John lives in Busan."))
        state = vm.CoverageState(facts, candidates, CONTEXT,
                                {("baseline", "city"): vm.Label.ENTAILED})

        def lying_oracle(requests):
            return {(r.candidate_id, r.fact_id): vm.Label.ENTAILED for r in requests}

        def semantic_guard(chosen, _facts):
            return all("Busan" not in c.record["text"] for c in chosen)

        result = vm.lazy_verify(state, lying_oracle, pair_budget=1,
                                deployment_guard=semantic_guard)
        self.assertEqual(set(result.solution.ids), {"baseline"})
        self.assertEqual(result.matrix_solution.cost, 5)
        self.assertEqual(result.solution.cost, 30)


class IdentityAndPatchTests(unittest.TestCase):
    def test_temporal_and_semantic_identity_do_not_come_from_fact_ids(self):
        text = "John practices kickboxing."
        facts = (fact("original", text), fact("alias", text),
                 fact("later", text, ("session_2",)),
                 fact("different", "John stopped practicing kickboxing."))
        candidates = (candidate("record", 10, text, fact_ids=["later"]),
                      candidate("metadata_alias", 11, text, fact_ids=["invented"]),
                      candidate("later_record", 10, text, ("session_2",)))
        state = vm.CoverageState(facts, candidates, CONTEXT)
        state.set_label("record", "original", vm.Label.ENTAILED)
        self.assertEqual(state.label_for("metadata_alias", "alias"), vm.Label.ENTAILED)
        self.assertEqual(state.label_for("record", "later"), vm.Label.UNKNOWN)
        self.assertEqual(state.label_for("record", "different"), vm.Label.UNKNOWN)
        self.assertEqual(state.label_for("later_record", "original"), vm.Label.UNKNOWN)
        with self.assertRaises(ValueError):
            state.set_label("record", "original", vm.Label.ABSENT)

    def test_wrong_grounding_context_is_rejected(self):
        c = vm.Candidate("stale", {"text": "A.", "sessions": ["session_1"]},
                         10, "another-context")
        with self.assertRaises(ValueError):
            vm.CoverageState((fact("a"),), (c,), CONTEXT)

    def test_patch_residual_obligations_account_for_overlap(self):
        state = state_from_sets({"ab": {"a", "b"}, "bc": {"b", "c"}},
                                {"ab": 10, "bc": 10})
        one = vm.make_patch_plan(state, ("ab", "bc"), ("ab",))
        self.assertEqual(set(one.residual_fact_ids), {"a"})
        self.assertEqual(one.removable_cost, 10)
        both = vm.make_patch_plan(state, ("ab", "bc"), ("ab", "bc"))
        self.assertEqual(set(both.residual_fact_ids), {"a", "b", "c"})
        self.assertEqual(both.removable_cost, 20)


class SerializationTests(unittest.TestCase):
    def test_header_and_metadata_are_charged_in_full_stream(self):
        header = {"group_id": "conversation", "sessions": {"session_1": "2026-01-01"}}
        record = {"text": "A.", "sessions": ["session_1"],
                  "fact_ids": ["fact_1"], "source_ids": ["turn_42"],
                  "entities": ["John"], "hashtags": ["#activity"]}
        c = vm.Candidate("a", record, len(wire(record)), CONTEXT)
        spec = vm.SerializationSpec(header=header, measure=len, unit="characters")
        actual = spec.check((c,))
        self.assertEqual(actual, len(wire(header) + wire(record)))
        self.assertGreater(actual, len(record["text"]))
        undercharged = vm.Candidate("bad", record, len(record["text"]), CONTEXT)
        with self.assertRaises(vm.SerializationError):
            spec.check((undercharged,))

    def test_nonadditive_measure_fails_closed(self):
        # A deliberately nonadditive measurement reveals implementations that
        # optimize record sums but silently report those as full-stream costs.
        header = {"sessions": {"session_1": "date"}}
        measure = lambda text: len(text) ** 2
        record = {"text": "A.", "sessions": ["session_1"]}
        c = vm.Candidate("a", record, measure(wire(record)), CONTEXT)
        spec = vm.SerializationSpec(header=header, measure=measure, unit="synthetic")
        with self.assertRaises(vm.SerializationError):
            spec.check((c,))


if __name__ == "__main__":
    unittest.main()
