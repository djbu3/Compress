# Compress

**Compress selects a compact conversational memory from a finite candidate pool while preserving every operational fact supported by the supplied coverage judgments.** It combines integer set cover with selective verification: confirmed coverage gives a feasible solution, unresolved coverage gives an optimistic bound, and the difference guides further checks.

This is a provider-independent research kernel. The included examples use synthetic facts and fixed oracle labels. Live candidate generation, source-grounding audits, and model-backed verification are integration responsibilities.

## Install

Python 3.11 or newer is required.

```bash
pip install -e .
```

For the optional `cl100k_base` token counter:

```bash
pip install -e '.[tokens]'
```

## Quick start

Run the deterministic synthetic demonstration:

```bash
python -m compress_memory demo
```

Solve the supplied example with its offline oracle labels:

```bash
python -m compress_memory solve examples/problem.json \
  --oracle-labels examples/oracle_labels.json \
  --pair-budget 24 \
  --batch-size 8 \
  --output results/selection.json
```

The console entry point supports the same commands:

```bash
compress-memory demo
```

Omit `--output` to print the result to standard output. The default `--pair-budget 0` returns a cover using only judgments already supplied in the problem. A positive pair budget requires `--oracle-labels`, which replays a fixed label table locally without contacting a model service.

## Problem format

A problem JSON object contains:

| Field | Meaning |
| --- | --- |
| `context` | Versioned identifier for the permitted evidence, relevant dates and header, verifier, and evaluation rules. |
| `header` | Shared JSON object included in the serialized memory. Its `sessions` object maps session IDs to date strings. |
| `facts` | Operational obligations: objects with `id`, `text`, and `sessions`. |
| `candidates` | Objects with `id`, `record`, and `grounded_context`. Each record requires `text` and a nonempty `sessions` array. |
| `labels` | Existing judgments, each with `candidate_id`, `fact_id`, and `label`. |
| `baseline_ids` | Optional IDs of a known deployable candidate selection with verified coverage of every operational fact. Otherwise, the initial conservative optimum supplies the baseline. |

Candidate costs are calculated from their canonical serialized records. An optional candidate `cost` must match that calculation. All fact and candidate session IDs must occur in `header.sessions`. A candidate's `grounded_context` must equal the problem's `context`. This equality is an admission check for an external grounding decision; the kernel does not itself establish that the candidate is supported by the evidence. The CLI additionally binds the actual header into the internal context digest.

Supported labels are `ENTAILED`, `PARTIAL`, `PLAUSIBLE`, `ABSENT`, `CONTRADICTED`, and `UNKNOWN`. Only `ENTAILED` supplies conservative coverage. `UNKNOWN` remains a possibility in the optimistic problem. The other labels supply no coverage.

The semantic view used by coverage requests and cache keys contains **record text and session scope only**. Speaker attribution, modality, event dates, and causal details must therefore be explicit in the text whenever they are required. Extra metadata is included in serialization cost but does not establish entailment. Adding semantic fields requires extending the verifier view and cache key together.

## Interpreting a result

The solver returns the selected IDs, additive record cost, optimistic lower bound, remaining gap, number of attempted pair checks, and termination reason. It also measures the complete serialized stream when a serialization specification is supplied.

In CLI output, `record_cost` excludes the common header, `serialized_cost` includes it, and `optimistic_record_cost` is the lower bound for record cost. `matrix_record_cost` and `matrix_gap` describe the best verified matrix solution. `attempted_pair_checks` records the verification budget consumed. The `memory_jsonl` string is the charged payload for the next memory step; the surrounding result JSON is diagnostic output and should not be forwarded as additional memory.

The CLI reports `deployment_audit: "not_run"`. A live whole-memory audit must be supplied through the Python integration.

- A `closed` result establishes an optimum **for the fixed fact universe, finite candidate pool, supplied labels, and additive record-cost model**, assuming those labels are correct.
- A `partial` result retains a verified feasible selection and reports the remaining bound gap. Budget exhaustion, unresolved judgments, and verifier errors can leave a gap.
- Equal-cost alternatives preserve the incumbent. The Python API can apply a whole-memory deployment guard to a cheaper proposed selection and return the baseline on a veto or guard failure.

These bounds do not establish source-extraction completeness, factual truth, or optimality over memories that have not been generated. A valid conservative baseline is required; an infeasible initial pool raises an error.

## Cost accounting

The default measure is the UTF-8 byte length of canonical JSON Lines. All record fields are charged, and a shared header is charged once. UTF-8 byte length is additive for the concatenated stream.

An optional tokenizer measure is available:

```bash
python -m compress_memory solve examples/problem.json \
  --oracle-labels examples/oracle_labels.json \
  --pair-budget 24 \
  --measure cl100k_base \
  --output results/token_selection.json
```

The implementation verifies that the baseline and returned complete stream agree with the additive record accounting and raises `SerializationError` on a mismatch. Tokenization can depend on concatenation boundaries. Passing these checks does not prove additivity for every alternative subset; interpreting matrix bounds as complete-stream token bounds requires that additional property.

## Evidence boundaries

At an update, the constructor should use only the currently stored memory and the newly received session. Historical transcripts, discarded candidates, and complete old fact ledgers must not become an uncounted side memory.

An independent audit may keep original-source facts to measure forgetting, but its contents and findings must not feed candidate generation, selection, or repair. The constructor's optional deployment guard may compare the permitted previous memory with a proposal to catch omissions in operational fact extraction. This guard is separate from held-out evaluation.

Cache reuse must bind exact semantic content, scope, relevant dates, evidence context, and evaluator versions. A cache should reuse a judgment for legitimately available inputs; it must not restore unavailable historical text.

## Python API

The package exports `Fact`, `Candidate`, `CoverageState`, `Label`, `SerializationSpec`, `solve_cover`, `lazy_verify`, `lp_duals`, and `make_patch_plan`, together with serialization helpers.

`lazy_verify` accepts a callback that returns a judgment for every requested candidate–fact pair. It validates the complete batch before committing labels. Failed, malformed, and `UNKNOWN` attempts consume the attempted-pair budget. The kernel does not automatically retry unresolved pairs until they receive a favorable answer.

See [Algorithm and integration contract](docs/algorithm.md) for the optimization model, callback requirements, local replacement plans, and evaluation design.

## Validation

```bash
python -m unittest discover -s tests -v
```

The tests exercise optimization, budget handling, cache identity, serialization checks, and conservative fallback behavior. Synthetic test results establish software behavior; empirical retention and compression gains require an independently evaluated dataset and a model integration.
