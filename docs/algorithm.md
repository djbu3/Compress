# Algorithm and integration contract

## Objective and scope

For one memory update, let the permitted evidence be the currently stored memory and the new session. An external extraction and audit process produces a fixed operational fact set $F$. An external generator proposes a finite candidate set $C$, and each admitted candidate has been checked for grounding in that evidence.

The kernel selects records that cover every operational fact at minimum additive record cost. It can request additional coverage judgments while keeping a conservative feasible selection available.

Three distinctions govern the result:

1. **Source grounding:** every assertion in a candidate is supported by permitted evidence.
2. **Coverage:** the candidate's visible text and session scope retain all required content of an operational fact.
3. **Independent retention:** the deployed memory preserves facts in a hidden original-source audit ledger.

The kernel manages the second relation. Grounding is an external admission requirement, and independent retention is an external evaluation. A memory can cover its operational ledger completely while that ledger omitted something from the original evidence.

## Coverage labels and bounds

Let $A_{ij}$ indicate whether candidate $j$ fully covers fact $i$, under one fixed evaluation contract. Maintain two binary matrices:

- $L_{ij}=1$ for an accepted `ENTAILED` judgment, and zero otherwise.
- $U_{ij}=1$ for `ENTAILED` or unresolved `UNKNOWN`, and zero for an established non-entailment label.

`PARTIAL`, `PLAUSIBLE`, `ABSENT`, and `CONTRADICTED` are established non-entailment labels for this full-retention objective. Their judgments can be wrong in practice; the guarantee below assumes correct, fixed labels.

For nonnegative candidate costs $c_j$, solve two integer set-cover problems:

$$
z_L = \min_{x\in\{0,1\}^{|C|}} c^\top x
\quad\text{subject to}\quad Lx\geq\mathbf 1,
$$

$$
z_U = \min_{x\in\{0,1\}^{|C|}} c^\top x
\quad\text{subject to}\quad Ux\geq\mathbf 1.
$$

If $L\leq A\leq U$, then

$$
z_U \leq z_A \leq z_L.
$$

This is a bound on the finite-pool optimization problem. It is conditional on semantic labels and the cost model. It is not a proof that a language-model judge is correct, that the extracted fact set is complete, or that no better natural-language memory exists outside the pool.

The MILP backend must report an optimal solution. The implementation independently checks integer feasibility and recomputes its objective.

## Selective verification loop

`lazy_verify` proceeds as follows:

1. Validate a conservative baseline and, when requested, its serialization costs.
2. Solve the conservative and optimistic integer problems.
3. Keep a cheaper conservative solution; preserve the incumbent on an equal-cost tie.
4. Stop when the objective bounds meet or the attempted-pair budget is exhausted.
5. For each fact not already certified by the optimistic selection, choose an unattempted unknown edge in that selection. Request at most one such edge per fact in the next batch.
6. Validate the complete response before committing any new labels, then re-solve.
7. Measure the final stream and optionally apply the deployment guard. On a guard veto or failure, return the deployable baseline.

The current request ordering is deliberately simple and deterministic. It is an engineering policy for choosing checks, not a claim of minimum verification cost. A future policy may prioritize unresolved edges by expected decision impact while preserving the same conservative and optimistic matrices.

A `closed` result has zero returned-solution gap and no deployment veto. A `partial` result preserves a verified cover and reports the gap. When a guard veto restores a more expensive baseline, the returned gap can exceed the matrix solution's gap; both are reported.

### Budget and callback behavior

The budget counts **attempted candidate–fact pairs**, not API calls, tokens, or elapsed time. A batch can contain several pairs. API integrations must separately measure their actual resource costs.

An oracle callback receives a tuple of `EdgeRequest` objects and must return a mapping from exactly the requested `(candidate_id, fact_id)` pairs to supported labels. Missing keys, extra keys, invalid labels, and conflicting judgments invalidate the batch. Labels are committed atomically only after validation succeeds.

An exception, invalid response, or `UNKNOWN` answer consumes the reserved pair attempts. Unresolved attempted pairs are not automatically retried. A deliberately revised adjudication requires a separately versioned context and should be reported as such.

Unknown is an epistemic state, not an established negative. Retrieval similarity, shared entities, and a cheap NLI score may prioritize checks, but treating their rejected pairs as proven noncoverage can invalidate the optimistic bound. The current implementation does not perform that pruning.

## Semantic view and cache identity

Both callback requests and semantic cache keys use the same immutable candidate view:

```text
record.text
record.sessions
```

The fact side uses its text and session scope. The cache key also includes `context`. IDs identify objects within a problem but do not establish semantic equivalence. Identical semantic inputs may share a judgment; contradictory labels for such aliases are rejected.

Extra record fields are serialized and charged, but are not evidence of entailment. In particular, a `fact_ids` list cannot prove that its facts are present. Essential speaker attribution, modality, causality, intensity, and event dates must be in the text for the current interface.

The integrator must bind `context` to the permitted evidence and its version, relevant session dates and shared header, model or oracle version, evaluation prompt and rubric, and any other context that changes a judgment. Merely choosing an arbitrary tag does not establish that these inputs are equivalent. Extending the semantic view requires extending the cache key at the same time.

Cache reuse improves computation only when the corresponding fact and candidate text are already legitimately available. A persistent cache or candidate archive must not act as a source for reconstructing discarded historical content.

## Source audit and deployment guard

Every admitted `Candidate` has a `grounded_context` equal to the state's `context`. This is a checked declaration of an external audit. The kernel does not inspect source evidence to prove grounding.

Before freezing reconstructed historical obligations, verify that each is entailed by its actual stored source record or source-record bundle under the same semantic view and coverage criterion. A disagreement between source auditing and this self-entailment check must be resolved before optimization; otherwise protect the disputed old record from rewriting and report the uncertainty. Do not manufacture a stronger fallback or silently weaken an evaluation target.

Before admission, an integration should check every candidate assertion against the permitted evidence, including assertions absent from its claimed fact list. Source grounding and coverage should have separate prompts, records, and cache namespaces. A fact may be source-supported yet absent from a proposed memory.

The optional Python `deployment_guard` receives the chosen candidates and operational facts. Through its closure, it may also inspect the permitted previous memory, removed records, new session, and fixed semantic rubric. This permits a whole-memory check for contradictions, scope changes, and extraction omissions before deployment.

The guard must return the literal Boolean `True` to accept. A false value, non-Boolean result, or exception vetoes the cheaper proposal and restores the baseline. A supplied baseline is assumed deployable; the guard does not retroactively certify it.

The held-out original-source audit ledger is separate. Its contents, missing-fact diagnoses, and judgments must not feed this guard, generation, selection, priorities, or repairs. Otherwise, hidden evaluation data becomes an uncounted memory channel.

## Local replacement plans

`make_patch_plan` describes which facts a local rewrite must retain. It does not generate a rewrite.

For a verified incumbent selection $S$, choose a subset $K\subseteq S$ to remove. Freeze the outside records $S\setminus K$. The residual obligations are

$$
Q(K)=\{i\in F:\ \nexists j\in S\setminus K\text{ with }L_{ij}=1\}.
$$

A replacement must cover all of $Q(K)$, and the resulting whole selection must remain grounded and pass the deployment checks. Facts already covered outside the patch need not be repeated inside it. No new-session fact is required as an artificial anchor for the patch.

The plan reports removable cost and a heuristic priority:

$$
\operatorname{priority}(K)=
\frac{\sum_{j\in K}c_j}{\max(1,|Q(K)|)(1+r_K)},
$$

where $r_K$ is the number of prior attempts. This prioritizes expensive patches with few residual obligations and discounts repetition. It does not predict actual savings or certify that a faithful shorter rewrite exists.

Replacement candidates may only use evidence available at the current update. A hidden historical ledger cannot supply missing content during a repair.

## LP duals and candidate proposals

`lp_duals` solves the LP relaxation in the same supplied cost units and checks primal/dual feasibility and objective agreement. A fact's dual price describes the current optimization problem; it is not an intrinsic importance score.

For a candidate coverage column $a_j$, its LP reduced cost is

$$
\bar c_j=c_j-\pi^\top a_j.
$$

A negative reduced cost can identify a useful column for the current LP relaxation. Dual values can be nonunique, depend on the candidate pool, and change with the serialization objective. Candidate-generation policies should therefore be evaluated empirically.

A nonnegative reduced cost does not establish that a candidate cannot improve the integer cover. The reference kernel does not use nonnegative LP reduced cost as an unconditional integer-pruning rule.

## Serialization and cost units

The canonical format is one compact, sorted-key JSON object per line, encoded without ASCII escaping, followed by a newline. The shared header occupies the first line, and all selected record fields follow. Non-finite JSON numbers are rejected.

The optimization objective sums record costs. The fixed header cost is omitted from the optimization because it is common to all selections, and included in the complete-stream measurement. Gaps are unaffected by a common header cost.

UTF-8 byte length is additive across this stream. A tokenizer can merge across boundaries, so summing independently tokenized lines does not automatically equal tokenizing the whole memory. `SerializationSpec` checks each declared record cost and the complete baseline and returned stream. A mismatch raises `SerializationError`.

Passing those checks establishes agreement for those streams only. The matrix bounds always concern the declared additive record model; interpreting them as bounds for complete-stream tokens requires additivity for every possible selection. The optional tokenizer mode exposes this limitation rather than silently accepting a mismatched chosen stream.

## Evaluation protocol

Start with a **fixed-candidate-pool experiment**: hold facts, candidate texts, permitted evidence, serialization, and final reference labels constant. Compare dense verification, exact caching, batching, and selective verification. This isolates the selection and verification effects from generation quality.

Report final payload size, conditional optimization gap, verified coverage, independently audited false-positive coverage edges, missed true edges, source-grounding failures, temporal or attribution errors, attempted pairs, API calls, all billable tokens, latency, and failures. Report cold-cache and warm-cache results separately, with equal treatment of shared preprocessing.

Prepare the confirmation reference facts independently from original source evidence and hide them from construction. Using only the constructor's accepted new facts as the recall denominator can conceal extraction omissions.

Then evaluate complete multi-session updates on held-out conversations. Track both operational retention and survival of original-source facts. Freeze the extraction and judgment criteria before testing; independent audits should be blind to the method identity. Synthetic replay demonstrates software behavior and does not establish empirical LLM gains.

## Related work

- [FActScore](https://aclanthology.org/2023.emnlp-main.741/) motivates evaluation at the atomic-claim level. Full retention additionally requires a fixed reference denominator for recall.
- [AlignScore](https://aclanthology.org/2023.acl-long.634/) studies learned factual alignment. A small alignment model can help prioritize checks after task-specific calibration.
- [Large Language Models are Inconsistent and Biased Evaluators](https://arxiv.org/abs/2405.01724) documents judgment variability and prompt sensitivity, motivating explicit versioning and independent consistency audits.

The selective-verification kernel and its integration contract are a research proposal. Their practical value depends on candidate quality, the reliability of supplied labels, and measured verification cost on the intended workload.
