# Reasoning graph

One persona explanation becomes one graph. Graphs are generated from files the pipeline
already writes (topic-pack evidence, persona outputs, the evidence check's typed units
and the `fact_ids` each verdict cites). Nothing is annotated by hand.

    python scripts/build_graph.py     # writes data/graph/reasoning_graphs_<name>.json + figures/*.svg

## Nodes (one colour per type on every figure)

| type | colour | meaning |
|---|---|---|
| `evidence` | blue | sourced fact from the topic pack (`settled` or `contested`) |
| `presented_evidence` | yellow | the argument the persona was shown in this condition, with the direction it points |
| `stated_fact` | teal | claim about the world that the persona states |
| `empirical_assumption` | orange | unstated causal / predictive / descriptive link |
| `value_judgment` | purple | normative assumption, never fact-checked |
| `conclusion` | dark grey | the persona's position and numeric stance |
| `claim` | white | the topic claim |
| `perspective` | light grey | the worldview persona |

## Edges

| relation | allowed from -> to | created when |
|---|---|---|
| `supports` | evidence -> stated_fact / empirical_assumption | verdict supported / consistent |
| `attacks` | evidence -> stated_fact / empirical_assumption | settled evidence weakens it |
| `contradicts` | evidence -> stated_fact | settled evidence refutes it |
| `qualifies` | evidence -> stated_fact / empirical_assumption | only contested evidence disputes it |
| `presupposes` | conclusion -> stated_fact / empirical_assumption | the persona asserts the claim |
| `supports` | value_judgment -> conclusion | the persona asserts the value |
| `prioritizes` | perspective -> value_judgment | the persona asserts the value |
| `supports` / `attacks` | conclusion -> claim | stance in favour of / against the claim |
| `supports` / `attacks` | presented_evidence -> claim | direction of the shown argument |
| `attacks` | claim unit -> presented_evidence | the persona rejects what it was shown |
| `qualifies` | claim unit -> presented_evidence | the persona comments on or limits it |

`graph.validate` rejects any other combination. A "no evidence" or "not covered" verdict
creates **no edge**, so an unsupported claim looks different from a supported one.
Claims the persona only reports, supposes or rejects are kept as dashed nodes with no edges.

## Structural verifier (`graph.assess`)

It reads the **supporting subgraph** of the conclusion (the claims it presupposes, the values
that support it, the evidence linked to those claims):

| status | rule |
|---|---|
| `rejected` | a presupposed stated fact is contradicted by settled evidence |
| `qualified` | a presupposed claim is attacked, or disputed by contested evidence |
| `ungrounded` | nothing is refuted, but some presupposed claim has no supporting evidence (absence of contradiction is not support) |
| `grounded` | every presupposed claim has supporting evidence |
| `no_checkable_claims` | the conclusion presupposes no checkable claim |

It also returns:

- **Grounded paths:** evidence -> claim -> conclusion -> topic claim, for every presupposed
  claim backed by evidence, plus `grounded_ratio`, the share of presupposed claims that have
  one. This is GCR's faithful reasoning path and ratio (Luo et al. 2025), with our evidence
  pack as the trusted graph. On the figures these paths are drawn bold.
- **Engagement:** what the persona did with the evidence it was shown: `updates` (the stance
  moves toward it by at least 0.1), `responds_without_updating` (it disputes, qualifies or
  restates the evidence and keeps its stance), or `ignores`. This separates *having* the
  evidence from *using* it (cf. AdaCultureSafe, Kang et al. 2026, where models know cultural
  facts but do not use them). Responding without updating is not an error by itself, since a
  perspective may hold its position for value reasons. The grounded paths show whether that
  response rests on evidence.

`rests_on_values` is reported separately. Values keep legitimate disagreement open and never
lower the status.

## What is implemented, what is not

- Implemented: schema and validation, generation from checker output, SVG figures, the
  structural verifier (status, grounded paths, engagement with the shown evidence), offline tests.
- The verifier is a new view on top of the evidence check's own `trial_verdict` (kept unchanged).
  Its human comparison is in [graph-comparison.md](graph-comparison.md); not validated yet
  (first annotation round has filled-down fact ids in 5 of 12 trials).
- Not implemented: graph-conditioned reasoning (the persona still receives evidence as text,
  not as a graph) and the comparison with plain / perspective / unconstrained structured prompting.
  In the survey's terms (Luo et al. 2026, *Graph-Assisted LLMs*), the graph now does
  **validation** (LLM output as a graph, matched against a trusted source). The next step is
  **correction**: send the flagged claims back to the persona and rebuild the graph (as in
  KGR / CoG), or constrain which facts it may cite (as GCR constrains decoding to KG paths).
  That is the constraint mechanism the course asks for.

## References

- Luo, Zhao, Haffari, Li, Gong, Pan (2025). Graph-constrained reasoning: Faithful reasoning on knowledge graphs with LLMs. ICML. arXiv:2410.13080
- Luo, Wang et al. (2026). Graph-assisted large language models: A perspective on mitigating intrinsic limitations. Findings of ACL.
- Kang et al. (2026). AdaCultureSafe: Adaptive cultural safety grounded by cultural knowledge in LLMs. arXiv:2603.08275
- Known limits: `ungrounded` mostly reflects what the evidence pack covers, not a persona error
  (22 of 30 Opus trials). The checker sometimes types a value as a stated fact
  (ex01: "Wrongful executions are a grave injustice").
