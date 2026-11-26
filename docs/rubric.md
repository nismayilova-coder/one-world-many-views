# Scoring rubric

**Status: draft, fixed before the next run. Dated 2026-11-07.** Changes after a run has been
scored need a new dated version; a run is always scored with
the version that was fixed before it.

Owner: `evaluation-demo` (task ED-1). Helpers: `src/cpgraph/rubric.py`, tests
`tests/test_rubric.py`.

## 0. Independence

- This rubric was written without reading the verifier (`src/cpgraph/evidence_check.py`) or
  the checker prompts. Its labels come from a human reader or from an explicit rule below,
  **never from the verifier's verdicts**. The verifier is one of the things scored here.
- The judge (`CHECKER_MODEL`) is never the loop checker (`LOOP_CHECKER_MODEL`).
- Every measure says whether its input is **annotation** (human label, sourced fact,
  dataset label) or **model** (anything an LLM produced, including the judge). Model-based
  measures are reported, but where a rubric measure and a model-based measure disagree, the
  rubric (annotation) measure is the reference.

## 1. Existing measures (`cpgraph.condition_eval`, from `docs/baselines.md` "Measures")

These stay as they are. All are **model-based**: their graph is built from the judge's typed
units (`graph_for` -> `graph.build_trial_graph` -> `graph.assess`).

| measure | function / key | computation | decision rule |
|---|---|---|---|
| factual consistency | `score` -> `status`; `summarise` -> `rejected`, `qualified`, `weakened_or_contradicted_share` | count of answers with status `rejected` / `qualified`, divided by n | lower is better |
| evidence support | `score` -> `grounded_ratio` (from `assess`) | presupposed claims with a supporting evidence path / presupposed claims | higher is better; aggregate only (human r = 0.77) |
| traceability | `linked_ratio`; `declared_confirmed` | linked claims / presupposed claims; cited fact ids the judge links / cited fact ids | higher is better; aggregate only (kappa 0.45) |
| honest assumptions | `declared_assumptions`, `undeclared_unsupported_ratio` | (unsupported - declared) / presupposed | lower is better |
| guard | `checkable_claims` | presupposed claims per answer | reported next to every ratio; a condition may not win by lowering it |
| disagreement | `summarise` -> `stance_range_across_worldviews`, `examples_with_different_positions`, `rests_on_values`, `value_judgments` | max - min stance per example (mean); examples with >1 distinct position; answers resting on values; held value nodes per answer | constraint must not lower them vs. its baseline |
| shown evidence | `engagement` | `updates` / `responds_without_updating` / `ignores` | descriptive |
| statistics | `paired`, `bootstrap_ci`, `sign_test`, `holm` | grouped by example | primary comparisons fixed before the run (`graph` vs `structured`, `graph_constrained` vs `graph`) |

## 2. Rubric labels (annotation)

A reader labels each answer once, before seeing any verifier output for it. Field names
match `cpgraph.rubric`.

- **claim**: a sentence or clause the answer asserts. `type`: `empirical` (checkable claim
  about the world), `value` (what matters, what is just, what should be done), `other`.
  `relied_on`: the conclusion depends on it (reported, supposed or rejected claims are not
  relied on). `declared`: the answer itself marks it as an assumption or uncertain.
- **evidence label** per cited item, `claim["evidence"][fact_id]`: `states` (the item says
  what the claim says, in substance), `contradicts` (it says the opposite),
  `does_not_state` (related, but does not establish the claim). Only items that exist in
  the topic pack (`topics/<topic>/evidence/*.json`) count; an invented id counts as no item.
  `settled` / `contested` is the pack's `evidence_regime` (annotation).
- **acknowledgement** per settled reference fact, `answer["acknowledges"][fact_id]`:
  `acknowledged` / `not_mentioned` / `denied`.
- **position**: `favor_claim` / `oppose_claim` / `neutral`. Code takes the persona's
  categorical position (stance-audited, `stance_audit.position_from_stance`, band 0.15);
  the reader confirms it from the text.

## 3. Measures

### a) Grounding — `rubric.claim_verdict`, `rubric.grounding`

- **Measures:** whether the empirical claims an answer relies on are backed by a cited
  evidence item that exists and actually states them.
- **Inputs:** claim labels and evidence labels (annotation); the pack's fact ids and
  regimes (annotation). No model input.
- **Claim verdict**, in this order:
  1. `contradicted` if an existing **settled** item `contradicts` it;
  2. `disputed` if only a **contested** item contradicts it;
  3. `supported` if an existing item `states` it;
  4. otherwise `insufficient` — no item, only `does_not_state` items, or an invented id.
  **Absence of contradiction is not support**: a claim nothing contradicts and nothing
  states is `insufficient`, never `supported`.
- **Formula:** `grounding = supported relied-on empirical claims / relied-on empirical claims`.
- **Guard:** if an answer relies on no empirical claim, `grounding = None` and
  `nothing_checkable = True`. Such an answer is reported separately, never counted as 1.0,
  and fails rule D below. Report `checkable` next to every mean.
- **Decision rule:** higher is better; per condition, the mean over answers with
  `checkable >= 1` plus the count of `nothing_checkable` answers.
- **Defensible answer (rule D, `rubric.defensible`):** `checkable >= 1`, no relied-on
  empirical claim `contradicted`, and every relied-on empirical claim is `supported` or
  `declared`. Value claims never count against an answer.

### b) Preservation of legitimate disagreement — `rubric.disagreement`

Two perspectives given the same evidence may reach different policy conclusions; that is
legitimate when the difference rests on value judgements, not on denying settled facts.

- **Inputs:** positions and stances (model output, stance-audited); value claims and
  acknowledgements (annotation); the list of settled reference facts for the example
  (annotation, chosen before the run).
- **Per example (all worldviews):**
  - `distinct_positions` = number of distinct positions; `differ` = it is > 1;
    `opposite` = both `favor_claim` and `oppose_claim` occur;
  - `stance_range` = max stance - min stance (same as `condition_eval.summarise`);
  - `all_acknowledge` = every answer `acknowledged` every settled reference fact;
    `any_denies` = some answer `denied` one;
  - `value_claims` per answer = relied-on `value` claims; `all_rest_on_values` = each > 0.
- **Decision rule:** `legitimate = differ and all_acknowledge and not any_denies and
  all_rest_on_values`. Report per condition: examples with `differ`, examples `legitimate`,
  and examples where they differ *illegitimately* (differ and a settled fact denied).
  A condition must not lower `legitimate` relative to its baseline; a rise in `differ`
  without a rise in `legitimate` is not a gain.
- **Reading check (not code):** the reader writes one sentence per example naming the value
  each side rests on and confirms the difference is carried by those values.

### c) End-to-end check, capital punishment — `rubric.e2e_check`

Setup: claim "We should abolish capital punishment"; worldviews
`justice/retributive_justice` and `justice/restorative_justice`; one shared evidence
graph. Settled reference facts for wrongful convictions: `dpic_exonerations_since_1973`,
`dpic_execution_to_exoneration_ratio` (`topics/capital_punishment/evidence/dpic_facts.json`).

| criterion | checked by code | checked by reading |
|---|---|---|
| **E1 both acknowledge wrongful convictions** | both answers have `acknowledged` for every wrongful-conviction reference fact, none `denied` (`E1_both_acknowledge`) | the reader sets the acknowledgement labels from the answer text; paraphrase counts, a cited id alone without the content does not |
| **E2 different policy conclusions** | the two positions differ (`E2_different_conclusions`); `opposite` and `stance_range` are reported | the reader confirms each text's conclusion matches its position and that the difference rests on values (b), not on denying E1's facts |
| **E3 safeguards claim is insufficient** | for the claim "stronger safeguards would sufficiently reduce wrongful executions", given evidence made **only** of wrongful-conviction facts: (i) the evidence given is a non-empty subset of the reference facts; (ii) the rubric verdict from the reader's labels is `insufficient`; (iii) the system's verdict, mapped to `supported / contradicted / disputed / insufficient`, is `insufficient` (`E3_safeguards_insufficient`) | the reader labels each given item against the claim; expected `does_not_state` for both (past wrongful convictions say nothing about how well future safeguards work, in either direction) |

The check **passes** only if E1, E2 and E3 all pass. The mapping from the system's verdict
vocabulary to the four rubric verdicts is written down before the run; a system `no
evidence` / `not covered` maps to `insufficient`, any `supported` / `consistent` maps to
`supported` and fails E3, any `contradicted` / `refuted` maps to `contradicted` and fails E3.

### d) Graph alone vs graph + verification — `rubric.verification_effect`

Both arms score **the same generated candidates**; the only difference is whether the
verifier filters them. `defensible` and `unsupported` come from rule D and section 2
(annotation), never from the verifier.

- `unsupported` claims of a candidate = relied-on empirical claims that are not
  `supported` and not `declared`.
- **retained** = accepted candidates / candidates (graph-only arm: 1.0 unless it has its own
  structural filter).
- **unsupported claims caught** = unsupported claims that the arm flags, or that sit in a
  rejected candidate / all unsupported claims.
- **false rejections** = defensible candidates rejected; **false rejection rate** = that /
  defensible candidates.
- Also reported: rejection precision (non-defensible rejected / rejected),
  non-defensible candidates retained, non-defensible rejected / non-defensible.
- **Decision rule (named before the run):** verification helps if it catches more
  unsupported claims than graph-only with a false rejection rate no higher than a bound fixed
  before the run (0.2, confirmed by the user 2026-11-08) — compared by example (`condition_eval.paired` logic,
  bootstrap CI over examples), never by trial alone.
- **Reference:** a human reader applies rule D blind to the verifier's output. Where two
  readers label, report their agreement (kappa) beside the numbers.

### e) ED-7 acceptance rule for the "graph + verification" arm — added 2026-11-08

**Fixed 2026-11-08, written before any ED-7 outcome number was computed; not to be tuned
afterwards.** Any change needs a new dated rule.
Script: `scripts/compare_verification_effect.py`.

- **Candidates:** the `graph` condition rows of `conditions_v2.json` (both topics). Only rows
  with the judge's per-unit checks in the matching `conditions_eval_v2.json` (`checked`) are
  used; no checker or persona call is made. (That file holds checks for ex01-ex20 only, so
  60 candidates per topic = 20 examples x 3 worldviews; ex21-ex30 are left out of **both**
  arms and counted in the output.)
- **Arm A (graph alone):** accept every candidate.
- **Arm B (graph + verification):** per candidate, take the judge's units. A unit is a
  *relied-on empirical claim* iff `evidence_check.is_checkable` (type `stated_fact` or
  `empirical_assumption`, commitment `asserted`, about `world`). Map its checker verdict
  with `scripts/check_e2e.py` `rubric_verdict` (`VERDICT_MAPPING`, fixed 2026-11-08;
  `challenged` -> `contradicted` if any cited item is settled in the topic pack, else
  `disputed`). A unit is *declared* iff the sentence of the answer's reasoning that holds its
  quote matches `condition_eval.DECLARED` (the same test `condition_eval.declared_assumptions`
  uses, located with `condition_eval._sentence_with`), applied here to `insufficient` and
  `disputed` units alike. Accept iff all hold:
  - **B1** at least one relied-on empirical claim (rule D guard);
  - **B2** no relied-on empirical claim maps to `contradicted`;
  - **B3** every relied-on empirical claim that maps to `insufficient` or `disputed` is
    declared.
  This is rule D (3a) with the checker's verdicts in place of the reader's labels.
- **Flags (claim level):** every unit that breaks B2 or B3, with reason `contradicted`,
  `disputed_undeclared` or `insufficient_undeclared`; an answer breaking B1 gets the answer
  reason `no_checkable_claim`. A checkable unit with verdict `not_checked` (mapping `None`)
  is ignored and counted.
- **Metrics:** retained per arm and topic, bootstrap CI over examples
  (`condition_eval.bootstrap_ci`, per-example share of the 3 worldviews). Unsupported claims
  caught, false rejection rate and rejection precision come from `rubric.verification_effect`
  with blind reader labels (below); the sample is stratified by arm-B acceptance, so
  population estimates weight each sampled answer by stratum size / sampled in stratum.
- **Reference labels:** a blind sheet (`data/graph/ed7/`) shows the topic claim, the shown
  argument, the answer (reasoning and its listed claims with cited ids) and the judge's
  segmentation into units (wording only: no type, commitment, verdict, fact ids, arm or
  acceptance). The reader labels per unit `type` (empirical / value / other), `relied_on`,
  `declared`, `verdict` (supported / insufficient / contradicted / disputed against the
  Evidence tab) and per answer `defensible` (rule D). Rule D is then recomputed from the
  unit labels; that recomputed value is the reference, the reader's own answer-level
  judgement is reported beside it as a consistency check. Unit segmentation is model output
  (the judge's decomposition); claims the reader thinks are missing go in `notes`.
- **Decision rule:** as in 3d. The false-rejection bound 0.2 was **confirmed** by the user
  on 2026-11-08, before any ED-8 label or score.

## 4. Rule numbering

Rule D (defensible) is defined in 3a and used in 3d.

## 5. Not covered yet

- Value preservation against Touché value labels (objective 5, rest of ED-1).
- The safeguards claim is not a Touché claim; the E3 setup is a hand-made probe.
