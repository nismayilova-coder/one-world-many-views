# The two datasets: what we use, what we don't, and how to use them better

Checked 2026-10-12 against `data/processed/` and `data/raw/`.

## What each dataset is

| | Touché23-ValueEval | PERSPECTRUM (Chen et al. 2019) |
|---|---|---|
| Unit | one crowd-written argument: conclusion + stance + premise | claim → perspectives (SUPPORT / UNDERMINE) → evidence paragraphs |
| Human labels | stance, and which of 20 human values (Schwartz-based) the argument appeals to | stance of each perspective, which evidence supports which perspective, groups of equivalent perspectives |
| Capital punishment | 113 arguments for "We should abolish capital punishment" (66 for, 47 against) | 4 matching claims, but 3 of them share the same 11 perspectives → in effect one set of 11 perspectives with 24 evidence paragraphs |
| Compulsory voting | 107 arguments for "We should introduce compulsory voting" (53 for, 54 against), plus 1 related conclusion | 2 claims ("Voting should become compulsory", "…in the UK") sharing the same 15 perspectives (6 support, 9 undermine) with 44 evidence paragraphs |

## What we use now

- **Touché premises** are the argument shown to the persona in the supporting and
  contradicting conditions (`select_experiment_examples.py`, 10 for/against pairs).
- **Touché value labels** are loaded into `processed/<topic>.json`, but **nothing reads them**.
- **PERSPECTRUM** is downloaded and filtered, but **nothing reads it** after `build_dataset.py`.
- **The evidence layer comes from neither dataset.** It is hand-curated and sourced
  (`topics/<id>/evidence/`: DPIC, NRC 2012, …), each fact marked settled or contested.

## Why PERSPECTRUM can't simply be used as-is

1. **The claims don't match ours.** None is worded "We should abolish capital punishment". The
   matches are "Death penalty is justified", "…for acts of terror", "…abolished in Africa". Their
   stance labels point the opposite way to our claim, and 11 perspectives are too few for 10 trial pairs.
2. **Its "evidence" isn't evidence in our sense.** The paragraphs come from debate websites. They have
   no sources, mix facts and values in one paragraph, and are sometimes out of date (they cite 143
   death-row exonerations; DPIC's current count is ≥ 203). Our checker needs sourced facts marked
   settled or contested. Used as evidence, PERSPECTRUM text would itself need checking.
3. **(Fixed 2026-10-12)** The keyword filter used to need the exact phrase, so compulsory voting got
   0 PERSPECTRUM claims. A keyword now matches when all its words occur in any order (`ingest._matches`).
   The capital-punishment data and both topics' experiment examples are unchanged by the fix.

## How to make good use of them (most useful first)

1. **Course objective 2: annotated datasets → graph instances, edges derived by code.**
   Our graphs are currently built from model outputs (persona + checker). Both datasets already
   contain human-annotated argument structure that maps onto `graph.py` with no new annotation:
   - PERSPECTRUM: claim → `claim`; perspective → node with `supports`/`attacks` from its SUPPORT/UNDERMINE
     label (flipped where the claim's polarity is opposite to ours); evidence paragraph → node
     `supports` its perspective.
   - Touché: premise → node `supports`/`attacks` the conclusion (stance label); value labels → value
     nodes the argument appeals to.
   This gives one human-annotated reference map of each debate, which is the literal requirement of objective 2.

2. **Use Touché's value labels to measure value preservation (objective 5) against human labels.**
   Every shown argument has gold value labels. For each trial we can ask: does the persona's
   value_judgment answer the value the argument appeals to (e.g. it is shown a "Universalism: concern"
   argument about innocents), or switch to another value ("Security: societal")? That makes
   "keeps legitimate value disagreement" measurable against human value labels instead of a
   model's judgement. This needs one mapping step (persona value judgements → the 20 values),
   which should itself be spot-checked.

3. **Use PERSPECTRUM perspectives to check coverage.** The perspectives list the known considerations
   in the debate, each with a human stance label. For each explanation: which known considerations
   does it engage, which does it leave out, and does it put them on the right side? This is a
   one-sidedness measure that does not depend on our checker.

4. **Use PERSPECTRUM's evidence as a source of leads for new facts, never as facts.** Mine its paragraphs
   for checkable claims (counts, named cases), verify each against a primary source, and only then
   add it to `topics/<id>/evidence/`.

5. **Use perspectives as extra shown arguments.** They are short, clean and stance-labelled, unlike the noisy
   crowd premises in Touché. Useful for a second set of trials, after flipping stance to our claim's wording.
