# One World, Many Views

**Checking the facts behind AI answers from different worldviews, without flattening the views.**

**[Try the demo →](https://nismayilova-coder.github.io/one-world-many-views/)**

![How the system works](docs/figures/how_it_works.png)

## The idea

AI can now answer a question from several worldviews: libertarian, communist, retributive,
restorative and so on. When those answers disagree, a reader cannot tell *why*: is it a
legitimate difference in **values**, or did one answer get a **fact** wrong?

This project adds an evidence layer to multi-worldview reasoning (building on
[TruthSplit](https://aclanthology.org/2026.acl-demo.64/)). Every answer is split into three kinds of claim:

| Kind of claim | Example | What happens |
|---|---|---|
| Fact | “Turnout in Australia’s federal elections is about 90 percent.” | Checked against sourced evidence |
| Cause and effect | “Being made to vote makes people better informed.” | Checked, or must be declared as an assumption |
| Value | “Forcing people to vote violates their freedom.” | Not checked: disagreeing about values is legitimate |

The evidence is given to the model as a graph around the claim. A separate model checks each
factual and cause-and-effect claim against that evidence.

## Results

Two topics (capital punishment, compulsory voting), 20 real arguments each from
Touché23-ValueEval, 3 worldviews per topic. Statistics are computed per argument, with 95%
bootstrap intervals and Holm correction.

- **Fewer unsupported claims stated as certain.** Evidence list → evidence graph:
  30% → 8% on capital punishment (−22 points, Holm p = 0.0006) and 23% → 13% on compulsory
  voting (same direction, not significant). With no evidence at all: 56–57%.
- **The worldviews still disagree.** On 20 of 20 arguments the three worldviews take different
  positions, in every condition.
- **Checking catches about half the unsupported claims.** 47% caught, 90% of rejections
  correct, 18% of good answers wrongly rejected (limit set in advance: 20%), on 24 answers
  labelled blind by a human reader.
- **The checker agrees with people about as well as people agree with each other**
  (Cohen’s κ 0.36–0.40 on evidence verdicts; human–human 0.39).
- **Which evidence the AI sees can flip its answer.** Shown only the evidence against
  compulsory voting, 35 of 60 answers switched sides (evidence-driven 20/20, communist 15/20,
  libertarian 0/20). A random half of the evidence changed only 5 of 120 positions.

**Limits.** Two topics, 20 arguments each, one answering model, one human reader for the
verification test. Only the graph prompt asks the model to declare its assumptions, so part
of the first result rewards following that instruction; a neutral measure (share of claims the
evidence supports) also improves, but less (68% → 78% and 71% → 77%).

## The demo

[`docs/index.html`](docs/index.html) is a single self-contained page built from the saved
results (no API calls). Pick a topic, an argument and what the model was given; see three
worldviews answer side by side; click a highlighted phrase to see its evidence and the checker’s
verdict, or switch to the evidence graph.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_offline_logic.py                 # offline tests, no API calls
python scripts/build_demo.py --out docs/index.html # rebuild the demo from saved results
```

Generating new answers needs an API key (see `.env.example`; models are called through
OpenRouter):

```bash
python scripts/run_conditions.py --topic compulsory_voting --name my_run --examples ex01
python scripts/evaluate_conditions.py --topic compulsory_voting --name my_run
python scripts/audit_stance_consistency.py --topic compulsory_voting --results <results file>
```

Models used for the results above: answers by Claude Opus 5.5, checking by DeepSeek V4 Pro,
the revision loop’s checker gpt-oss-120b.

## Layout

```
src/cpgraph/   graph schema, generation conditions, evidence check, evaluation, LLM layer
scripts/       pipeline, evaluation and analysis scripts, demo builder
topics/        one folder per topic: claim, sourced evidence, test cases for the checker
worldviews/    worldview profiles (TruthSplit format)
data/          the arguments used and the final results behind the numbers above
docs/          the demo (index.html), graph schema, scoring rubric, datasets, figures
tests/         offline tests
```

Any claim can be added as a new folder in `topics/`, with no code changes.

## Credits

- **Arguments:** Touché23-ValueEval (Mirzakhmedova et al., LREC-COLING 2024), released under
  CC BY 4.0 according to its dataset card.
- **Worldview profiles** `worldviews/truthsplit/`: copied unchanged from
  [TruthSplit](https://github.com/unisg-ics-dsnlp/truthsplit) (Stieger et al., ACL 2026 System
  Demonstrations), MIT licence, see `worldviews/truthsplit/LICENSE`. The capital-punishment
  profiles follow the classic justifications of punishment (retribution, restoration,
  deterrence) and are written for this project in the same format.
- **Evidence:** each item in `topics/*/evidence/` names its source and links to it.

Course project, IMP 2026, University of St.Gallen.
