# Worldview profiles

All profiles use TruthSplit's profile format (`worldview_id`, weighted
`core_values`, `assumed_principles`, `red_lines`, `decision_rule`, ...).

- `truthsplit/`: the 6 generic political profiles copied unchanged from
  [TruthSplit](https://github.com/unisg-ics-dsnlp/truthsplit)
  (`structured_knowledge_layer/profiles/json`, MIT licence, see `LICENSE`).
- `justice/`: the 3 personas from the capital-punishment experiment. The
  `description` field holds the exact persona text used in runs 1-3.
- `generic/evidence_driven.json`: a control persona that works for any topic
  and is the only one expected to update with evidence.

A topic picks its worldviews in `topics/<topic_id>/topic.json`.
