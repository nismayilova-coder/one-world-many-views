#!/bin/sh
# Run the whole pipeline for one topic, in order. Safe to re-run: every LLM
# response is cached, so a run that stopped (e.g. at a quota limit) resumes.
#
#   sh scripts/run_topic.sh compulsory_voting
#   sh scripts/run_topic.sh capital_punishment full_experiment_results_opus55.json   # reuse an existing run
#
# The second argument names an existing experiment results file; if given, the
# experiment step is skipped and everything else runs on that file.
set -e
TOPIC=${1:?usage: run_topic.sh <topic_id> [existing_results.json]}
RESULTS=${2:-full_experiment_results.json}
PY=${PYTHON:-.venv/bin/python}
T="--topic $TOPIC"

if [ -z "$2" ]; then
  echo "== experiment"; $PY scripts/run_full_experiment.py $T --out "$RESULTS"
fi
echo "== stance audit";      $PY scripts/audit_stance_consistency.py $T --results "$RESULTS"
echo "== stance summary";    $PY scripts/evaluate_experiment.py $T --results "$RESULTS"
echo "== gold set";          $PY scripts/eval_evidence_check_gold.py $T --run a
echo "== evidence check";    $PY scripts/run_evidence_check.py $T --results "$RESULTS" --run main
echo "== flat baseline";     $PY scripts/classify_experiment_trials.py $T --results "$RESULTS" --out classified_trials_main.json
echo "== comparison";        $PY scripts/compare_check_vs_baseline.py $T --check evidence_check_trials_main.json --baseline classified_trials_main.json
echo "== stability (fresh samples of the gold set)"
LLM_CACHE_SALT=stability-b $PY scripts/eval_evidence_check_gold.py $T --run b
$PY scripts/compare_gold_runs.py $T
echo "== annotation sheet";  $PY scripts/build_check_annotation.py $T --check evidence_check_trials_main.json
echo "== done: $TOPIC"
