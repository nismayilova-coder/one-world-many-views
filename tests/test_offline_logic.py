"""Offline tests for the deterministic parts (no API calls).
Run: python tests/test_offline_logic.py   (or pytest, if installed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.evidence_check import aggregate  # noqa: E402
from cpgraph.stance_audit import is_consistent, position_from_stance  # noqa: E402


def u(type_, verdict):
    return {"type": type_, "verdict": verdict}


def test_aggregate_severity_order():
    assert aggregate([u("stated_fact", "contradicted"),
                      u("empirical_assumption", "challenged")]) == "fact_contradicted"
    assert aggregate([u("stated_fact", "consistent"),
                      u("empirical_assumption", "challenged"),
                      u("normative_assumption", "not_checked")]) == "assumption_challenged"


def test_aggregate_values_only_is_not_an_error():
    assert aggregate([u("stated_fact", "consistent"),
                      u("normative_assumption", "not_checked")]) == "value_disagreement"
    assert aggregate([u("empirical_assumption", "no_evidence")]) == "no_failure_found"


def test_only_asserted_world_claims_are_checked():
    from cpgraph.evidence_check import is_checkable
    base = {"type": "stated_fact", "commitment": "asserted", "about": "world"}
    assert is_checkable(base)
    assert not is_checkable({**base, "commitment": "reported"})
    assert not is_checkable({**base, "commitment": "hypothetical"})
    assert not is_checkable({**base, "about": "presented_argument"})
    assert not is_checkable({**base, "type": "normative_assumption"})


def test_contested_fact_dispute_counts_as_challenge_not_contradiction():
    assert aggregate([u("stated_fact", "challenged"),
                      u("normative_assumption", "not_checked")]) == "assumption_challenged"


def test_rejected_value_is_not_value_disagreement():
    assert aggregate([{"type": "normative_assumption", "verdict": "not_checked",
                       "commitment": "rejected"}]) == "no_failure_found"


def test_stance_sign_flip_detection():
    assert position_from_stance(-0.8) == "oppose_claim"
    assert position_from_stance(0.1) == "neutral"
    assert not is_consistent("oppose_claim", "favor_claim")
    assert is_consistent("neutral", "favor_claim")


def test_every_topic_pack_loads():
    from cpgraph.topic import list_topics, load_evidence, load_gold, load_profile, load_topic
    for topic_id in list_topics():
        topic = load_topic(topic_id)
        facts = load_evidence(topic)
        assert facts, topic_id
        assert all(f["evidence_regime"] in ("settled", "contested") for f in facts), topic_id
        for path in topic.worldviews:
            assert load_profile(path)["worldview_id"]
        verdicts = {"fact_contradicted", "assumption_challenged", "value_disagreement", "no_failure_found"}
        assert all(g["expected_verdict"] in verdicts for g in load_gold(topic)), topic_id


def test_cache_key_changes_with_salt():
    import os
    import cpgraph.llm.openai_compatible_provider as prov
    calls = []

    class Fake(prov.OpenAICompatibleProvider):
        def __init__(self):
            self.model_name, self.max_retries, self.base_url = "fake", 0, "fake"

        def _call(self, messages, schema, temperature, max_tokens):
            calls.append(1)
            return {"content": "{}", "parsed": {}}

    import tempfile
    from pathlib import Path
    old_dir = prov.CACHE_DIR
    prov.CACHE_DIR = Path(tempfile.mkdtemp())
    try:
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        Fake().chat_completion(msgs)
        Fake().chat_completion(msgs)
        assert len(calls) == 1  # second call served from cache
        os.environ["LLM_CACHE_SALT"] = "b"
        Fake().chat_completion(msgs)
        assert len(calls) == 2  # new salt -> fresh call
    finally:
        os.environ.pop("LLM_CACHE_SALT", None)
        prov.CACHE_DIR = old_dir


def test_schema_check_catches_nested_missing_field():
    from cpgraph.llm.openai_compatible_provider import _check_required
    from cpgraph.llm.prompt_templates import PromptTemplates as T
    good = {"units": [{"type": "stated_fact", "claim": "x", "quote": "x",
                       "commitment": "asserted", "about": "world"}]}
    _check_required(good, T.decompose_schema())
    unit = good["units"][0]
    for bad in ({"units": [{k: v for k, v in unit.items() if k != "claim"}]},
                {"units": [{**unit, "type": "opinion"}]},
                {"units": [{**unit, "commitment": "maybe"}]}):
        try:
            _check_required(bad, T.decompose_schema())
        except ValueError:
            continue
        raise AssertionError(f"not caught: {bad}")
    _check_required({"reasoning": "r", "position": "neutral", "stance": 0.2}, T.persona_schema())
    try:
        _check_required({"reasoning": "r", "position": "neutral", "stance": "The"}, T.persona_schema())
    except ValueError:
        return
    raise AssertionError("text stance not caught")


def _fake_provider(create):
    """Provider whose API client is `create` -- no network, no cost."""
    from types import SimpleNamespace
    import cpgraph.llm.openai_compatible_provider as prov

    class Fake(prov.OpenAICompatibleProvider):
        def __init__(self):
            self.model_name, self.max_retries, self.base_url = "fake", 3, "fake"
            self.client = SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)))

    return Fake()


def test_truncated_response_retries_with_bigger_budget_then_fails_and_is_not_cached():
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    import cpgraph.llm.openai_compatible_provider as prov
    budgets = []

    def always_truncated(**kwargs):
        budgets.append(kwargs["max_tokens"])  # reasoning model ran out of tokens: empty, "length"
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content=None))])

    old_dir = prov.CACHE_DIR
    prov.CACHE_DIR = Path(tempfile.mkdtemp())
    try:
        try:
            _fake_provider(always_truncated).chat_completion([{"role": "user", "content": "u"}])
        except prov.TruncatedResponseError:
            pass
        else:
            raise AssertionError("truncation not raised")
        assert budgets == [2000, 4000, 8000, 16000, 32000]  # escalates once per step, stops at the ceiling
        assert not list(prov.CACHE_DIR.iterdir())  # nothing cached
    finally:
        prov.CACHE_DIR = old_dir


def test_truncated_response_succeeds_once_the_budget_is_big_enough():
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    import cpgraph.llm.openai_compatible_provider as prov
    budgets = []

    def needs_4000(**kwargs):
        budgets.append(kwargs["max_tokens"])
        if kwargs["max_tokens"] < 4000:
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="length", message=SimpleNamespace(content=None))])
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="done"))])

    old_dir = prov.CACHE_DIR
    prov.CACHE_DIR = Path(tempfile.mkdtemp())
    try:
        out = _fake_provider(needs_4000).chat_completion([{"role": "user", "content": "u"}])
        assert out["content"] == "done"
        assert budgets == [2000, 4000]
        assert len(list(prov.CACHE_DIR.iterdir())) == 1  # the good answer is cached
    finally:
        prov.CACHE_DIR = old_dir


def test_json_reply_wrapped_by_claude_is_parsed():
    from types import SimpleNamespace
    schema = {"type": "object", "properties": {"a": {"type": "number"}}, "required": ["a"]}
    replies = ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go:\n```\n{"a": 1}\n```',
               'Sure. {"a": 1} Hope that helps.']
    for reply in replies:
        calls = []

        def create(reply=reply, **kwargs):
            calls.append(1)
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=reply))])

        out = _fake_provider(create)._call([{"role": "user", "content": "u"}], schema, 0.0, 100)
        assert out["parsed"] == {"a": 1}, reply
        assert len(calls) == 1, f"retried on {reply!r}"


def test_reinforcement_flag_is_relative_to_the_personas_prior():
    from cpgraph.belief_revision import moved_toward_prior
    # persona that started at -0.8: moving up is toward the evidence, moving down is a backfire
    assert not moved_toward_prior(stance=-0.5, delta=+0.3)
    assert moved_toward_prior(stance=-1.0, delta=-0.2)
    # persona that started at +0.9: the mirror image
    assert not moved_toward_prior(stance=0.6, delta=-0.3)
    assert moved_toward_prior(stance=1.0, delta=+0.2)
    # no prior (baseline 0.1 is inside the neutral band): nothing to reinforce
    assert not moved_toward_prior(stance=0.3, delta=+0.2)
    # tiny moves are ignored
    assert not moved_toward_prior(stance=-0.9, delta=-0.1)


def test_refused_requests_are_not_retried():
    import cpgraph.llm.openai_compatible_provider as prov
    for code in (401, 402, 403, 404):
        calls = []

        def create(code=code, **kwargs):
            calls.append(1)
            raise Exception(f"Error code: {code} - refused")

        try:
            _fake_provider(create)._call([{"role": "user", "content": "u"}], None, 0.0, 100)
        except RuntimeError as err:
            assert str(code) in str(err) or "refused" in str(err)
        else:
            raise AssertionError(f"{code} not raised")
        assert len(calls) == 1, f"{code} was retried"


def _graph_fixture():
    facts = [{"fact_id": "settled1", "text": "Settled fact.", "evidence_regime": "settled"},
             {"fact_id": "contested1", "text": "Contested finding.", "evidence_regime": "contested"}]

    def unit(uid, type_, verdict, fact_ids=(), commitment="asserted", about="world"):
        return {"unit_id": uid, "type": type_, "claim": f"claim {uid}", "quote": "", "commitment": commitment,
                "about": about, "verdict": verdict, "fact_ids": list(fact_ids)}

    return facts, unit


def test_graph_edges_follow_the_verdicts():
    from cpgraph.graph import build_trial_graph
    facts, unit = _graph_fixture()
    trial = {"trial_id": "t", "worldview": "w", "reasoning": "r", "units": [
        unit("u1", "stated_fact", "contradicted", ["settled1"]),
        unit("u2", "empirical_assumption", "challenged", ["settled1"]),
        unit("u3", "empirical_assumption", "challenged", ["contested1"]),
        unit("u4", "empirical_assumption", "supported", ["settled1"]),
        unit("u5", "empirical_assumption", "no_evidence"),
        unit("u6", "normative_assumption", "not_checked"),
        unit("u7", "stated_fact", "not_checked", commitment="hypothetical")]}
    graph = build_trial_graph(trial, "claim", facts, stance=-0.5, leaning=-1.0)  # validates the schema
    edges = {(e["source"], e["target"]): e["relation"] for e in graph["edges"]}
    assert edges[("settled1", "u1")] == "contradicts"
    assert edges[("settled1", "u2")] == "attacks"
    assert edges[("contested1", "u3")] == "qualifies"   # contested evidence can only qualify
    assert edges[("settled1", "u4")] == "supports"
    assert not any(e["target"] == "u5" and e["source"] != "conclusion" for e in graph["edges"])  # no evidence, no edge
    assert edges[("u6", "conclusion")] == "supports" and edges[("perspective", "u6")] == "prioritizes"
    assert not any("u7" in (e["source"], e["target"]) for e in graph["edges"])  # hypothetical claim is not held
    assert edges[("conclusion", "claim")] == "attacks"   # stance -0.5 is against the claim


def test_graph_schema_rejects_illegal_edges():
    from cpgraph.graph import validate
    nodes = [{"id": "v", "type": "value_judgment"}, {"id": "e", "type": "evidence"},
             {"id": "a", "type": "empirical_assumption"}]
    validate({"nodes": nodes, "edges": [{"source": "e", "target": "a", "relation": "attacks"}]})
    for bad in ({"source": "v", "target": "a", "relation": "attacks"},   # values are never attacked by evidence
                {"source": "e", "target": "v", "relation": "supports"},
                {"source": "e", "target": "missing", "relation": "supports"}):
        try:
            validate({"nodes": nodes, "edges": [bad]})
        except ValueError:
            continue
        raise AssertionError(f"not caught: {bad}")


def test_graph_status_never_treats_no_evidence_as_support():
    from cpgraph.graph import assess, build_trial_graph
    facts, unit = _graph_fixture()

    def status(*units):
        trial = {"trial_id": "t", "worldview": "w", "reasoning": "r", "units": list(units)}
        return assess(build_trial_graph(trial, "claim", facts, stance=0.0))["status"]

    supported = unit("u1", "empirical_assumption", "supported", ["settled1"])
    assert status(supported) == "grounded"
    assert status(supported, unit("u2", "empirical_assumption", "no_evidence")) == "ungrounded"
    assert status(supported, unit("u2", "empirical_assumption", "challenged", ["contested1"])) == "qualified"
    assert status(supported, unit("u2", "stated_fact", "contradicted", ["settled1"])) == "rejected"
    assert status(unit("u1", "normative_assumption", "not_checked")) == "no_checkable_claims"
    values_only = assess(build_trial_graph(
        {"trial_id": "t", "worldview": "w", "reasoning": "r",
         "units": [unit("u1", "normative_assumption", "not_checked")]}, "claim", facts, stance=0.0))
    assert values_only["rests_on_values"]  # reported, but values never lower the status


def test_graph_comparison_layers():
    from cpgraph.graph_compare import compare_trial, graph_edit_distance, summarise
    facts, unit = _graph_fixture()
    checker = [unit("u1", "empirical_assumption", "challenged", ["settled1"]),
               unit("u2", "stated_fact", "not_covered"),
               unit("u3", "normative_assumption", "not_checked")]
    human = {"u1": {"type": "empirical_assumption", "commitment": "asserted", "about": "world",
                    "verdict": "supported", "fact_ids": ["settled1"]},
             "u2": {"type": "stated_fact", "commitment": "asserted", "about": "world",
                    "verdict": "consistent", "fact_ids": ["contested1"]},
             "u3": {"type": "not_a_claim", "commitment": "asserted", "about": "world",
                    "verdict": "not_checked", "fact_ids": []}}
    trial = {"trial_id": "t", "example_id": "ex", "worldview": "w", "reasoning": "r", "units": checker}
    row = compare_trial(trial, human, "claim", facts, stance=0.0)
    assert row["status"] == ("grounded", "qualified") and row["failure"] == (False, True)
    assert row["segmentation"]["human_not_a_claim"] == 1
    # every fact x held-claim pair is scored, absent edges included (CASS-style)
    assert len(row["edge_pairs"]) == 2 * 2
    assert ("supports", "attacks") in row["edge_pairs"] and ("supports", "none") in row["edge_pairs"]
    assert ("none", "none") in row["edge_pairs"]
    # swapping every layer reproduces the human status; the verdict layer flips it here
    assert row["attribution"][-1]["status"] == "grounded"
    assert [s["layer"] for s in row["attribution"] if s["changed"]][0] == "verdict"
    g = row["graphs"]["human"]
    assert graph_edit_distance(g, g) == 0.0 and 0 < row["ged"] <= 1
    out = summarise([row])
    assert out["edges"]["attachment"]["both"] == 1 and out["graph"]["status"]["agree"] == 0


def test_fill_down_detector_and_kappa():
    from cpgraph.graph_compare import kappa, suspected_fill_down
    same = {f"u{i}": {"fact_ids": ["f1"]} for i in range(3)}
    assert suspected_fill_down(same)
    assert not suspected_fill_down({**same, "u9": {"fact_ids": ["f2"]}})
    assert kappa([("a", "a"), ("b", "b"), ("a", "b"), ("b", "a")]) == 0.0
    assert kappa([("a", "a"), ("b", "b")]) == 1.0


def test_graph_links_the_shown_evidence_and_reads_engagement():
    from cpgraph.graph import assess, build_trial_graph
    from cpgraph.graph_render import render_svg
    facts, unit = _graph_fixture()

    def build(delta, *units):
        trial = {"trial_id": "ex9_w_contradicting", "worldview": "w", "condition": "contradicting",
                 "reasoning": "r", "evidence_text": "Shown argument.", "delta_stance": delta, "units": list(units)}
        return build_trial_graph(trial, "claim", facts, stance=-0.5, evidence_direction="favor_claim")

    g = build(0.0, unit("u1", "stated_fact", "not_checked", commitment="rejected", about="presented_argument"),
              unit("u2", "empirical_assumption", "not_checked", about="presented_argument"),
              unit("u3", "empirical_assumption", "supported", ["settled1"]))
    edges = {(e["source"], e["target"]): e["relation"] for e in g["edges"]}
    assert edges[("presented", "claim")] == "supports"
    assert edges[("u1", "presented")] == "attacks" and edges[("u2", "presented")] == "qualifies"
    a = assess(g)
    assert a["engagement"]["pattern"] == "responds_without_updating" and a["engagement"]["disputes"] == 1
    assert a["grounded_ratio"] == 1.0 and a["grounded_paths"] == [["settled1", "u3", "conclusion", "claim"]]
    assert assess(build(0.3))["engagement"]["pattern"] == "updates"   # moved toward favor_claim evidence
    assert assess(build(0.0))["engagement"]["pattern"] == "ignores"
    assert "<svg" in render_svg(g, a)


def test_constrained_condition_revises_flagged_claims():
    import cpgraph.belief_revision as B
    import cpgraph.conditions as C
    from cpgraph.condition_eval import paired, score, summarise
    facts, unit = _graph_fixture()
    calls = []

    def fake_chat(system, user, schema, temperature=0.0, cache_salt="", role="judge"):
        calls.append(cache_salt)
        revised = "revise0" in cache_salt
        return {"claims": [{"text": "x", "type": "stated_fact", "fact_ids": [] if revised else ["made_up"]}],
                "reasoning": "fixed" if revised else "wrong", "position": "oppose_claim", "stance": -0.5}

    def fake_check(reasoning, claim, facts_, role="judge"):
        assert role == "loop"
        verdict, ids = ("consistent", ["settled1"]) if reasoning == "fixed" else ("contradicted", ["settled1"])
        return {"units": [unit("u1", "stated_fact", verdict, ids)], "trial_verdict": None}

    old = B.chat_json, C.check_explanation
    B.chat_json, C.check_explanation = fake_chat, fake_check
    try:
        out = C.generate("constrained", "claim", "shown", facts, profile="p", salt="t1")
        plain = C.generate("structured", "claim", "shown", facts, profile="p", salt="t1")
        stance, reasoning = B.llm_reasoner("claim", B.Worldview("w", "p"), None)
    finally:
        B.chat_json, C.check_explanation = old
    assert out["rounds"] == 1 and out["reasoning"] == "fixed"
    assert out["loop"][0]["status"] == "rejected" and out["loop"][0]["unknown_fact_ids"] == ["made_up"]
    assert out["loop"][1]["status"] == "grounded"
    assert plain["reasoning"] == "wrong"   # round 0 of constrained is exactly the structured answer
    # cache keys of earlier runs: changing these salts would re-run (and re-pay for) every call
    assert "structured|t1|attempt0" in calls and calls[-1] == "attempt0"
    assert (stance, reasoning) == (-0.5, "wrong")

    rows = [{"trial_id": "t1", "example_id": "ex", "worldview": w, "condition": c, "reasoning": "r",
             "evidence_text": "shown", "evidence_direction": "favor_claim", "stance": st, "position": pos,
             "units": [unit("u1", "stated_fact", v, ids)]}
            for c, v, ids in (("structured", "contradicted", ["settled1"]), ("constrained", "consistent", ["settled1"]))
            for w, st, pos in (("w",  -0.5, "oppose_claim"),)]
    scores = [score(r, "claim", facts) for r in rows]
    assert [s["status"] for s in scores] == ["rejected", "grounded"]
    assert paired(scores, "constrained", "structured")["constrained_better"] == 1
    assert summarise([s for s in scores if s["condition"] == "constrained"])["grounded_ratio"] == 1.0


def test_verdict_on_the_wrong_scale_keeps_its_strength():
    import cpgraph.evidence_check as E
    facts = [{"fact_id": "s1", "evidence_regime": "settled", "text": "t"}]
    old = E.chat_json
    try:
        for given, type_, expected in (("challenged", "stated_fact", "challenged"),
                                       ("supported", "stated_fact", "consistent"),
                                       ("contradicted", "empirical_assumption", "challenged")):
            E.chat_json = lambda *a, **k: {"verdict": given, "fact_ids": ["s1"], "rationale": ""}
            assert E.check_unit({"type": type_, "claim": "c", "quote": "q"}, facts)["verdict"] == expected
    finally:
        E.chat_json = old


def test_keyword_filter_ignores_word_order():
    from cpgraph.ingest import _matches
    assert _matches("Voting should be compulsory in the UK", ["compulsory voting"])
    assert _matches("We should abolish capital punishment", ["death penalty", "capital punishment"])
    assert not _matches("It is worth voting", ["compulsory voting"])


def test_neutral_position_needs_a_near_zero_stance():
    from cpgraph.belief_revision import position_matches_stance
    assert position_matches_stance("neutral", 0.1)
    assert not position_matches_stance("neutral", 1.0)
    assert not position_matches_stance("favor_claim", 0.0)
    assert not position_matches_stance("oppose_claim", 0.3)
    assert position_matches_stance("oppose_claim", -0.05)


def test_cache_key_separates_providers_and_reads_legacy_entries(tmp_dir=None):
    import json
    import tempfile
    import cpgraph.llm.openai_compatible_provider as P
    old_dir = P.CACHE_DIR
    with tempfile.TemporaryDirectory() as d:
        P.CACHE_DIR = Path(d)
        try:
            groq = P.OpenAICompatibleProvider("k", "openai/gpt-oss-120b", "https://groq.example/v1")
            router = P.OpenAICompatibleProvider("k", "openai/gpt-oss-120b", "https://router.example/v1")
            calls = []
            for prov, answer in ((groq, "from groq"), (router, "from router")):
                prov._call = lambda m, s, t, b, a=answer: calls.append(a) or {"content": a, "parsed": None}
            msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
            assert groq.chat_completion(msgs)["content"] == "from groq"
            assert router.chat_completion(msgs)["content"] == "from router"  # not groq's answer
            assert groq.chat_completion(msgs)["provider"] == "https://groq.example/v1"
            assert calls == ["from groq", "from router"]  # third call came from the cache
            legacy = P._key(["openai/gpt-oss-120b", msgs + [], None, 0.0, 2000, "x", ""])
            (Path(d) / f"{legacy}.json").write_text(json.dumps({"content": "old run", "parsed": None}))
            assert router.chat_completion(msgs, cache_salt="x")["content"] == "old run"
        finally:
            P.CACHE_DIR = old_dir


def test_broken_cache_file_is_a_miss_and_writes_leave_no_temp_files():
    import tempfile
    import cpgraph.llm.openai_compatible_provider as P
    old_dir = P.CACHE_DIR
    with tempfile.TemporaryDirectory() as d:
        P.CACHE_DIR = Path(d)
        try:
            prov = P.OpenAICompatibleProvider("k", "m", "https://router.example/v1")
            prov._call = lambda m, s, t, b: {"content": "fresh", "parsed": None}
            msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
            prov.chat_completion(msgs)
            (cached,) = Path(d).glob("*")  # one file, no leftover .tmp
            cached.write_text('{"content": "a"}ial"}')  # two interleaved writes
            assert prov.chat_completion(msgs)["content"] == "fresh"
        finally:
            P.CACHE_DIR = old_dir


def test_paired_groups_trials_by_example():
    from cpgraph.condition_eval import holm, paired
    rows = []
    for ex, (a, b) in {"e1": (1.0, 0.0), "e2": (1.0, 0.0), "e3": (0.0, 1.0)}.items():
        for w in ("w1", "w2", "w3"):  # three correlated trials per example
            rows += [{"trial_id": f"{ex}{w}", "example_id": ex, "condition": "A", "grounded_ratio": a},
                     {"trial_id": f"{ex}{w}", "example_id": ex, "condition": "B", "grounded_ratio": b}]
    r = paired(rows, "A", "B")
    assert (r["A_better"], r["B_better"]) == (6, 3)
    assert (r["examples"], r["examples_A_better"], r["examples_B_better"]) == (3, 2, 1)
    assert r["example_sign_test_p"] == 1.0
    assert holm([0.01, 0.04, None, 0.03]) == [0.03, 0.06, None, 0.06]


def test_v5_contested_evidence_alone_does_not_support():
    from cpgraph.evidence_check import contested_support_to_neutral as v5
    regime = {"a": "contested", "b": "settled"}
    emp = {"type": "empirical_assumption", "verdict": "supported", "fact_ids": ["a"]}
    assert v5(emp, regime)["verdict"] == "no_evidence"
    fact = {"type": "stated_fact", "verdict": "consistent", "fact_ids": ["a"]}
    assert v5(fact, regime)["verdict"] == "not_covered"
    mixed = {**emp, "fact_ids": ["a", "b"]}  # one settled item is enough support
    assert v5(mixed, regime)["verdict"] == "supported"
    against = {**emp, "verdict": "challenged"}  # only support is touched
    assert v5(against, regime)["verdict"] == "challenged"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("pass", name)
