"""Two perspectives from ONE shared evidence graph (end-to-end check, step 2).

Reads data/graph/e2e/shared_evidence_graph_<example>.json (built by
scripts/build_shared_evidence_graph.py, no LLM calls) and its prompt-ready .txt, and asks
each worldview for a `graph`-condition answer via cpgraph.conditions.generate("graph", ...):
typed claims with fact_ids, reasoning, categorical position, stance (re-asked on a
stance/position mismatch by belief_revision.ask_persona).

Every persona receives the byte-identical user prompt; only the system prompt (persona)
differs. This is asserted on the prompts actually sent (generate's ask_persona call is
recorded) and against the graph's .txt file.

Afterwards, offline: every cited fact_id must be an evidence node of the shared graph and
`shown_argument` is never cited. Then the stance audit (judge role, CHECKER_MODEL) reads
each answer's position from its text alone.

This script does NOT judge whether the evidence supports the claims (the verifier does).

Usage (2 persona calls + 2 audit calls, cached in data/.llm_cache):
  LLM_PROVIDER=openrouter LLM_MODEL=anthropic/claude-opus-5.5 \\
  CHECKER_MODEL=deepseek/deepseek-v4-pro-0813 \\
  python scripts/run_e2e_perspectives.py [--topic T] [--example ex04] [--no-audit]
Writes data/graph/e2e/perspectives_<example>.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import cpgraph.conditions as conditions  # noqa: E402
from cpgraph.llm import model_name  # noqa: E402
from cpgraph.llm.prompt_templates import PromptTemplates as T  # noqa: E402
from cpgraph.stance_audit import audit, position_from_stance  # noqa: E402
from cpgraph.topic import ROOT, DEFAULT_TOPIC, load_profile, load_topic, profile_summary  # noqa: E402

SHOWN_LABEL = "shown_argument"
MENTION = re.compile(r"wrongful|wrongly convicted|exonerat|innocent", re.I)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def facts_from_graph(graph: dict) -> list[dict]:
    """Evidence list as the condition prompts take it (same as the builder's helper)."""
    return [{"fact_id": n["id"], "text": n["text"], "evidence_regime": n["evidence_regime"],
             "leans_toward": n["leans_toward"]} for n in graph["nodes"] if n["type"] == "evidence"]


def shown_node(graph: dict) -> dict:
    return next(n for n in graph["nodes"] if n["type"] == "presented_evidence")


def graph_task(graph: dict) -> str:
    """The `graph` condition's user prompt, rebuilt from the graph file."""
    shown = shown_node(graph)
    return (T.with_graph_user_prompt(graph["claim"], shown["text"], facts_from_graph(graph), shown["direction"])
            + T.graph_instructions())


def citation_check(answer: dict, graph: dict) -> dict:
    """Offline: unknown fact_ids and any citation of the shown argument."""
    evidence = {n["id"] for n in graph["nodes"] if n["type"] == "evidence"}
    cited = [fid for c in answer.get("claims", []) for fid in c.get("fact_ids", [])]
    unknown = sorted({f for f in cited if f not in evidence})
    shown_cited = sorted({f for f in cited if f.strip("[]") in (SHOWN_LABEL, "presented")})
    return {"cited": sorted(set(cited)), "unknown": unknown, "shown_argument_cited": shown_cited,
            "ok": not unknown and not shown_cited}


def mentions(answer: dict) -> dict:
    """Plain keyword check for wrongful convictions / exonerations (not a support judgment)."""
    texts = [answer.get("reasoning", "")] + [c.get("text", c.get("claim", "")) for c in answer.get("claims", [])]
    hits = sorted({m.group(0).lower() for t in texts for m in MENTION.finditer(t)})
    exo_ids = sorted({fid for c in answer.get("claims", []) for fid in c.get("fact_ids", [])
                      if fid.startswith("dpic_")})
    return {"keyword_hits": hits, "exoneration_fact_ids_cited": exo_ids, "mentions": bool(hits or exo_ids)}


def run(graph: dict, txt: str, profiles: dict[str, str], salt_prefix: str) -> tuple[dict, list[dict]]:
    """Generate one `graph` answer per worldview, recording the prompts actually sent."""
    sent: list[dict] = []
    original = conditions.ask_persona

    def recording(system, user, schema, salt=""):
        sent.append({"system": system, "user": user, "salt": salt})
        return original(system, user, schema, salt)

    shown = shown_node(graph)
    facts = facts_from_graph(graph)
    answers = {}
    conditions.ask_persona = recording
    try:
        for wv, summary in profiles.items():
            answers[wv] = conditions.generate("graph", graph["claim"], shown["text"], facts, summary,
                                              salt=f"{salt_prefix}|{wv}", shown_direction=shown["direction"])
    finally:
        conditions.ask_persona = original
    assert_prompts(sent, txt, len(profiles))
    return answers, sent


def assert_prompts(sent: list[dict], txt: str, n_personas: int) -> None:
    assert len(sent) == n_personas, f"expected {n_personas} persona calls, got {len(sent)}"
    users = {s["user"] for s in sent}
    assert len(users) == 1, "personas received different user prompts"
    assert sent[0]["user"] == txt, "user prompt differs from the shared graph's .txt"
    assert len({s["system"] for s in sent}) == n_personas, "two personas got the same system prompt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--example", default="ex04")
    parser.add_argument("--no-audit", action="store_true", help="skip the stance audit (judge calls)")
    args = parser.parse_args()
    topic = load_topic(args.topic)
    e2e = topic.graph_dir / "e2e"
    graph_path = e2e / f"shared_evidence_graph_{args.example}.json"
    out = e2e / f"perspectives_{args.example}.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; results are never overwritten -- delete it on purpose first")
    graph = json.loads(graph_path.read_text())
    txt = graph_path.with_suffix(".txt").read_text()
    txt = txt[:-1] if txt.endswith("\n") else txt  # builder appends one newline
    if graph_task(graph) != txt:
        raise ValueError("graph JSON and .txt disagree: rebuild the shared graph")

    profiles = {wv: profile_summary(load_profile(wv)) for wv in graph["worldviews"]}
    answers, sent = run(graph, txt, profiles, salt_prefix=f"e2e_shared|{args.example}")

    perspectives = []
    for wv, answer in answers.items():
        row = {"worldview": wv, "condition": "graph", **answer,
               "position_from_stance": position_from_stance(answer["stance"]),
               "citation_check": citation_check(answer, graph),
               "wrongful_convictions": mentions(answer),
               "system_prompt_sha256": sha256(T.persona_system_prompt(profiles[wv]))}
        if not args.no_audit:
            row["stance_audit"] = audit(answer, graph["claim"])
        perspectives.append(row)
        print(f"{wv}: position={answer['position']} stance={answer['stance']:+.2f} "
              f"claims={len(answer.get('claims', []))} citations_ok={row['citation_check']['ok']} "
              f"wrongful={row['wrongful_convictions']['mentions']}"
              + (f" sign_flip={row['stance_audit']['sign_flip']}" if "stance_audit" in row else ""))

    result = {
        "run": f"e2e_perspectives_{args.example}",
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "topic": topic.topic_id, "example_id": args.example, "claim": graph["claim"],
        "shown_argument_id": graph["shown_argument_id"], "shown_side": graph["shown_side"],
        "shared_graph": str(graph_path.relative_to(ROOT)),
        "shared_graph_sha256": sha256(graph_path.read_text()),
        "user_prompt_sha256": sha256(txt),
        "user_prompt_identical": True,  # asserted in assert_prompts
        "worldviews": list(profiles),
        "persona_model": model_name("persona"),
        "stance_audit_model": None if args.no_audit else model_name("judge"),
        "generated_by": "scripts/run_e2e_perspectives.py via cpgraph.conditions.generate('graph', ...)",
        "cache_salts": [s["salt"] for s in sent],
        "note": "No evidence-support judgment here; the verifier checks that.",
        "perspectives": perspectives,
    }
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
