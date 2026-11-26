"""Filter both corpora to one topic's claims/arguments and write the merged,
human-readable subset to <data_dir>/processed/<topic_id>.json.

Usage: python scripts/build_dataset.py [--topic capital_punishment]
Run `python scripts/download_data.py` first if data/raw/ is empty.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cpgraph.ingest import load_perspectrum, load_touche  # noqa: E402
from cpgraph.topic import DEFAULT_TOPIC, load_topic  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    topic = load_topic(parser.parse_args().topic)

    perspectrum = load_perspectrum(ROOT / "data" / "raw", topic.keywords)
    touche = load_touche(ROOT / "data" / "raw", topic.keywords)

    out_path = topic.processed_dir / f"{topic.topic_id}.json"
    out_path.write_text(json.dumps({"perspectrum": perspectrum, "touche": touche}, indent=2))

    n_persp = sum(len(c["perspectives"]) for c in perspectrum)
    n_touche_favor = sum(1 for a in touche if a["stance"] == "in favor of")
    n_touche_against = sum(1 for a in touche if a["stance"] == "against")
    print(f"PERSPECTRUM: {len(perspectrum)} claims, {n_persp} perspectives")
    print(f"Touché23-ValueEval: {len(touche)} arguments "
          f"({n_touche_favor} in favor / {n_touche_against} against)")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
