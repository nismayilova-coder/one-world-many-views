"""Fetch the raw PERSPECTRUM and Touché23-ValueEval files into data/raw/.

data/raw/ is gitignored (large, publicly re-downloadable), so anyone cloning
this repo needs to run this once before src/cpgraph/ingest.py will work.
"""
from pathlib import Path
import urllib.request

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

PERSPECTRUM_BASE = "https://raw.githubusercontent.com/CogComp/perspectrum/master/data/dataset"
PERSPECTRUM_FILES = [
    "perspectrum_with_answers_v1.0.json",
    "perspective_pool_v1.0.json",
    "evidence_pool_v1.0.json",
    "topic.json",
]

TOUCHE_BASE = "https://zenodo.org/records/10564870/files"
TOUCHE_FILES = [
    "arguments-training.tsv",
    "arguments-validation.tsv",
    "arguments-test.tsv",
    "labels-training.tsv",
    "labels-validation.tsv",
    "labels-test.tsv",
]


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"skip (exists): {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading: {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    for fname in PERSPECTRUM_FILES:
        fetch(f"{PERSPECTRUM_BASE}/{fname}", RAW_DIR / "perspectrum" / fname)
    for fname in TOUCHE_FILES:
        fetch(f"{TOUCHE_BASE}/{fname}?download=1", RAW_DIR / "touche23-valueeval" / fname)


if __name__ == "__main__":
    main()
