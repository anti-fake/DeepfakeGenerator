"""Read the bundled COCO caption subset or a local COCO captions JSON file."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTIONS = ROOT / "coco/captions_train2014_subset.json.gz"
SETS = ROOT / "coco/caption_sets.json"


def read_annotations(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["annotations"]
