"""Local, annotated positions for the practice library."""

import json
from pathlib import Path


def load_studies():
    data = Path(__file__).resolve().parent / "study_data" / "study.json"
    try:
        records = json.loads(data.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {record["id"]: record for record in records}
