"""Small helpers for writing files safely."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any, sort_keys: bool = False) -> None:
    """Write `data` to `path` as JSON without ever leaving a half-written file.

    The text goes to a temporary file in the same folder, which then takes the
    final name in a single step. A run that is killed part-way leaves the old
    file (or no file) behind, never a damaged one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=2, sort_keys=sort_keys) + "\n")
    partial.replace(path)
