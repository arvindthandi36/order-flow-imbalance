"""Small helpers for writing files safely."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_json(path: Path, data: Any, sort_keys: bool = False) -> None:
    """Write `data` to `path` as JSON without ever leaving a half-written file.

    The text goes to a temporary file in the same folder, which then takes the
    final name in a single step. A run that is killed part-way leaves the old
    file (or no file) behind, never a damaged one.

    A number that is "not a number" or infinite is refused: JSON has no way to
    write one, and a result that is not known should be written as null (None)
    by the code that knows why.
    """
    text = json.dumps(data, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    partial.replace(path)


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Save a table as a Parquet file without ever leaving a half-written file.

    Parquet is a compact file format for tables that keeps each column's type,
    so whole numbers come back as exactly the whole numbers that were saved.
    As in write_json, the file is written under a temporary name and renamed
    when complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    table.to_parquet(partial, index=False)
    partial.replace(path)
