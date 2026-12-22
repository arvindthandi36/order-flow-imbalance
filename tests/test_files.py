"""Tests for the safe file-writing helper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ofi.files import write_json


def test_write_json_writes_readable_json_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "new folder" / "result.json"
    write_json(path, {"b": 2, "a": [1, 2, 3]})
    assert json.loads(path.read_text()) == {"b": 2, "a": [1, 2, 3]}
    assert path.read_text().endswith("}\n")
    assert [entry.name for entry in path.parent.iterdir()] == ["result.json"]


def test_write_json_replaces_an_earlier_file(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    write_json(path, {"version": 1, "long": "x" * 1000})
    write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 2}


def test_write_json_can_sort_the_keys(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    write_json(path, {"b": 1, "a": 2}, sort_keys=True)
    assert path.read_text().index('"a"') < path.read_text().index('"b"')


def test_write_json_leaves_the_earlier_file_whole_if_the_write_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "result.json"
    write_json(path, {"version": 1})

    # The new contents are written under another name first, and the final name
    # is touched only by one last renaming step. Make that step fail.
    def interrupted(self: Path, target: Path) -> Path:
        raise OSError("the disk is full")

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="the disk is full"):
        write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 1}  # the earlier file is untouched
