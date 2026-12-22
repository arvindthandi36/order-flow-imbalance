"""Tests for the safe file-writing helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ofi.files import write_json, write_table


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


def test_write_table_keeps_every_number_and_its_type(tmp_path: Path) -> None:
    # 9,999,999,999 is the price written for an empty ask level. It does not fit
    # in 32 bits, and above 2**53 a whole number is no longer exact as a decimal
    # fraction, so both must come back as the 64-bit whole numbers they were.
    table = pd.DataFrame({"price": [9_999_999_999, -9_999_999_999, 2**53 + 1], "size": [0, 0, 7]})
    path = tmp_path / "new folder" / "table.parquet"
    write_table(table, path)
    back = pd.read_parquet(path)
    assert back["price"].tolist() == [9_999_999_999, -9_999_999_999, 9_007_199_254_740_993]
    assert [str(kind) for kind in back.dtypes] == ["int64", "int64"]
    assert list(back.index) == [0, 1, 2]
    assert [entry.name for entry in path.parent.iterdir()] == ["table.parquet"]


def test_write_table_leaves_the_earlier_file_whole_if_the_write_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "table.parquet"
    write_table(pd.DataFrame({"version": [1]}), path)

    def interrupted(self: Path, target: Path) -> Path:
        raise OSError("the disk is full")

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="the disk is full"):
        write_table(pd.DataFrame({"version": [2]}), path)
    assert pd.read_parquet(path)["version"].tolist() == [1]  # the earlier file is untouched


def test_results_files_refuse_values_that_are_not_numbers(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    write_json(target, {"fine": 1.5})
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
            write_json(target, {"value": bad})
    assert json.loads(target.read_text()) == {"fine": 1.5}  # the earlier file is left as it was
    assert not target.with_name("out.json.partial").exists()
