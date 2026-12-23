"""Tests for the run on the simulated exchange.

Most use a stand-in session written out by hand, shaped like the ones QuantLab
returns, so that they do not need QuantLab. The last runs the real thing and is
skipped where QuantLab's folder is not beside this repository.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as Thing
from typing import Any

import numpy as np
import pytest

from ofi import config, quantlab_run

SECOND = 1_000_000  # QuantLab counts time in microseconds


def level(price: int, *sizes: int) -> Thing:
    return Thing(price_ticks=price, orders=tuple(Thing(remaining_quantity=size) for size in sizes))


def book(bid: tuple[int, ...] | None, ask: tuple[int, ...] | None) -> Thing:
    """A book with at most one level a side, each given as (price, size of each order...)."""
    return Thing(bids=() if bid is None else (level(*bid),), asks=() if ask is None else (level(*ask),))


def record(
    seconds: float, book_after: Thing, kind: str = "noise_arrival", trades: int = 0, price: int | None = None
) -> Thing:
    """One event and the book after it. An order with a `price` is a limit order, one without a market order."""
    is_order = kind != "latent_update"
    return Thing(
        event=Thing(time_us=int(seconds * SECOND), kind=Thing(value=kind)),
        order=Thing(price_ticks=price) if is_order else None,
        report=Thing(trades=tuple(range(trades))) if is_order else None,
        book_after=book_after,
    )


def session(records: list[Thing], seconds: int) -> Thing:
    return Thing(events=tuple(records), end_time_us=seconds * SECOND, simulator_version="test",
                 config=None)


# Four seconds. The book gains an ask at 0.5 s and a bid at 1.2 s, and is two-sided from then on.
#   after 1.2 s: bid 99 x 5,  ask 101 x 4          mid 100
#   after 1.5 s: bid 99 x 8,  ask 101 x 4          e = 8 - 5 = +3
#   after 2.0 s: bid 100 x 2, ask 101 x 4          the bid rose: e = +2      mid 100.5
#   after 2.6 s: bid 100 x 2, ask 101 x 1 (a trade took 3)   e = 4 - 1 = +3
#   after 3.5 s: bid 100 x 2, ask 102 x 6          the ask rose: e = +1      mid 101
SHORT = [
    record(0.5, book(None, (101, 4))),
    record(1.0, book(None, (101, 4)), kind="latent_update"),
    record(1.2, book((99, 2, 3), (101, 4))),
    record(1.5, book((99, 2, 3, 3), (101, 4))),
    record(2.0, book((100, 2), (101, 4))),
    record(2.6, book((100, 2), (101, 1)), kind="liquidity_arrival", trades=1),
    record(3.5, book((100, 2), (102, 6))),
]


def test_the_best_quotes_add_up_the_orders_at_the_best_prices() -> None:
    assert quantlab_run.best_quotes(book((99, 2, 3), (101, 4))) == (99, 5, 101, 4)
    assert quantlab_run.best_quotes(book(None, (101, 4))) is None
    assert quantlab_run.best_quotes(book((99, 2), None)) is None
    assert quantlab_run.best_quotes(book(None, None)) is None
    two_levels = Thing(bids=(level(99, 1), level(98, 50)), asks=(level(101, 2), level(105, 70)))
    assert quantlab_run.best_quotes(two_levels) == (99, 1, 101, 2)  # only the first level of each side


def test_an_event_has_an_imbalance_only_between_two_books_with_both_sides() -> None:
    _, states = quantlab_run.quote_states(session(SHORT, 4))
    result = quantlab_run.event_imbalances(states)
    assert np.isnan(result[:3]).all()  # no bid yet, and at 1.2 s the book before still lacked one
    assert result[3:].tolist() == [3.0, 2.0, 3.0, 1.0]


def test_windows_of_one_second() -> None:
    time_us, states = quantlab_run.quote_states(session(SHORT, 4))
    table = quantlab_run.windows(time_us, states, 1, 4 * SECOND)
    assert table["start_us"].tolist() == [0, SECOND, 2 * SECOND, 3 * SECOND]
    # Second 1 holds an event with no imbalance, so it has none. Second 2 holds the events at
    # 1.2 s (none) and 1.5 s, so it has none either. Second 3 holds +2 and +3. Second 4 holds +1.
    assert np.isnan(table["ofi"][:2]).all() and table["ofi"][2:].tolist() == [5.0, 1.0]
    # Mid in force at 0, 1, 2, 3 and 4 s: none, none, 100 (the event stamped 2.0 s has not happened
    # as second 3 begins), 100.5, 101.
    assert np.isnan(table["mid_change_ticks"][:2]).all()
    assert table["mid_change_ticks"][2:].tolist() == [0.5, 0.5]


def test_a_window_longer_than_the_session_does_not_exist() -> None:
    time_us, states = quantlab_run.quote_states(session(SHORT, 4))
    table = quantlab_run.windows(time_us, states, 10, 4 * SECOND)
    assert len(table["ofi"]) == len(table["mid_change_ticks"]) == len(table["start_us"]) == 0
    report = quantlab_run.regression(table)
    assert report["whole_windows_in_the_session"] == 0 and not report["fitted"]


def test_too_few_usable_windows_give_no_line_and_say_why() -> None:
    time_us, states = quantlab_run.quote_states(session(SHORT, 4))
    report = quantlab_run.regression(quantlab_run.windows(time_us, states, 1, 4 * SECOND))
    assert report == {
        "whole_windows_in_the_session": 4,
        "windows_with_imbalance_defined": 2,
        "windows_with_price_change_defined": 2,
        "windows_with_both": 2,
        "fitted": False,
        "reason": "fewer than 30 windows have both numbers",
    }


def test_enough_windows_are_fitted_and_windows_without_a_number_are_left_out() -> None:
    generator = np.random.default_rng(1)
    ofi = generator.integers(-20, 21, 60).astype(float)
    change = 0.25 * ofi + generator.normal(0, 0.1, 60)
    ofi[5], change[9] = np.nan, np.nan
    report = quantlab_run.regression({"ofi": ofi, "mid_change_ticks": change})
    assert report["windows_with_both"] == 58 and report["fitted"]
    assert report["windows_with_imbalance_defined"] == report["windows_with_price_change_defined"] == 59
    assert report["slope_ticks_per_share"] == pytest.approx(0.25, rel=0.02)
    assert report["r_squared"] > 0.99


def test_windows_in_which_nothing_varies_give_no_line() -> None:
    flat = {"ofi": np.arange(40.0), "mid_change_ticks": np.zeros(40)}
    report = quantlab_run.regression(flat)
    assert not report["fitted"] and report["reason"] == "the imbalance or the price change never varies"
    assert not quantlab_run.regression({"ofi": np.ones(40), "mid_change_ticks": np.arange(40.0)})["fitted"]


def test_the_description_of_the_short_session() -> None:
    report = quantlab_run.describe(session(SHORT, 4))
    assert report["session_seconds"] == 4.0
    assert report["events"] == 7
    assert report["events_by_kind"] == {"latent_update": 1, "liquidity_arrival": 1, "noise_arrival": 5}
    assert report["orders_submitted"] == 6 and report["orders_per_second"] == 1.5
    assert report["trades"] == 1
    assert report["limit_orders_submitted"] == 0  # none of the stand-in orders above was given a price
    assert report["states_with_bid_and_ask"] == 5
    assert report["share_of_time_with_bid_and_ask"] == pytest.approx((4 - 1.2) / 4)  # from 1.2 s to the end
    assert report["events_with_imbalance_defined"] == 4
    assert list(report["windows"]) == ["10s", "1s", "60s"]
    assert report["windows"]["1s"]["windows_with_both"] == 2


def test_a_session_with_no_events_is_described_without_an_error() -> None:
    report = quantlab_run.describe(session([], 5))
    assert report["events"] == 0 and report["share_of_time_with_bid_and_ask"] == 0.0
    assert report["windows"]["1s"]["whole_windows_in_the_session"] == 5


def test_quantlab_is_expected_beside_this_repository() -> None:
    assert quantlab_run.quantlab_folder() == config.REPO_ROOT.parent / "quantlab"
    assert quantlab_run.quantlab_folder().parent == config.REPO_ROOT.parent  # beside it, not inside it


def test_a_missing_folder_is_reported_with_the_way_to_get_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="git clone https://github.com/arvindthandi36/quantlab"):
        with quantlab_run.importable(tmp_path / "quantlab" / "src"):
            pass


def test_the_import_path_and_the_bytecode_setting_are_put_back(tmp_path: Path) -> None:
    path_before, setting_before = list(sys.path), sys.dont_write_bytecode
    with quantlab_run.importable(tmp_path):
        assert sys.path[0] == str(tmp_path) and sys.dont_write_bytecode is True
    assert sys.path == path_before and sys.dont_write_bytecode == setting_before
    with pytest.raises(RuntimeError), quantlab_run.importable(tmp_path):
        raise RuntimeError("the simulation failed")
    assert sys.path == path_before and sys.dont_write_bytecode == setting_before


def test_a_folder_that_is_not_a_git_repository_has_no_commit(tmp_path: Path) -> None:
    assert quantlab_run.commit_of(tmp_path) is None


@dataclasses.dataclass(frozen=True)
class Settings:
    """A stand-in for QuantLab's settings: one plain value, and one tuple as its own has."""

    seed: int = 42
    horizons: tuple[int, ...] = (1, 5)


def test_run_writes_what_a_stand_in_simulation_showed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # In place of QuantLab: modules of the same names whose run_simulation returns the short session above.
    stand_in = session(SHORT, 4)
    stand_in.config = Settings()
    simulation = types.ModuleType("quantlab.market.simulation")
    simulation.run_simulation = lambda: stand_in  # type: ignore[attr-defined]
    for name in ("quantlab", "quantlab.market"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "quantlab.market.simulation", simulation)
    (tmp_path / "quantlab" / "src").mkdir(parents=True)
    monkeypatch.setattr(quantlab_run, "quantlab_folder", lambda: tmp_path / "quantlab")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    summary = quantlab_run.run()
    assert json.loads(quantlab_run.summary_path().read_text()) == summary
    assert summary["quantlab"]["commit"] is None and summary["quantlab"]["simulator_version"] == "test"
    assert summary["quantlab"]["default_settings"] == {"seed": 42, "horizons": [1, 5]}
    assert summary["run"] == quantlab_run.describe(stand_in)


def test_the_ask_size_adds_up_every_order_at_the_best_ask() -> None:
    # Three sell orders of 4, 6 and 1 wait at 101, and two buy orders of 2 and 7 at 99.
    assert quantlab_run.best_quotes(book((99, 2, 7), (101, 4, 6, 1))) == (99, 9, 101, 11)


def test_an_event_stamped_exactly_on_a_window_end_belongs_to_the_next_window() -> None:
    # Three seconds, the book two-sided from the first event on.
    #   after 0.2 s: bid 99 x 5,  ask 101 x 4       no book before it: no imbalance     mid 100
    #   after 1.5 s: bid 99 x 6,  ask 101 x 4       e = 6 - 5 = +1
    #   after 2.0 s: bid 100 x 2, ask 101 x 4       the bid rose: e = +2                mid 100.5
    #   after 2.5 s: bid 100 x 2, ask 101 x 1       e = 4 - 1 = +3
    records = [
        record(0.2, book((99, 5), (101, 4))),
        record(1.5, book((99, 5, 1), (101, 4))),
        record(2.0, book((100, 2), (101, 4))),
        record(2.5, book((100, 2), (101, 1))),
    ]
    time_us, states = quantlab_run.quote_states(session(records, 3))
    table = quantlab_run.windows(time_us, states, 1, 3 * SECOND)
    # Second 2 is [1 s, 2 s): it holds +1 only. The event stamped 2.0 s is in second 3, with +3.
    assert np.isnan(table["ofi"][0]) and table["ofi"][1:].tolist() == [1.0, 5.0]
    # Mid in force at 1 s and at 2 s: 100 (the event stamped 2.0 s has not happened yet). At 3 s: 100.5.
    assert np.isnan(table["mid_change_ticks"][0]) and table["mid_change_ticks"][1:].tolist() == [0.0, 0.5]


def straight_line(windows: int, usable: int) -> dict[str, np.ndarray]:
    """`windows` windows on the line change = 2 + 0.5 x imbalance; all but the first `usable` lack an imbalance."""
    ofi = np.arange(windows, dtype=float)
    change = 2 + 0.5 * ofi
    ofi[usable:] = np.nan
    return {"ofi": ofi, "mid_change_ticks": change}


def test_twenty_nine_usable_windows_are_too_few_and_thirty_are_enough() -> None:
    assert quantlab_run.FEWEST_WINDOWS == 30
    too_few = quantlab_run.regression(straight_line(29, usable=29))
    assert too_few["windows_with_both"] == 29 and not too_few["fitted"]
    assert too_few["reason"] == "fewer than 30 windows have both numbers"
    enough = quantlab_run.regression(straight_line(30, usable=30))
    assert enough["windows_with_both"] == 30 and enough["fitted"] and "reason" not in enough


def test_the_windows_counted_towards_a_line_are_those_with_both_numbers_not_all_of_them() -> None:
    # 40 windows, more than the 30 needed, but only 25 of them have an imbalance.
    report = quantlab_run.regression(straight_line(40, usable=25))
    assert report["whole_windows_in_the_session"] == 40 and report["windows_with_price_change_defined"] == 40
    assert report["windows_with_imbalance_defined"] == report["windows_with_both"] == 25
    assert not report["fitted"] and report["reason"] == "fewer than 30 windows have both numbers"


def test_the_line_reported_has_its_own_slope_and_its_own_intercept() -> None:
    # Every window lies exactly on change = 2 + 0.5 x imbalance.
    report = quantlab_run.regression(straight_line(30, usable=30))
    assert report["slope_ticks_per_share"] == pytest.approx(0.5)
    assert report["intercept_ticks"] == pytest.approx(2.0)
    assert report["r_squared"] == pytest.approx(1.0)


def test_trades_are_counted_one_by_one_and_limit_orders_are_the_orders_with_a_price() -> None:
    # Four orders and one event that is not an order. The buy order at 1.5 s is filled by two
    # resting sell orders, so it makes two trades; the market order at 2.5 s makes one.
    two_sided = book((99, 5), (101, 4))
    records = [
        record(0.5, two_sided, price=99),
        record(1.0, two_sided, kind="latent_update"),
        record(1.5, two_sided, price=101, trades=2),
        record(2.5, two_sided, kind="liquidity_arrival", trades=1),  # a market order: no price
        record(3.0, two_sided, price=98),
    ]
    report = quantlab_run.describe(session(records, 4))
    assert report["events"] == 5 and report["orders_submitted"] == 4
    assert report["limit_orders_submitted"] == 3
    assert report["trades"] == 3  # not 2, the number of orders that traded


def test_a_limit_order_priced_at_zero_ticks_is_still_a_limit_order() -> None:
    two_sided = book((99, 5), (101, 4))
    report = quantlab_run.describe(session([record(0.5, two_sided, price=0), record(1.0, two_sided)], 2))
    assert report["orders_submitted"] == 2 and report["limit_orders_submitted"] == 1


def test_compiled_files_are_not_written_while_importing_even_if_python_would_write_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Python may itself be running with compiled files switched off, in which case a check that the
    # setting is True inside proves nothing. Switch them on first.
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    with quantlab_run.importable(tmp_path):
        assert sys.dont_write_bytecode is True
    assert sys.dont_write_bytecode is False
    with pytest.raises(RuntimeError), quantlab_run.importable(tmp_path):
        raise RuntimeError("the simulation failed")
    assert sys.dont_write_bytecode is False


def git(folder: Path, *words: str) -> str:
    """Run git in `folder` and return what it prints, as it prints it."""
    return subprocess.run(["git", "-C", str(folder), *words], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A throwaway git repository with one commit, holding model.py. Its settings are its own."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    folder = tmp_path / "quantlab"
    folder.mkdir()
    (folder / "model.py").write_text("SEED = 42\n")
    git(folder, "init", "--quiet")
    git(folder, "config", "user.name", "A Tester")
    git(folder, "config", "user.email", "tester@example.com")
    git(folder, "config", "commit.gpgsign", "false")
    git(folder, "add", "model.py")
    git(folder, "commit", "--quiet", "--message", "the first commit")
    return folder


def test_git_says_what_git_prints_without_the_line_end(repository: Path) -> None:
    printed = git(repository, "rev-parse", "HEAD")
    assert printed.endswith("\n") and len(printed) == 41  # forty characters and a line end
    assert quantlab_run.git_says(repository, "rev-parse", "HEAD") == printed[:40]
    assert quantlab_run.commit_of(repository) == printed[:40]  # of the folder itself: it has no src inside
    assert quantlab_run.git_says(repository, "no-such-command") is None  # git fails: nothing to say


def test_the_files_are_as_committed_until_a_tracked_file_changes(repository: Path) -> None:
    assert quantlab_run.files_as_committed(repository) is True
    # A file git does not track says nothing about the code that was committed.
    (repository / "notes.txt").write_text("not tracked\n")
    assert quantlab_run.files_as_committed(repository) is True
    (repository / "model.py").write_text("SEED = 43\n")
    assert quantlab_run.files_as_committed(repository) is False
    (repository / "model.py").write_text("SEED = 42\n")
    assert quantlab_run.files_as_committed(repository) is True
    # A tracked file that was deleted differs from the commit too.
    (repository / "model.py").unlink()
    assert quantlab_run.files_as_committed(repository) is False


def test_a_folder_that_is_not_a_git_repository_cannot_say_if_its_files_are_as_committed(tmp_path: Path) -> None:
    assert quantlab_run.files_as_committed(tmp_path) is None
    assert quantlab_run.git_says(tmp_path, "rev-parse", "HEAD") is None
    assert quantlab_run.git_says(tmp_path / "no_such_folder", "rev-parse", "HEAD") is None


def stand_in_for_quantlab(monkeypatch: pytest.MonkeyPatch, folder: Path, results: Path) -> Thing:
    """Put modules of QuantLab's names in its place, whose run_simulation returns the short session."""
    stand_in = session(SHORT, 4)
    stand_in.config = Settings()
    simulation = types.ModuleType("quantlab.market.simulation")
    simulation.run_simulation = lambda: stand_in  # type: ignore[attr-defined]
    for name in ("quantlab", "quantlab.market"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "quantlab.market.simulation", simulation)
    monkeypatch.setattr(quantlab_run, "quantlab_folder", lambda: folder)
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    return stand_in


def test_run_records_the_commit_of_the_folder_and_whether_its_files_are_as_committed(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repository / "src").mkdir()  # the folder Python imports from: empty here, and so unknown to git
    stand_in_for_quantlab(monkeypatch, repository, tmp_path / "results")
    block = quantlab_run.run()["quantlab"]
    assert block["commit"] == git(repository, "rev-parse", "HEAD").strip()
    assert block["files_as_committed"] is True
    (repository / "model.py").write_text("SEED = 43\n")
    changed = quantlab_run.run()["quantlab"]
    assert changed["commit"] == block["commit"] and changed["files_as_committed"] is False
    assert json.loads(quantlab_run.summary_path().read_text())["quantlab"] == changed


def test_run_asks_git_about_the_folder_of_quantlab_not_about_a_folder_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    (folder / "src").mkdir(parents=True)
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    asked: list[tuple[Path, tuple[str, ...]]] = []

    def answer(where: Path, *words: str) -> str:
        asked.append((where, words))
        return "" if words[0] == "status" else "0123abcd"

    monkeypatch.setattr(quantlab_run, "git_says", answer)
    block = quantlab_run.run()["quantlab"]
    assert block["commit"] == "0123abcd" and block["files_as_committed"] is True
    assert [where for where, _ in asked] == [folder, folder]
    assert [words for _, words in asked] == [("rev-parse", "HEAD"), ("status", "--porcelain", "--untracked-files=no")]


def test_a_folder_of_quantlab_that_is_not_a_repository_is_recorded_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "quantlab" / "src").mkdir(parents=True)
    stand_in_for_quantlab(monkeypatch, tmp_path / "quantlab", tmp_path / "results")
    block = quantlab_run.run()["quantlab"]
    assert block["commit"] is None and block["files_as_committed"] is None


@pytest.mark.skipif(not (quantlab_run.quantlab_folder() / "src").is_dir(), reason="QuantLab is not beside this repo")
def test_the_real_default_run_is_the_same_every_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    first: dict[str, Any] = quantlab_run.run()
    assert quantlab_run.run() == first  # the simulation takes its random numbers from a fixed seed
    report = first["run"]
    assert report["session_seconds"] == first["quantlab"]["default_settings"]["duration_us"] / SECOND
    assert report["events"] == sum(report["events_by_kind"].values())
    assert 0 <= report["share_of_time_with_bid_and_ask"] <= 1
    assert all(math.isfinite(value) for value in (report["orders_per_second"], report["session_seconds"]))
    assert not list((quantlab_run.quantlab_folder() / "src").rglob("__pycache__"))
