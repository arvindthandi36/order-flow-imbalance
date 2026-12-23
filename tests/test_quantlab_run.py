"""Tests for the run on the simulated exchange.

Most use stand-in sessions written out by hand, shaped like the ones QuantLab
returns, so that they do not need QuantLab. The last runs the real thing, for
the first three sessions of QuantLab's study only and with long sessions of
one minute, and is skipped where QuantLab's folder is not beside this
repository.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as Thing
from typing import Any

import numpy as np
import pytest

from ofi import config, quantlab_run, regressions
from ofi.imbalance import event_imbalance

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


def test_git_is_asked_with_the_folder_and_without_optional_locks_so_that_it_only_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[tuple[list[str], dict[str, Any]]] = []

    def spy(command: list[str], **settings: Any) -> Thing:
        commands.append((command, settings))
        return Thing(stdout="  M model.py\n")

    monkeypatch.setattr(quantlab_run.subprocess, "run", spy)
    assert quantlab_run.git_says(tmp_path, "status", "--porcelain") == "M model.py"
    assert quantlab_run.commit_of(tmp_path) == "M model.py"
    assert quantlab_run.files_as_committed(tmp_path) is False
    assert [command for command, _ in commands] == [
        ["git", "--no-optional-locks", "-C", str(tmp_path), "status", "--porcelain"],
        ["git", "--no-optional-locks", "-C", str(tmp_path), "rev-parse", "HEAD"],
        ["git", "--no-optional-locks", "-C", str(tmp_path), "status", "--porcelain", "--untracked-files=no"],
    ]
    # A failure of git must raise to be caught, and what it prints must be read as text.
    assert all(settings == {"capture_output": True, "text": True, "check": True} for _, settings in commands)


def test_asking_whether_the_files_are_as_committed_does_not_rewrite_the_index_of_the_repository(
    repository: Path,
) -> None:
    index = repository / ".git" / "index"
    # Written again with the same words, model.py has a new time: `git status` alone would now refresh its
    # index file to note it. Asked without optional locks it must leave every file of the repository alone.
    (repository / "model.py").write_text("SEED = 42\n")
    os.utime(repository / "model.py", (1_000_000_000, 1_000_000_000))
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    assert quantlab_run.files_as_committed(repository) is True
    assert quantlab_run.commit_of(repository) is not None
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    git(repository, "status")  # the plain command does rewrite it, so the check above can fail
    assert index.read_bytes() != before[0]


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


def lab_record(seconds: float, book_after: Thing, placed: int = 0, market: Thing | None = None) -> Thing:
    """One record of QuantLab's market-making lab: its time, the book after it, the market maker's new
    quotes (`placed` of them) and the event of the market behind it, if there was one."""
    return Thing(time_us=int(seconds * SECOND), book_after=book_after,
                 placed=tuple(Thing(price_ticks=100) for _ in range(placed)), market=market)


def arrival(price: int | None = None, trades: int = 0, kind: str = "noise_arrival") -> Thing:
    """An order sent by one of the other traders: a limit order if it has a `price`, else a market order.

    `kind` says which trader sent it, as QuantLab names the arrival of each.
    """
    return Thing(event=Thing(kind=Thing(value=kind)), order=Thing(price_ticks=price),
                 report=Thing(trades=tuple(range(trades))))


def no_order(kind: str = "latent_update") -> Thing:
    """An event of the market that is not an order: the hidden value moved."""
    return Thing(event=Thing(kind=Thing(value=kind)), order=None, report=None)


def write_the_study(folder: Path, seeds: list[int], recorded: dict[tuple[int, str], int]) -> None:
    """The two files of QuantLab's study that are read: its registration, and a line for each run it made."""
    evaluation = folder.joinpath("docs", "learning", "phase_05", "evaluation")
    evaluation.mkdir(parents=True, exist_ok=True)
    registration = {
        "design_digest": "0a1b2c",
        "registered_at": "2026-09-11T00:58:13+00:00",
        "spec": {"seeds": {"pool": "evaluation", "root": 20260911, "runs": len(seeds), "start": 0}},
        "simulation_seeds": seeds,
    }
    (evaluation / "registration.json").write_text(json.dumps(registration))
    lines = [
        # QuantLab also saves how many units the market maker posted: that is not the number of events.
        {"run_index": number, "variant": policy, "coverage": {"observed_records": events, "posted_units": 999}}
        for (number, policy), events in recorded.items()
    ]
    (evaluation / "runs.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


# The sessions the stand-in study registered, by their seeds, and the events the stand-in study recorded
# for each. The stand-in market below makes as many events as the seed under the fixed policy and one more
# under the inventory policy, so the record is right for every run but two: the second session under the
# fixed policy (6 recorded, 5 made) and the third under the inventory policy (no record at all).
SEEDS = [3, 5, 4]
RECORDED = {(0, "fixed"): 3, (1, "fixed"): 6, (2, "fixed"): 4, (0, "inventory"): 4, (1, "inventory"): 6}


def stand_in_for_quantlab(monkeypatch: pytest.MonkeyPatch, folder: Path, results: Path) -> Thing:
    """Put modules of QuantLab's names in its place, and the files of its study in `folder`.

    run_simulation returns the short session. The market-making lab makes, for a session, a record a
    second: first the market maker's two quotes, then limit orders from noise traders. What the stand-ins
    were asked is kept in `asked`, which is returned with the short session as `session`.
    """
    stand_in = session(SHORT, 4)
    stand_in.config = Settings()
    asked = Thing(session=stand_in, settings=[], seeds=[], labs=[])

    def maker_configuration(*, duration_us: int, strategy: str) -> dict[str, Any]:
        asked.settings.append((duration_us, strategy))
        return {"market": {"duration_us": duration_us}, "strategy": {"strategy": strategy}}

    def configurations(seed: int, settings: dict[str, Any]) -> tuple[Thing, Thing]:
        asked.seeds.append((seed, settings["strategy"]["strategy"]))
        return Thing(seed=seed), Thing(policy=settings["strategy"]["strategy"])

    class Lab:
        def __init__(self, market: Thing, maker: Thing, retain_records: bool = True, record_sink: Any = None) -> None:
            self.events = market.seed + (1 if maker.policy == "inventory" else 0)
            self.sink = record_sink
            asked.labs.append((market.seed, maker.policy, retain_records, type(record_sink)))

        def run_to_completion(self) -> None:
            for number in range(self.events):
                quotes = book((99, 5), (101, 4 + number))
                self.sink(lab_record(number, quotes, placed=2) if number == 0
                          else lab_record(number, quotes, market=arrival(price=99)))

    simulation = types.ModuleType("quantlab.market.simulation")
    simulation.run_simulation = lambda: stand_in  # type: ignore[attr-defined]
    lab = types.ModuleType("quantlab.market_making.lab")
    lab.MarketMakingLab = Lab  # type: ignore[attr-defined]
    maker = types.ModuleType("quantlab.research.adapters.maker")
    maker.maker_configuration = maker_configuration  # type: ignore[attr-defined]
    maker.configurations = configurations  # type: ignore[attr-defined]
    for name in ("quantlab", "quantlab.market", "quantlab.market_making", "quantlab.research",
                 "quantlab.research.adapters"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for module in (simulation, lab, maker):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    (folder / "src").mkdir(parents=True, exist_ok=True)
    write_the_study(folder, SEEDS, RECORDED)
    monkeypatch.setattr(quantlab_run, "quantlab_folder", lambda: folder)
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    return asked


def test_run_writes_what_a_stand_in_simulation_and_a_stand_in_study_showed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    asked = stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    summary = quantlab_run.run()
    assert json.loads(quantlab_run.summary_path().read_text()) == summary
    assert list(summary) == ["quantlab", "run", "study", "long_sessions"]
    assert summary["quantlab"]["commit"] is None and summary["quantlab"]["simulator_version"] == "test"
    assert summary["quantlab"]["default_settings"] == {"seed": 42, "horizons": [1, 5]}
    assert summary["run"] == quantlab_run.describe(asked.session)
    assert summary["study"] == quantlab_run.study(folder)
    assert summary["study"]["policies"]["fixed"]["sessions"] == 3  # with no limit, every session registered
    # The long sessions: the same three seeds (45 are asked for, three are registered), ten minutes each.
    assert summary["long_sessions"] == quantlab_run.study(folder, 45, 600)
    assert summary["long_sessions"]["session_seconds"] == 600 and summary["study"]["session_seconds"] == 30
    assert summary["long_sessions"]["policies"]["fixed"]["seconds_in_all"] == 1800.0
    # QuantLab was asked for both policies at 30 seconds first, then for both at 600 seconds.
    assert asked.settings[:4] == [(30 * SECOND, "fixed"), (30 * SECOND, "inventory"),
                                  (600 * SECOND, "fixed"), (600 * SECOND, "inventory")]


def test_the_long_sessions_are_forty_five_of_ten_minutes_which_hold_more_windows_than_a_real_stock_day() -> None:
    assert (quantlab_run.LONG_SECONDS, quantlab_run.LONG_SESSIONS, quantlab_run.STUDY_SECONDS) == (600, 45, 30)
    # 600 seconds are 60 windows of 10 seconds, so 45 sessions hold 2,700; a real stock-day has 1,980.
    assert quantlab_run.LONG_SESSIONS * (quantlab_run.LONG_SECONDS // 10) == 2_700 > 1_980


def study_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, int | None, int]]:
    """Put a stand-in in place of `study` that only keeps what it was asked: (folder, sessions, seconds)."""
    calls: list[tuple[Path, int | None, int]] = []

    def stand_in(
        folder: Path, sessions: int | None = None, seconds: int = quantlab_run.STUDY_SECONDS
    ) -> dict[str, Any]:
        calls.append((folder, sessions, seconds))
        return {"call": len(calls), "session_seconds": seconds, "policies": {}}

    monkeypatch.setattr(quantlab_run, "study", stand_in)
    return calls


def test_run_with_no_limit_asks_for_every_session_of_the_study_and_for_forty_five_long_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    calls = study_calls(monkeypatch)
    summary = quantlab_run.run()
    assert calls == [(folder, None, 30), (folder, 45, 600)]
    # What each call gave is saved under its own name.
    assert summary["study"] == {"call": 1, "session_seconds": 30, "policies": {}}
    assert summary["long_sessions"] == {"call": 2, "session_seconds": 600, "policies": {}}


def test_run_passes_its_limit_and_the_length_of_the_long_sessions_to_the_long_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    calls = study_calls(monkeypatch)
    summary = quantlab_run.run(sessions=2, long_seconds=90)
    # The limit holds for both sets; the length given is that of the long sessions only.
    assert calls == [(folder, 2, 30), (folder, 2, 90)]
    assert summary["long_sessions"]["session_seconds"] == 90 and summary["study"]["session_seconds"] == 30
    calls.clear()
    quantlab_run.run(sessions=50)  # a limit above 45 is not cut down to 45
    quantlab_run.run(long_seconds=120)  # a length alone leaves the number of long sessions at 45
    assert calls == [(folder, 50, 30), (folder, 50, 600), (folder, None, 30), (folder, 45, 120)]


def test_the_number_of_long_sessions_is_its_own_and_not_the_number_the_study_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    monkeypatch.setattr(quantlab_run, "LONG_SESSIONS", 2)
    summary = quantlab_run.run()
    assert [policy["sessions"] for policy in summary["study"]["policies"].values()] == [3, 3]
    long = summary["long_sessions"]["policies"]
    # The first two seeds, 3 and 5: that many events under the fixed policy and one more each under the other.
    assert [(policy["sessions"], policy["events"]) for policy in long.values()] == [(2, 8), (2, 10)]
    assert long["fixed"]["seconds_in_all"] == 1200.0


def test_run_with_long_sessions_of_another_length_measures_windows_of_that_length_of_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    asked = stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    summary = quantlab_run.run(sessions=1, long_seconds=120)
    assert asked.settings == [(30 * SECOND, "fixed"), (30 * SECOND, "inventory"),
                              (120 * SECOND, "fixed"), (120 * SECOND, "inventory")]
    long, short = summary["long_sessions"], summary["study"]
    assert (long["session_seconds"], short["session_seconds"]) == (120, 30)
    key = "sessions_with_the_number_of_events_the_study_recorded"
    for policy in quantlab_run.STUDY_POLICIES:
        # One session of two minutes: twelve windows of 10 seconds and two of 60; of 30 seconds: three and none.
        assert long["policies"][policy]["sessions"] == short["policies"][policy]["sessions"] == 1
        windows = long["policies"][policy]["windows"]
        assert windows["10s"]["rule_of_the_real_data"]["whole_windows_in_all_sessions"] == 12
        assert windows["60s"]["empty_side_counted_as_no_shares"]["whole_windows_in_all_sessions"] == 2
        assert short["policies"][policy]["windows"]["10s"]["rule_of_the_real_data"][
            "whole_windows_in_all_sessions"] == 3
        # Only the study's own sessions can be compared with the study's record of them.
        assert key not in long["policies"][policy] and short["policies"][policy][key] == 1
    assert json.loads(quantlab_run.summary_path().read_text()) == summary


def test_main_prints_the_default_run_and_then_both_sets_of_sessions_the_study_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_in_for_quantlab(monkeypatch, tmp_path / "quantlab", tmp_path / "results")
    quantlab_run.main()
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == ("QuantLab default run: 4 seconds, 6 orders, 1 trades, bid and ask both present for "
                          "70.0% of the time")
    headings = [line for line in printed if line.startswith("QuantLab ") and " policy: " in line]
    # The stand-in book has both sides from the first record at 0 s on, with 5 at the bid. Fixed quotes,
    # sessions of 3, 5 and 4 records a second apart: the ask is 4, 5, 6, ... for a second each and the
    # last lasts to the end. Of 30 seconds: (4 + 5 + 6 x 28) + (4 + 5 + 6 + 7 + 8 x 26) + (4 + 5 + 6 + 7 x 27)
    # = 611 shares at the ask over 90 seconds, so the depth is (5 + 611 / 90) / 2 = 5.89.
    assert headings[0] == ("QuantLab study, fixed policy: 3 sessions of 30 s, bid and ask both present for "
                           "100.0% of the time, depth 5.89")
    assert [line.split(":")[0] for line in headings] == [
        "QuantLab study, fixed policy", "QuantLab study, inventory policy",
        "QuantLab long_sessions, fixed policy", "QuantLab long_sessions, inventory policy",
    ]
    assert [line.split(": ")[1].split(",")[0] for line in headings] == [
        "3 sessions of 30 s", "3 sessions of 30 s", "3 sessions of 600 s", "3 sessions of 600 s",
    ]
    # Under each heading a line for each window length and rule: three lengths by two rules.
    assert len(printed) == 1 + 3 + 4 * (1 + 6) + 1
    assert "  60s rule_of_the_real_data: no line: no whole window of this length fits in a session" in printed
    assert "  60s rule_of_the_real_data: no line: fewer than 30 windows have both numbers" in printed
    assert printed[-1] == f"written to {tmp_path / 'results' / 'quantlab.json'}"


def test_run_passes_its_limit_on_the_number_of_sessions_to_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    summary = quantlab_run.run(sessions=1)
    assert summary["study"] == quantlab_run.study(folder, 1)
    assert [policy["sessions"] for policy in summary["study"]["policies"].values()] == [1, 1]
    assert summary["long_sessions"] == quantlab_run.study(folder, 1, 600)
    assert [policy["sessions"] for policy in summary["long_sessions"]["policies"].values()] == [1, 1]
    assert json.loads(quantlab_run.summary_path().read_text()) == summary


def test_run_records_the_commit_of_the_folder_and_whether_its_files_are_as_committed(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The folder Python imports from is empty here, and so unknown to git; the files of the study are
    # not tracked either, and a file git does not track says nothing about the code that was committed.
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
    stand_in_for_quantlab(monkeypatch, tmp_path / "quantlab", tmp_path / "results")
    block = quantlab_run.run()["quantlab"]
    assert block["commit"] is None and block["files_as_committed"] is None


# --- The sessions of QuantLab's study -----------------------------------------------------------------------
#
# In the study a side of the book is often empty. The quotes after an event are then written with a
# stand-in for the empty side: no shares, at a price of 0 for a bid and of 2^62 ticks for an ask.

EMPTY = (*quantlab_run.NO_BID, *quantlab_run.NO_ASK)  # no bid and no ask
FAR = quantlab_run.NO_ASK[0]  # the price that stands for "no ask"


def test_an_empty_side_is_quoted_as_no_shares_at_a_price_worse_than_any_other() -> None:
    assert quantlab_run.NO_BID == (0, 0)  # below every bid: prices are positive
    assert quantlab_run.NO_ASK == (2**62, 0) and 2**62 < np.iinfo(np.int64).max  # above every ask
    assert quantlab_run.RULES == ("rule_of_the_real_data", "empty_side_counted_as_no_shares")
    assert quantlab_run.side_quotes(book(None, None)) == (0, 0, 2**62, 0) == EMPTY
    assert quantlab_run.side_quotes(book((99, 2, 3), None)) == (99, 5, 2**62, 0)
    assert quantlab_run.side_quotes(book(None, (101, 4, 6, 1))) == (0, 0, 101, 11)


def test_the_quotes_of_a_two_sided_book_add_up_every_order_at_each_best_price() -> None:
    # Two buy orders of 2 and 7 wait at 99, and three sell orders of 4, 6 and 1 at 101.
    assert quantlab_run.side_quotes(book((99, 2, 7), (101, 4, 6, 1))) == (99, 9, 101, 11)
    two_levels = Thing(bids=(level(99, 1), level(98, 50)), asks=(level(101, 2), level(105, 70)))
    assert quantlab_run.side_quotes(two_levels) == (99, 1, 101, 2)  # only the first level of each side
    # Where the book has both sides the two ways of reading it agree.
    assert quantlab_run.side_quotes(two_levels) == quantlab_run.best_quotes(two_levels)


def test_quotes_are_two_sided_only_if_neither_side_is_the_stand_in_for_an_empty_one() -> None:
    assert quantlab_run.two_sided((99, 5, 101, 4)) is True
    assert quantlab_run.two_sided((0, 0, 101, 4)) is False  # no bid
    assert quantlab_run.two_sided((99, 5, FAR, 0)) is False  # no ask
    assert quantlab_run.two_sided(EMPTY) is False
    # A side that is there is there whatever its size is said to be: it is the price that is looked at.
    assert quantlab_run.two_sided((1, 0, FAR - 1, 0)) is True


def test_the_first_event_is_measured_from_an_empty_book() -> None:
    # A sell order of 4 at 101 arrives in an empty book: supply was added, so e = -4.
    assert quantlab_run.imbalances_with_empty_sides([(0, 0, 101, 4)]).tolist() == [-4.0]
    # A buy order of 5 at 99: e = +5. Both at once (the market maker's two quotes): 5 - 4 = +1.
    assert quantlab_run.imbalances_with_empty_sides([(99, 5, FAR, 0)]).tolist() == [5.0]
    assert quantlab_run.imbalances_with_empty_sides([(99, 5, 101, 4)]).tolist() == [1.0]
    # An event that leaves the book as empty as it was (a latent update, say) has none.
    assert quantlab_run.imbalances_with_empty_sides([EMPTY]).tolist() == [0.0]
    nothing = quantlab_run.imbalances_with_empty_sides([])
    assert nothing.shape == (0,) and nothing.dtype == float


def test_a_side_that_empties_takes_away_its_last_size_and_a_side_that_reappears_adds_its_new_size() -> None:
    quotes = [
        (99, 5, 101, 4),  # from the empty book: +5 - 4 = +1
        (0, 0, 101, 4),  # the bid empties: its last size, 5, goes: -5
        (98, 7, 101, 4),  # a bid reappears, 7 at 98: +7
        (98, 7, FAR, 0),  # the ask empties: supply of 4 goes, which is pressure upwards: +4
        (98, 7, 102, 6),  # an ask reappears, 6 at 102: -6
        (98, 9, 102, 6),  # an ordinary step, 2 more at the bid: +2
        EMPTY,  # both sides empty at once: -9 + 6 = -3
        EMPTY,  # empty to empty: nothing
        (0, 0, 102, 3),  # an ask alone, from empty: -3
        (0, 0, 102, 1),  # 2 of it trade or are cancelled, the bid still empty: +2
    ]
    result = quantlab_run.imbalances_with_empty_sides(quotes)
    assert result.tolist() == [1.0, -5.0, 7.0, 4.0, -6.0, 2.0, -3.0, 0.0, -3.0, 2.0]
    assert result.dtype == float and len(result) == len(quotes)  # one for each event, the first included


def test_between_two_sided_quotes_the_imbalance_is_the_one_of_the_real_data() -> None:
    # The session of four seconds above, from the moment it has both sides.
    quotes = [(99, 5, 101, 4), (99, 8, 101, 4), (100, 2, 101, 4), (100, 2, 101, 1), (100, 2, 102, 6)]
    by_formula = event_imbalance(*(np.array(column) for column in zip(*quotes)))
    assert by_formula[1:].tolist() == [3, 2, 3, 1]
    result = quantlab_run.imbalances_with_empty_sides(quotes)
    assert result[1:].tolist() == [3.0, 2.0, 3.0, 1.0]
    assert result[0] == 1.0  # the formula gives a first state 0; here the book before it is the empty one
    # The rule of the real data gives the same numbers for the same events, and none for the first.
    assert quantlab_run.event_imbalances(list(quotes))[1:].tolist() == result[1:].tolist()


def test_window_sums_add_the_events_of_each_window_and_take_the_mid_in_force_at_each_edge() -> None:
    time_us = np.array([0.5, 1.0, 1.5, 2.5]) * SECOND
    imbalance = np.array([1.0, 2.0, np.nan, 4.0])
    mids = np.array([10.0, np.nan, 11.0, 12.5])
    table = quantlab_run.window_sums(time_us.astype(np.int64), imbalance, mids, 1, 3 * SECOND)
    assert table["start_us"].tolist() == [0, SECOND, 2 * SECOND]
    # Second 1 holds +1. Second 2 holds the event stamped 1.0 s and the one with no imbalance: none.
    assert table["ofi"][[0, 2]].tolist() == [1.0, 4.0] and np.isnan(table["ofi"][1])
    # Mid in force at 0, 1, 2 and 3 s: none, 10 (the event stamped 1.0 s has not happened yet), 11, 12.5.
    assert np.isnan(table["mid_change_ticks"][0]) and table["mid_change_ticks"][1:].tolist() == [1.0, 1.5]
    # Half a second more of session adds no whole window.
    longer = quantlab_run.window_sums(time_us.astype(np.int64), imbalance, mids, 1, 3 * SECOND + SECOND // 2)
    assert longer["start_us"].tolist() == [0, SECOND, 2 * SECOND] and len(longer["ofi"]) == 3
    # Windows of two seconds: one whole window, [0 s, 2 s), which holds the event with no imbalance.
    two = quantlab_run.window_sums(time_us.astype(np.int64), imbalance, mids, 2, 3 * SECOND)
    assert two["start_us"].tolist() == [0] and np.isnan(two["ofi"]).all() and np.isnan(two["mid_change_ticks"]).all()


def test_window_sums_of_a_session_without_events_are_zero_imbalance_and_no_price_change() -> None:
    none = np.zeros(0)
    table = quantlab_run.window_sums(none.astype(np.int64), none, none, 1, 2 * SECOND)
    assert table["ofi"].tolist() == [0.0, 0.0] and np.isnan(table["mid_change_ticks"]).all()
    short = quantlab_run.window_sums(none.astype(np.int64), none, none, 10, 2 * SECOND)
    assert len(short["start_us"]) == len(short["ofi"]) == len(short["mid_change_ticks"]) == 0


# Three seconds in which the bid is gone for a while, an event falls exactly on a window edge and
# another exactly on the end of the session.
#   after 0.2 s: bid 99 x 5,  ask 101 x 4    from the empty book: +5 - 4 = +1         mid 100
#   after 1.0 s: bid 100 x 2, ask 101 x 4    the bid rose: +2                         mid 100.5
#   after 1.4 s: no bid,      ask 101 x 4    the bid empties: -2                      no mid
#   after 1.7 s: bid 100 x 3, ask 101 x 4    a bid reappears: +3                      mid 100.5
#   after 2.5 s: bid 100 x 3, ask 102 x 6    the ask rose: its old size, +4           mid 101
#   after 3.0 s: bid 100 x 8, ask 102 x 6    +5, as the session ends
GAPPED_TIMES = [0.2, 1.0, 1.4, 1.7, 2.5, 3.0]
GAPPED_QUOTES = [(99, 5, 101, 4), (100, 2, 101, 4), (0, 0, 101, 4), (100, 3, 101, 4), (100, 3, 102, 6),
                 (100, 8, 102, 6)]


def gapped_windows(seconds: int = 1) -> dict[str, dict[str, np.ndarray]]:
    time_us = (np.array(GAPPED_TIMES) * SECOND).astype(np.int64)
    return quantlab_run.session_windows(time_us, GAPPED_QUOTES, seconds, 3 * SECOND)


def test_a_window_with_a_one_sided_instant_has_no_imbalance_under_the_first_rule_and_one_under_the_second() -> None:
    tables = gapped_windows()
    assert list(tables) == ["rule_of_the_real_data", "empty_side_counted_as_no_shares"]
    real, extended = tables["rule_of_the_real_data"], tables["empty_side_counted_as_no_shares"]
    # The rule of the real data. Second 1 holds the first event, which has no book with two sides before
    # it. Second 2 holds the events at 1.4 s and 1.7 s, each next to a book with no bid. Second 3: +4.
    assert np.isnan(real["ofi"][:2]).all() and real["ofi"][2] == 4.0
    # An empty side counted as no shares. Second 1: +1. Second 2: +2 - 2 + 3 = +3. Second 3: +4.
    assert extended["ofi"].tolist() == [1.0, 3.0, 4.0]
    for table in (real, extended):
        assert table["start_us"].tolist() == [0, SECOND, 2 * SECOND]


def test_the_first_window_of_a_session_has_no_price_change_under_either_rule() -> None:
    for table in gapped_windows().values():
        # No mid price is in force at 0 s. At 1 s it is 100 (the event stamped 1.0 s has not happened
        # yet), at 2 s 100.5 and at 3 s 101.
        assert np.isnan(table["mid_change_ticks"][0])
        assert table["mid_change_ticks"][1:].tolist() == [0.5, 0.5]
    # The same if the first event is stamped 0 s exactly: it is not before the instant the session starts.
    at_once = quantlab_run.session_windows(np.array([0, SECOND]), [(99, 5, 101, 4), (99, 6, 101, 4)], 1, 2 * SECOND)
    for table in at_once.values():
        assert np.isnan(table["mid_change_ticks"][0]) and table["mid_change_ticks"][1] == 0.0


def test_an_event_on_a_window_edge_is_in_the_later_window_and_one_on_the_end_of_the_session_in_none() -> None:
    extended = gapped_windows()["empty_side_counted_as_no_shares"]
    # The +2 stamped 1.0 s is in second 2 (second 1 would be 1 + 2 = 3 with it, and second 2 only +1).
    assert extended["ofi"][:2].tolist() == [1.0, 3.0]
    # The +5 stamped 3.0 s is in no window: second 3 would be 4 + 5 = 9 with it.
    assert extended["ofi"][2] == 4.0 and extended["ofi"].sum() == 8.0
    assert gapped_windows()["rule_of_the_real_data"]["ofi"][2] == 4.0
    # One window of three seconds holds everything but that last event; it starts with no mid, so no change.
    whole = gapped_windows(seconds=3)
    assert whole["empty_side_counted_as_no_shares"]["ofi"].tolist() == [8.0]
    assert np.isnan(whole["rule_of_the_real_data"]["ofi"]).all()
    assert all(np.isnan(table["mid_change_ticks"]).all() for table in whole.values())


def test_a_window_that_ends_while_a_side_is_empty_has_no_price_change_under_either_rule() -> None:
    # Bid and ask from 0.5 s, the ask gone from 1.5 s to 2.5 s: no mid price is in force at 2 s.
    time_us = (np.array([0.5, 1.5, 2.5]) * SECOND).astype(np.int64)
    quotes = [(99, 5, 101, 4), (99, 5, FAR, 0), (99, 5, 103, 2)]
    tables = quantlab_run.session_windows(time_us, quotes, 1, 3 * SECOND)
    for table in tables.values():
        assert np.isnan(table["mid_change_ticks"]).all()  # windows 2 and 3 have the 2 s edge at one end
    # The imbalance is still counted under the second rule: +1, then +4 as the ask goes, then -2 as one returns.
    assert tables["empty_side_counted_as_no_shares"]["ofi"].tolist() == [1.0, 4.0, -2.0]
    assert np.isnan(tables["rule_of_the_real_data"]["ofi"]).all()


def test_no_session_gives_the_pooled_line_nothing_to_fit_and_it_says_why() -> None:
    assert quantlab_run.pooled_line([], 60, depth=3.0) == {
        "fitted": False, "reason": "no whole window of this length fits in a session",
    }


def test_too_few_windows_in_all_sessions_give_no_pooled_line() -> None:
    # Two sessions of three windows each. The first window of a session has no price change.
    one = {"ofi": np.array([1.0, 2.0, np.nan]), "mid_change_ticks": np.array([np.nan, 0.5, 1.0])}
    other = {"ofi": np.array([np.nan, -1.0, 4.0]), "mid_change_ticks": np.array([np.nan, -0.5, 0.0])}
    assert quantlab_run.pooled_line([one, other], 10, depth=3.0) == {
        "whole_windows_in_all_sessions": 6,
        "windows_with_imbalance_defined": 4,
        "windows_with_price_change_defined": 4,
        "windows_with_both": 3,  # the second of the first session, the second and third of the other
        "fitted": False,
        "reason": "fewer than 30 windows have both numbers",
    }


def noisy_sessions() -> list[dict[str, np.ndarray]]:
    """Four sessions of ten windows near the line change = 0.25 x imbalance, three windows lacking a number."""
    generator = np.random.default_rng(2)
    tables = []
    for _ in range(4):
        ofi = generator.integers(-20, 21, 10).astype(float)
        tables.append({"start_us": np.arange(10) * SECOND, "ofi": ofi,
                       "mid_change_ticks": 0.25 * ofi + generator.normal(0, 1, 10)})
    tables[0]["ofi"][1] = np.nan
    tables[2]["mid_change_ticks"][0] = np.nan
    tables[3]["ofi"][4] = tables[3]["mid_change_ticks"][4] = np.nan
    return tables


def test_enough_windows_give_the_pooled_line_with_its_intervals_and_the_slope_times_the_depth() -> None:
    tables = noisy_sessions()
    report = quantlab_run.pooled_line(tables, 10, depth=8.0)
    ofi = np.concatenate([table["ofi"] for table in tables])
    change = np.concatenate([table["mid_change_ticks"] for table in tables])
    usable = np.isfinite(ofi) & np.isfinite(change)
    line = regressions.line_report(ofi[usable], change[usable], 10)
    assert report == {
        "whole_windows_in_all_sessions": 40,
        "windows_with_imbalance_defined": 38,
        "windows_with_price_change_defined": 38,
        "windows_with_both": 37,
        "fitted": True,
        **line,
        "price_change_standard_deviation_ticks": float(np.std(change[usable], ddof=1)),
        "slope_times_average_depth": line["slope_ticks_per_share"] * 8.0,
    }
    assert "whole_windows_in_the_session" not in report and "reason" not in report
    assert report["windows"] == 37 and report["slope_ticks_per_share"] == pytest.approx(0.25, rel=0.1)
    assert report["slope_times_average_depth"] == pytest.approx(2.0, rel=0.1)  # 0.25 x 8
    # The window length reaches the bootstrap: blocks of 300 seconds are 30 windows of 10 seconds.
    assert report["bootstrap_block_windows"] == 30
    assert quantlab_run.pooled_line(tables, 60, depth=8.0)["bootstrap_block_windows"] == 5


def test_the_standard_deviation_of_the_price_change_is_the_sample_one_of_the_windows_used() -> None:
    # 36 usable windows whose price change is -1, 0, +1 twelve times over: the mean is 0 and the squares
    # add up to 24, so the sample variance is 24 / 35 (dividing by 36 would give 24 / 36).
    change = np.tile([-1.0, 0.0, 1.0], 12)
    ofi = 4 * change + np.tile([1.0, -1.0], 18)
    # Four windows that are not used, with price changes that would swamp the others: two with no
    # imbalance, and two with no price change in a second session.
    first = {"ofi": np.concatenate([ofi, [np.nan, np.nan]]), "mid_change_ticks": np.concatenate([change, [50, -80]])}
    second = {"ofi": np.array([7.0, -3.0]), "mid_change_ticks": np.array([np.nan, np.nan])}
    report = quantlab_run.pooled_line([first, second], 10, depth=2.0)
    assert report["whole_windows_in_all_sessions"] == 40 and report["windows_with_both"] == 36
    assert report["price_change_standard_deviation_ticks"] == pytest.approx(math.sqrt(24 / 35), rel=1e-12)
    assert report["price_change_standard_deviation_ticks"] != pytest.approx(math.sqrt(24 / 36), rel=1e-3)
    assert isinstance(report["price_change_standard_deviation_ticks"], float)
    # The same windows with every price change doubled: twice the standard deviation, whatever the imbalance.
    first["mid_change_ticks"] = first["mid_change_ticks"] * 2
    doubled = quantlab_run.pooled_line([first, second], 10, depth=2.0)
    assert doubled["price_change_standard_deviation_ticks"] == pytest.approx(2 * math.sqrt(24 / 35), rel=1e-12)


def test_a_pooled_line_that_was_not_fitted_has_no_standard_deviation_of_the_price_change() -> None:
    few = {"ofi": np.arange(5.0), "mid_change_ticks": np.arange(5.0)}
    assert "price_change_standard_deviation_ticks" not in quantlab_run.pooled_line([few], 10, depth=2.0)


def noted(*records: Thing) -> quantlab_run.SessionNotes:
    notes = quantlab_run.SessionNotes()
    for each in records:
        notes(each)
    return notes


def test_the_notes_of_a_session_start_empty() -> None:
    notes = quantlab_run.SessionNotes()
    assert notes.time_us == [] and notes.quotes == []
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (0, 0, 0)
    assert isinstance(notes.orders, Counter) and sum(notes.orders.values()) == 0


def test_the_two_quotes_of_the_market_maker_are_two_limit_orders() -> None:
    notes = noted(lab_record(1.0, book((99, 2), (101, 2)), placed=2))
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (2, 0, 0)
    assert notes.time_us == [SECOND] and notes.quotes == [(99, 2, 101, 2)]
    # A refresh that places one new quote only (the other side is at its limit) adds one.
    notes(lab_record(2.0, book((99, 2), None), placed=1))
    assert (notes.limit_orders, notes.market_orders) == (3, 0)
    assert notes.time_us == [SECOND, 2 * SECOND] and notes.quotes[1] == (99, 2, FAR, 0)


def test_an_order_of_another_trader_is_a_limit_order_if_it_has_a_price_and_a_market_order_if_not() -> None:
    two_sided = book((99, 5), (101, 4))
    notes = noted(lab_record(0.5, two_sided, market=arrival(price=99)))
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (1, 0, 0)
    notes(lab_record(0.7, two_sided, market=arrival()))  # a market order that found nothing to trade with
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (1, 1, 0)
    notes(lab_record(0.8, two_sided, market=arrival(price=0)))  # a price of 0 ticks is still a price
    assert (notes.limit_orders, notes.market_orders) == (2, 1)
    unpriced = Thing(event=Thing(kind=Thing(value="liquidity_arrival")), order=Thing(), report=None)
    notes(lab_record(0.9, two_sided, market=unpriced))  # an order with no price at all
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (2, 2, 0)


def test_trades_are_counted_one_by_one_from_the_report_of_each_order() -> None:
    two_sided = book((99, 5), (101, 4))
    notes = noted(
        lab_record(0.5, two_sided, market=arrival(trades=2)),  # a market order filled by two resting orders
        lab_record(1.5, two_sided, market=arrival(price=101, trades=1)),  # a limit order that crossed
        lab_record(2.5, two_sided, market=arrival(price=98)),  # a limit order that rests
    )
    assert notes.trades == 3  # not 2, the number of orders that traded
    assert (notes.limit_orders, notes.market_orders) == (2, 1)


def test_records_without_an_order_add_a_time_and_quotes_and_nothing_else() -> None:
    notes = noted(
        lab_record(1.0, book(None, None)),  # no event of the market behind it
        lab_record(2.0, book(None, (101, 4)), market=no_order()),  # the hidden value moved
    )
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (0, 0, 0)
    assert notes.time_us == [SECOND, 2 * SECOND]
    assert notes.quotes == [EMPTY, (0, 0, 101, 4)]
    # Neither was sent by anybody: the kind of an event that is not an order is not a sender.
    assert sum(notes.orders.values()) == 0 and notes.orders["latent_update"] == 0


def test_the_orders_of_a_session_are_counted_by_who_sent_them() -> None:
    two_sided = book((99, 5), (101, 4))
    notes = noted(
        lab_record(0.0, two_sided, placed=2),  # the market maker's opening quotes
        lab_record(0.3, two_sided, market=arrival(price=99, kind="noise_arrival")),
        lab_record(0.5, two_sided, market=arrival(kind="liquidity_arrival", trades=1)),
        lab_record(0.6, two_sided, market=arrival(price=101, kind="informed_arrival", trades=1)),
        lab_record(0.7, two_sided, market=no_order()),
        lab_record(0.8, two_sided, market=arrival(price=98, kind="noise_arrival")),
        lab_record(1.0, two_sided, placed=1),  # a refresh that places one quote only
        lab_record(1.2, two_sided, market=arrival(price=100, kind="noise_arrival")),
        # A record may hold both: an order of the market and a quote the market maker placed in answer.
        lab_record(1.4, two_sided, placed=1, market=arrival(kind="informed_arrival")),
    )
    assert {sender: count for sender, count in notes.orders.items() if count} == {
        "market_maker": 2 + 1 + 1, "noise_arrival": 3, "liquidity_arrival": 1, "informed_arrival": 2,
    }
    # Every order is counted once: 4 + 3 + 1 + 2 = 10 are the 8 limit orders and the 2 market orders.
    assert sum(notes.orders.values()) == 10 == notes.limit_orders + notes.market_orders
    assert (notes.limit_orders, notes.market_orders, notes.trades) == (8, 2, 2)
    assert quantlab_run.MAKER == "market_maker"


def session_notes(events: list[tuple[float, tuple[int, int, int, int]]], limit_orders: int = 0,
                  market_orders: int = 0, trades: int = 0, **orders: int) -> quantlab_run.SessionNotes:
    """The notes of a session given as (seconds, quotes after the event), its three counts and its orders
    by sender (market_maker=4, noise_arrival=1, ...)."""
    notes = quantlab_run.SessionNotes()
    notes.time_us = [int(seconds * SECOND) for seconds, _ in events]
    notes.quotes = [quotes for _, quotes in events]
    notes.limit_orders, notes.market_orders, notes.trades = limit_orders, market_orders, trades
    notes.orders.update(orders)
    return notes


def two_tiny_sessions() -> list[quantlab_run.SessionNotes]:
    """Two sessions of four seconds.

    The first: empty for 1 s; then bid 99 x 4, ask 101 x 2 for 1 s (depth 3 a side, spread 2); then no
    bid for 1 s; then bid 99 x 6, ask 102 x 10 for the last second (depth 8, spread 3).
    The second: bid 100 x 1, ask 101 x 1 from 0 s for 3 s (depth 1, spread 1); then empty for 1 s.
    The first has 6 orders (4 quotes of the market maker, 1 limit order of a noise trader and 1 market
    order of a liquidity trader) and the second 10 (2, 5 and 3 market orders of informed traders).
    """
    first = session_notes([(1.0, (99, 4, 101, 2)), (2.0, (0, 0, 101, 2)), (3.0, (99, 6, 102, 10))],
                          limit_orders=5, market_orders=1, trades=2,
                          market_maker=4, noise_arrival=1, liquidity_arrival=1)
    second = session_notes([(0.0, (100, 1, 101, 1)), (3.0, EMPTY)], limit_orders=7, market_orders=3, trades=1,
                           noise_arrival=5, market_maker=2, informed_arrival=3)
    return [first, second]


def test_the_report_of_a_policy_weights_depth_and_spread_by_the_time_each_state_lasted() -> None:
    report = quantlab_run.policy_report(two_tiny_sessions(), 4, window_seconds=(1,))
    assert report["sessions"] == 2 and report["seconds_in_all"] == 8.0 and report["events"] == 5
    # Bid and ask together for 1 + 1 seconds of the first session and 3 of the second: 5 of 8.
    assert report["share_of_time_with_bid_and_ask"] == 0.625
    # Depth over those 5 seconds: (3 x 1 + 8 x 1 + 1 x 3) / 5 = 2.8. The plain average of the three
    # states would be 4, and over all 8 seconds 1.75.
    assert report["average_depth_shares"] == pytest.approx(2.8)
    # Spread: (2 x 1 + 3 x 1 + 1 x 3) / 5 = 1.6. The plain average would be 2.
    assert report["average_spread_ticks"] == pytest.approx(1.6)
    # 5 + 7 limit orders and 1 + 3 market orders in 8 seconds, and 2 + 1 trades.
    assert report["limit_orders_per_second"] == 1.5 and report["market_orders_per_second"] == 0.5
    assert report["trades"] == 3
    assert list(report) == ["sessions", "seconds_in_all", "events", "limit_orders_per_second",
                            "market_orders_per_second", "orders_per_second_by_sender", "trades",
                            "share_of_time_with_bid_and_ask", "average_depth_shares", "average_spread_ticks",
                            "windows"]


def test_the_orders_a_second_of_each_sender_are_added_over_the_sessions_and_listed_by_name() -> None:
    report = quantlab_run.policy_report(two_tiny_sessions(), 4, window_seconds=(1,))
    # Over the 8 seconds of the two sessions: 4 + 2 quotes of the market maker, 1 + 5 orders of noise
    # traders, 3 of informed traders (second session only) and 1 of a liquidity trader (first only).
    assert report["orders_per_second_by_sender"] == {
        "informed_arrival": 3 / 8, "liquidity_arrival": 1 / 8, "market_maker": 6 / 8, "noise_arrival": 6 / 8,
    }
    assert list(report["orders_per_second_by_sender"]) == [
        "informed_arrival", "liquidity_arrival", "market_maker", "noise_arrival",
    ]
    # The seconds are those of all sessions, also of one in which a sender sent nothing.
    three = quantlab_run.policy_report([*two_tiny_sessions(), session_notes([])], 4, window_seconds=(1,))
    assert three["orders_per_second_by_sender"]["informed_arrival"] == 3 / 12
    # Sessions without an order give no sender at all, and a sender who sent nothing is not listed.
    quiet = quantlab_run.policy_report([noted(lab_record(1.0, book((99, 5), (101, 4))))], 4, window_seconds=(1,))
    assert quiet["orders_per_second_by_sender"] == {}


def test_the_windows_of_a_policy_are_pooled_over_its_sessions_under_each_rule() -> None:
    report = quantlab_run.policy_report(two_tiny_sessions(), 4, window_seconds=(1, 4, 10))
    assert list(report["windows"]) == ["1s", "4s", "10s"]
    too_few = {"fitted": False, "reason": "fewer than 30 windows have both numbers"}
    # Windows of 1 second, four a session.
    # The rule of the real data, first session: second 1 holds no event, so its imbalance is 0; every
    # event after it is next to a book without two sides (the empty one, then the one with no bid).
    # No mid is in force at 0 s or 1 s (the event stamped 1.0 s has not happened), at 3 s there is no
    # bid: no window has a price change. Second session: the event at 0 s follows the empty book and
    # the one at 3 s leaves an empty one, so seconds 1 and 4 have no imbalance and seconds 2 and 3 have
    # 0; the mid is 100.5 at 1, 2 and 3 s and missing at 0 and 4 s, so seconds 2 and 3 have a change of 0.
    assert report["windows"]["1s"]["rule_of_the_real_data"] == {
        "whole_windows_in_all_sessions": 8, "windows_with_imbalance_defined": 1 + 2,
        "windows_with_price_change_defined": 0 + 2, "windows_with_both": 2, **too_few,
    }
    # With an empty side counted as no shares every window has an imbalance.
    assert report["windows"]["1s"]["empty_side_counted_as_no_shares"] == {
        "whole_windows_in_all_sessions": 8, "windows_with_imbalance_defined": 8,
        "windows_with_price_change_defined": 2, "windows_with_both": 2, **too_few,
    }
    # A window as long as the session exists, one a session, though it starts with no mid price.
    assert report["windows"]["4s"]["rule_of_the_real_data"] == {
        "whole_windows_in_all_sessions": 2, "windows_with_imbalance_defined": 0,
        "windows_with_price_change_defined": 0, "windows_with_both": 0, **too_few,
    }
    assert report["windows"]["4s"]["empty_side_counted_as_no_shares"]["windows_with_imbalance_defined"] == 2
    # A window longer than the session does not.
    none = {"fitted": False, "reason": "no whole window of this length fits in a session"}
    assert report["windows"]["10s"] == {"rule_of_the_real_data": none, "empty_side_counted_as_no_shares": none}


def test_the_default_window_lengths_of_a_policy_are_those_of_the_real_data() -> None:
    report = quantlab_run.policy_report(two_tiny_sessions(), 4)
    assert list(report["windows"]) == ["10s", "1s", "60s"]


def test_a_policy_with_no_two_sided_instant_has_no_depth_and_no_spread() -> None:
    report = quantlab_run.policy_report([session_notes([(1.0, (0, 0, 101, 2))]), session_notes([])], 4, (1,))
    assert report["share_of_time_with_bid_and_ask"] == 0.0 and report["events"] == 1
    assert math.isnan(report["average_depth_shares"]) and math.isnan(report["average_spread_ticks"])


def wandering_session(seed: int, seconds: int) -> quantlab_run.SessionNotes:
    """A session with an event every second, at half past it, after which the quotes are drawn anew."""
    generator = np.random.default_rng(seed)
    events = []
    for second in range(seconds):
        bid = 99 + int(generator.integers(0, 2))
        ask = bid + int(generator.integers(4, 7))  # a spread of 4 to 6 ticks
        events.append((second + 0.5, (bid, int(generator.integers(10, 30)), ask, int(generator.integers(10, 30)))))
    return session_notes(events)


def test_the_slope_of_a_policy_is_multiplied_by_its_average_depth_not_by_its_spread() -> None:
    report = quantlab_run.policy_report([wandering_session(1, 40), wandering_session(2, 40)], 40, (1,))
    depth, spread = report["average_depth_shares"], report["average_spread_ticks"]
    assert 10 <= depth <= 30 and 4 <= spread <= 6  # far apart, so the two cannot be mistaken
    real = report["windows"]["1s"]["rule_of_the_real_data"]
    extended = report["windows"]["1s"]["empty_side_counted_as_no_shares"]
    # 40 windows a session. The first of each holds the first event and starts with no mid price.
    assert real["whole_windows_in_all_sessions"] == extended["whole_windows_in_all_sessions"] == 80
    assert real["windows_with_imbalance_defined"] == 78 and extended["windows_with_imbalance_defined"] == 80
    assert real["windows_with_both"] == extended["windows_with_both"] == real["windows"] == 78
    assert real["fitted"] and extended["fitted"]
    # The book always has both sides, so the 78 windows used are the same under the two rules.
    assert extended["slope_ticks_per_share"] == real["slope_ticks_per_share"]
    assert real["slope_times_average_depth"] == pytest.approx(real["slope_ticks_per_share"] * depth)
    assert real["bootstrap_block_windows"] == 78  # 300 one-second windows would be a block: there are only 78


def test_the_seeds_of_the_study_are_read_from_its_registration(tmp_path: Path) -> None:
    # QuantLab's seeds are whole numbers far too large for a float: they must come through digit for digit.
    large = 104028857410887472668814679577317847870885581108404738183356074930982114099453
    write_the_study(tmp_path, [11, large, 33], {})
    assert quantlab_run.study_seeds(tmp_path) == {
        "registration_file": "docs/learning/phase_05/evaluation/registration.json",
        "design_digest": "0a1b2c",
        "seeds": {"pool": "evaluation", "root": 20260911, "runs": 3, "start": 0},
        "simulation_seeds": [11, large, 33],
    }
    assert quantlab_run.STUDY_FOLDER == ("docs", "learning", "phase_05", "evaluation")


def test_the_events_the_study_recorded_are_read_by_session_number_and_policy(tmp_path: Path) -> None:
    write_the_study(tmp_path, [11, 22], {(0, "fixed"): 125, (0, "inventory"): 131, (1, "fixed"): 140})
    assert quantlab_run.study_event_counts(tmp_path) == {
        (0, "fixed"): 125, (0, "inventory"): 131, (1, "fixed"): 140,
    }
    write_the_study(tmp_path, [], {})
    assert quantlab_run.study_event_counts(tmp_path) == {}


def test_the_study_runs_each_registered_session_under_both_policies_fixed_quotes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    asked = stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    report = quantlab_run.study(folder)
    assert list(report) == ["source", "session_seconds", "policies"]
    assert report["source"] == {
        "registration_file": "docs/learning/phase_05/evaluation/registration.json",
        "design_digest": "0a1b2c",
        "seeds": {"pool": "evaluation", "root": 20260911, "runs": 3, "start": 0},
    }
    assert report["session_seconds"] == 30 and list(report["policies"]) == ["fixed", "inventory"]
    # QuantLab was asked for sessions of 30 seconds in its own unit, once for each policy, and then for
    # each seed in the order registered; no record is kept by the lab itself, each goes to the notes.
    assert asked.settings == [(30 * SECOND, "fixed"), (30 * SECOND, "inventory")]
    assert asked.seeds == [(3, "fixed"), (5, "fixed"), (4, "fixed"), (3, "inventory"), (5, "inventory"),
                           (4, "inventory")]
    assert asked.labs == [(seed, policy, False, quantlab_run.SessionNotes) for seed, policy in asked.seeds]
    fixed, inventory = report["policies"]["fixed"], report["policies"]["inventory"]
    assert fixed["settings"] == {"market": {"duration_us": 30 * SECOND}, "strategy": {"strategy": "fixed"}}
    assert inventory["settings"]["strategy"] == {"strategy": "inventory"}
    # The stand-in market makes 3, 5 and 4 events under the fixed policy and one more each under the other.
    assert (fixed["sessions"], fixed["events"], fixed["seconds_in_all"]) == (3, 12, 90.0)
    assert (inventory["sessions"], inventory["events"]) == (3, 15)
    # The first record of a session is the market maker's two quotes and every other one a limit order.
    assert fixed["limit_orders_per_second"] == pytest.approx((3 * 2 + 2 + 4 + 3) / 90)
    assert fixed["market_orders_per_second"] == 0.0
    assert fixed["orders_per_second_by_sender"] == {"market_maker": 6 / 90, "noise_arrival": 9 / 90}
    assert inventory["orders_per_second_by_sender"] == {"market_maker": 6 / 90, "noise_arrival": 12 / 90}
    # Sessions of 30 seconds hold three windows of 10 seconds, thirty of 1 second and none of 60.
    assert list(fixed["windows"]) == ["10s", "1s", "60s"]
    assert fixed["windows"]["10s"]["rule_of_the_real_data"]["whole_windows_in_all_sessions"] == 9
    assert fixed["windows"]["1s"]["empty_side_counted_as_no_shares"]["whole_windows_in_all_sessions"] == 90
    assert fixed["windows"]["60s"]["rule_of_the_real_data"] == {
        "fitted": False, "reason": "no whole window of this length fits in a session",
    }
    assert quantlab_run.study(folder) == report


def test_the_study_counts_the_sessions_that_have_the_number_of_events_the_study_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    key = "sessions_with_the_number_of_events_the_study_recorded"
    policies = quantlab_run.study(folder)["policies"]
    # Fixed quotes: 3, 5 and 4 events made against 3, 6 and 4 recorded. Inventory: 4, 6 and 5 made against
    # 4, 6 and no record, and a session with no record cannot be said to match.
    assert policies["fixed"][key] == 2 and policies["inventory"][key] == 2
    # The record of each policy is its own: with the records of the fixed policy the inventory runs match 0.
    write_the_study(folder, SEEDS, {(0, "fixed"): 3, (1, "fixed"): 5, (2, "fixed"): 4})
    policies = quantlab_run.study(folder)["policies"]
    assert policies["fixed"][key] == 3 and policies["inventory"][key] == 0


def test_the_study_can_be_limited_to_its_first_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "quantlab"
    asked = stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    key = "sessions_with_the_number_of_events_the_study_recorded"
    policies = quantlab_run.study(folder, sessions=2)["policies"]
    assert asked.seeds == [(3, "fixed"), (5, "fixed"), (3, "inventory"), (5, "inventory")]
    assert (policies["fixed"]["sessions"], policies["fixed"]["events"], policies["fixed"][key]) == (2, 8, 1)
    inventory = policies["inventory"]
    assert (inventory["sessions"], inventory["events"], inventory[key]) == (2, 10, 2)
    assert policies["fixed"]["seconds_in_all"] == 60.0
    assert policies["fixed"]["windows"]["10s"]["rule_of_the_real_data"]["whole_windows_in_all_sessions"] == 6
    one = quantlab_run.study(folder, sessions=1)["policies"]
    assert (one["fixed"]["sessions"], one["fixed"][key], one["inventory"][key]) == (1, 1, 1)


def test_sessions_of_another_length_are_run_with_that_length_and_are_not_compared_with_the_record_of_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    asked = stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    key = "sessions_with_the_number_of_events_the_study_recorded"
    # The record is there and would match two runs of each policy; it is of sessions of 30 seconds.
    report = quantlab_run.study(folder, seconds=60)
    assert list(report) == ["source", "session_seconds", "policies"] and report["session_seconds"] == 60
    assert report["source"] == quantlab_run.study(folder)["source"]  # the same registration, the same seeds
    # QuantLab was asked for one minute in its own unit, microseconds.
    assert asked.settings[:2] == [(60 * SECOND, "fixed"), (60 * SECOND, "inventory")]
    assert asked.seeds[:6] == [(3, "fixed"), (5, "fixed"), (4, "fixed"), (3, "inventory"), (5, "inventory"),
                               (4, "inventory")]
    for name, policy in report["policies"].items():
        assert key not in policy and list(policy)[-1] == "settings"
        assert policy["settings"] == {"market": {"duration_us": 60 * SECOND}, "strategy": {"strategy": name}}
        assert (policy["sessions"], policy["seconds_in_all"]) == (3, 180.0)
        # Three sessions of a minute hold 18 windows of 10 seconds, 180 of 1 second and 3 of 60.
        whole = [policy["windows"][length]["rule_of_the_real_data"]["whole_windows_in_all_sessions"]
                 for length in ("10s", "1s", "60s")]
        assert whole == [18, 180, 3]
    # The same 12 events under the fixed policy as in 30 seconds (the stand-in makes as many as the seed).
    assert report["policies"]["fixed"]["events"] == 12
    assert report["policies"]["fixed"]["orders_per_second_by_sender"] == {
        "market_maker": 6 / 180, "noise_arrival": 9 / 180,
    }
    assert key in quantlab_run.study(folder, seconds=quantlab_run.STUDY_SECONDS)["policies"]["fixed"]


def test_sessions_of_another_length_do_not_open_the_record_of_the_study_which_those_of_its_own_length_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "quantlab"
    stand_in_for_quantlab(monkeypatch, folder, tmp_path / "results")
    folder.joinpath("docs", "learning", "phase_05", "evaluation", "runs.jsonl").unlink()
    for seconds in (29, 31, 600):
        report = quantlab_run.study(folder, sessions=2, seconds=seconds)
        assert report["session_seconds"] == seconds
        assert [policy["sessions"] for policy in report["policies"].values()] == [2, 2]
    with pytest.raises(FileNotFoundError, match="runs.jsonl"):
        quantlab_run.study(folder, sessions=2)
    with pytest.raises(FileNotFoundError, match="runs.jsonl"):
        quantlab_run.study(folder, sessions=2, seconds=30)
    # The registration is needed whatever the length: the seeds come from it.
    folder.joinpath("docs", "learning", "phase_05", "evaluation", "registration.json").unlink()
    with pytest.raises(FileNotFoundError, match="registration.json"):
        quantlab_run.study(folder, sessions=2, seconds=600)


@pytest.mark.skipif(not (quantlab_run.quantlab_folder() / "src").is_dir(), reason="QuantLab is not beside this repo")
def test_the_real_default_run_and_the_first_sessions_of_the_real_study_are_the_same_every_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    # Three of the 1,000 sessions and long sessions of one minute instead of ten, to keep this quick.
    first: dict[str, Any] = quantlab_run.run(sessions=3, long_seconds=60)
    # The simulation takes its random numbers from fixed seeds.
    assert quantlab_run.run(sessions=3, long_seconds=60) == first
    assert list(first) == ["quantlab", "run", "study", "long_sessions"]
    report = first["run"]
    assert report["session_seconds"] == first["quantlab"]["default_settings"]["duration_us"] / SECOND
    assert report["events"] == sum(report["events_by_kind"].values())
    assert 0 <= report["share_of_time_with_bid_and_ask"] <= 1
    assert all(math.isfinite(value) for value in (report["orders_per_second"], report["session_seconds"]))
    # The study's own record of its runs, read here line by line: the events of its first three sessions.
    folder = quantlab_run.quantlab_folder()
    recorded = {"fixed": 0, "inventory": 0}
    with folder.joinpath("docs", "learning", "phase_05", "evaluation", "runs.jsonl").open() as lines:
        for line in lines:
            row = json.loads(line)
            if row["run_index"] < 3:
                recorded[row["variant"]] += row["coverage"]["observed_records"]
    assert list(first["study"]["policies"]) == ["fixed", "inventory"]
    for policy, result in first["study"]["policies"].items():
        assert result["sessions"] == 3 and result["seconds_in_all"] == 90.0
        assert result["events"] == recorded[policy] > 0
        assert result["sessions_with_the_number_of_events_the_study_recorded"] == 3
        assert result["settings"]["market"]["duration_us"] == 30 * SECOND
        assert result["settings"]["strategy"]["strategy"] == policy
        assert 0 < result["share_of_time_with_bid_and_ask"] <= 1
        assert result["windows"]["10s"]["rule_of_the_real_data"]["whole_windows_in_all_sessions"] == 9
        # Every order has a sender, and the senders are the market maker and the three kinds of trader.
        by_sender = result["orders_per_second_by_sender"]
        assert set(by_sender) == {"market_maker", "noise_arrival", "informed_arrival", "liquidity_arrival"}
        assert sum(by_sender.values()) == pytest.approx(
            result["limit_orders_per_second"] + result["market_orders_per_second"])
    # The long sessions: the same three seeds and settings with only the length changed, to one minute here.
    long = first["long_sessions"]
    assert long["session_seconds"] == 60 and first["study"]["session_seconds"] == 30
    assert long["source"] == first["study"]["source"]
    assert list(long["policies"]) == ["fixed", "inventory"]
    for policy, result in long["policies"].items():
        assert result["sessions"] == 3 and result["seconds_in_all"] == 180.0
        assert "sessions_with_the_number_of_events_the_study_recorded" not in result
        assert result["settings"]["market"]["duration_us"] == 60 * SECOND
        assert result["settings"]["strategy"]["strategy"] == policy
        short = first["study"]["policies"][policy]
        different = {"duration_us"}
        assert {name: value for name, value in result["settings"]["market"].items() if name not in different} == {
            name: value for name, value in short["settings"]["market"].items() if name not in different}
        assert result["settings"]["strategy"] == short["settings"]["strategy"]
        assert result["events"] > short["events"]  # twice the time
        assert 0 < result["share_of_time_with_bid_and_ask"] <= 1
        # Three sessions of a minute hold 18 windows of 10 seconds (3 x 6) and 3 of 60 seconds.
        for rule in quantlab_run.RULES:
            assert result["windows"]["10s"][rule]["whole_windows_in_all_sessions"] == 18
            assert result["windows"]["60s"][rule]["whole_windows_in_all_sessions"] == 3
        assert set(result["orders_per_second_by_sender"]) == {
            "market_maker", "noise_arrival", "informed_arrival", "liquidity_arrival"}
    assert not list((folder / "src").rglob("__pycache__"))
