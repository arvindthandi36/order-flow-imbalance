"""Tests for the order flow imbalance and its windows.

The first tests follow the worked example in ofi.imbalance line by line. The
window tests use a session of four minutes, [10:00:00, 10:04:00), with one
minute left out at each end.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ofi import config, imbalance
from ofi.book import EMPTY_BID_PRICE
from ofi.days import save_tables

TEN = 36_000 * 10**9  # 10:00:00
SECOND = 10**9
NEW, DELETE, EXECUTION = 1, 3, 4

# The worked example: (best bid, its size, best ask, its size) at the start and after each of five events.
EXAMPLE: list[tuple[int, int, int, int]] = [
    (1_000_000, 500, 1_000_100, 300),  # start: bid 100.00 x 500, ask 100.01 x 300
    (1_000_000, 700, 1_000_100, 300),  # 1. a buy order for 200 joins the bid
    (1_000_000, 700, 1_000_200, 400),  # 2. a buyer takes all 300 at the ask, which moves up
    (1_000_000, 700, 1_000_100, 150),  # 3. a sell order for 150 arrives inside the spread
    (999_900, 400, 1_000_100, 150),  # 4. all 700 at the bid are cancelled, the bid falls
    (1_000_000, 100, 1_000_100, 150),  # 5. a buy order for 100 arrives at 100.00
]
EXAMPLE_IMBALANCE = [0, 200, 300, -150, -700, 100]


def columns(states: list[tuple[int, int, int, int]]) -> tuple[np.ndarray, ...]:
    return tuple(np.array(column) for column in zip(*states))


def book_of(states: list[tuple[int, int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(states, columns=["bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1"])


def messages_at(seconds: list[float], numbers: list[int] | None = None) -> pd.DataFrame:
    """A message table with rows at the given seconds after 10:00:00. Only the times matter here."""
    table = pd.DataFrame({"time_ns": [TEN + int(round(second * SECOND)) for second in seconds]})
    table["event"] = NEW
    table["order_id"] = 1 + np.arange(len(seconds))
    table["size"] = 100
    table["price"] = 1_000_000
    table["direction"] = 1
    table["printable"] = 1
    if numbers is not None:
        table["message_index"] = numbers
    return table


@pytest.fixture
def short_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "TICKERS", ("TEST",))
    monkeypatch.setattr(config, "DAYS", ("2019-03-27",))
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "MARKET_OPEN_S", 36_000)  # 10:00:00
    monkeypatch.setattr(config, "MARKET_CLOSE_S", 36_240)  # 10:04:00
    monkeypatch.setattr(config, "SESSION_TRIM_MINUTES", 1)
    return tmp_path


def test_the_worked_example_event_by_event() -> None:
    result = imbalance.event_imbalance(*columns(EXAMPLE))
    assert result.tolist() == EXAMPLE_IMBALANCE
    assert int(result.sum()) == -250


def test_a_single_state_or_none_has_no_imbalance() -> None:
    assert imbalance.event_imbalance(*columns(EXAMPLE[:1])).tolist() == [0]
    empty = np.array([], dtype=np.int64)
    assert imbalance.event_imbalance(empty, empty, empty, empty).tolist() == []


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        # Bid side: size up, size down, price up, price down.
        ((100, 500, 101, 300), (100, 650, 101, 300), 150),
        ((100, 500, 101, 300), (100, 420, 101, 300), -80),
        ((100, 500, 103, 300), (101, 40, 103, 300), 40),
        ((100, 500, 103, 300), (99, 900, 103, 300), -500),
        # Ask side: more offered is supply (negative), less offered is demand (positive).
        ((100, 500, 101, 300), (100, 500, 101, 450), -150),
        ((100, 500, 101, 300), (100, 500, 101, 180), 120),
        ((100, 500, 103, 300), (100, 500, 102, 70), -70),
        ((100, 500, 101, 300), (100, 500, 102, 900), 300),
        # Nothing at the best quotes changed.
        ((100, 500, 101, 300), (100, 500, 101, 300), 0),
        # Both sides at once: the bid rises to 101 x 40 and the ask rises from 102 x 300 to 103 x 60.
        ((100, 500, 102, 300), (101, 40, 103, 60), 340),
    ],
)
def test_each_kind_of_change(before: tuple[int, ...], after: tuple[int, ...], expected: int) -> None:
    states = [before, after]
    assert imbalance.event_imbalance(*columns(states)).tolist() == [0, expected]  # type: ignore[arg-type]


def test_swapping_buyers_and_sellers_turns_the_sign_round() -> None:
    # Mirror the example: what was bid at p becomes ask at -p, and the other way round.
    mirrored = [(-ask, ask_size, -bid, bid_size) for bid, bid_size, ask, ask_size in EXAMPLE]
    assert imbalance.event_imbalance(*columns(mirrored)).tolist() == [-value for value in EXAMPLE_IMBALANCE]


def test_with_prices_unchanged_the_imbalance_adds_up_to_the_change_in_sizes() -> None:
    generator = np.random.default_rng(7)
    bid_size = generator.integers(1, 1_000, 200)
    ask_size = generator.integers(1, 1_000, 200)
    price = np.full(200, 1_000_000)
    result = imbalance.event_imbalance(price, bid_size, price + 100, ask_size)
    assert int(result.sum()) == int((bid_size[-1] - bid_size[0]) - (ask_size[-1] - ask_size[0]))


def test_a_row_without_a_bid_is_refused() -> None:
    book = book_of([(1_000_000, 500, 1_000_100, 300), (EMPTY_BID_PRICE, 0, 1_000_100, 300)])
    with pytest.raises(ValueError, match="1 rows have no bid or no ask"):
        imbalance.imbalance_by_row(book)
    with pytest.raises(ValueError, match="1 rows have no bid or no ask"):
        imbalance.imbalance_by_state(messages_at([1, 2]), book)


def test_without_message_numbers_every_row_is_a_state() -> None:
    messages = messages_at([1, 2, 3, 4, 5, 6])
    assert imbalance.ends_a_message(messages).all()
    assert imbalance.imbalance_by_state(messages, book_of(EXAMPLE)).tolist() == EXAMPLE_IMBALANCE
    assert imbalance.imbalance_by_row(book_of(EXAMPLE)).tolist() == EXAMPLE_IMBALANCE


def test_a_replaced_order_is_judged_by_the_book_after_both_of_its_rows() -> None:
    # The only buy order at the best bid, 500 at 100.00, is replaced by 500 at 100.01 (ask 100.03).
    # Row 1 is the old order leaving (the bid falls to 99.99 x 400), row 2 the new one arriving.
    states = [
        (1_000_000, 500, 1_000_300, 300),
        (999_900, 400, 1_000_300, 300),
        (1_000_100, 500, 1_000_300, 300),
        (1_000_100, 600, 1_000_300, 300),
    ]
    messages = messages_at([1, 2, 2, 3], numbers=[10, 11, 11, 12])
    assert imbalance.ends_a_message(messages).tolist() == [True, False, True, True]
    # Row by row: the bid falls (-500), then rises (+500). The book in between never existed.
    assert imbalance.imbalance_by_row(book_of(states)).tolist() == [0, -500, 500, 100]
    # State by state: the bid rose from 100.00 to 100.01 x 500, so +500, carried by the second row.
    assert imbalance.imbalance_by_state(messages, book_of(states)).tolist() == [0, 0, 500, 100]


def test_a_replacement_at_the_same_price_gives_the_same_total_either_way() -> None:
    # 200 of the 500 at the bid are replaced by 350 at the same price: 500 -> 300 -> 650.
    states = [(1_000_000, 500, 1_000_100, 300), (1_000_000, 300, 1_000_100, 300), (1_000_000, 650, 1_000_100, 300)]
    messages = messages_at([1, 2, 2], numbers=[10, 11, 11])
    assert imbalance.imbalance_by_row(book_of(states)).tolist() == [0, -200, 350]
    assert imbalance.imbalance_by_state(messages, book_of(states)).tolist() == [0, 0, 150]


def test_the_real_session_has_2340_windows_of_ten_seconds() -> None:
    edges = imbalance.window_edges(10)
    assert len(edges) == 2341
    assert (edges[0], edges[1], edges[-1]) == (34_200 * SECOND, 34_210 * SECOND, 57_600 * SECOND)
    assert len(imbalance.window_edges(1)) == 23_401
    assert len(imbalance.window_edges(60)) == 391


@pytest.mark.parametrize("seconds", [0, -10, 7])
def test_a_window_length_that_does_not_fit_the_session_is_refused(seconds: int) -> None:
    with pytest.raises(ValueError, match="not a whole number of windows"):
        imbalance.window_edges(seconds)


def test_windows_of_the_worked_example(short_session: Path) -> None:
    # The example's six states at 10:00:30, 10:01:05, 10:01:59.5, 10:02:00 exactly, 10:02:30 and 10:03:10.
    messages = messages_at([30, 65, 119.5, 120, 150, 190])
    windows = imbalance.window_table(messages, book_of(EXAMPLE), 60)
    assert windows["start_ns"].tolist() == [TEN + 60 * SECOND * minute for minute in range(4)]
    assert windows["in_analysis_window"].tolist() == [False, True, True, False]
    # Minute 1 holds only the first state, which has none before it. Minute 2 holds events 1 and 2.
    # The event stamped exactly 10:02:00 belongs to minute 3, with event 4. Minute 4 holds event 5.
    assert windows["ofi"].tolist() == [0, 200 + 300, -150 - 700, 100]
    assert windows["ofi_by_row"].tolist() == windows["ofi"].tolist()
    assert windows["rows"].tolist() == [1, 2, 2, 1]
    assert windows["rows_that_change_the_best_quotes"].tolist() == [0, 2, 2, 1]
    # Mid price in ticks after each state: 10000.5, 10000.5, 10001, 10000.5, 10000, 10000.5.
    # In force at 10:00 nothing, at 10:01 10000.5, at 10:02 10001 (the event stamped 10:02:00 has
    # not happened as 10:02:00 begins), at 10:03 10000, at 10:04 10000.5.
    assert np.isnan(windows["mid_start_ticks"][0]) and np.isnan(windows["mid_change_ticks"][0])
    assert windows["mid_start_ticks"].tolist()[1:] == [10000.5, 10001.0, 10000.0]
    assert windows["mid_change_ticks"].tolist()[1:] == [0.5, -1.0, 0.5]
    # Depth (bid size + ask size) / 2 after each state: 400, 500, 550, 425, 275, 125.
    # Minute 2: 400 for 5 s, 500 for 54.5 s, 550 for 0.5 s.   Minute 3: 425 for 30 s, 275 for 30 s.
    assert windows["seconds_quoted"].tolist() == [30.0, 60.0, 60.0, 60.0]
    expected = [400, (400 * 5 + 500 * 54.5 + 550 * 0.5) / 60, 350, (275 * 10 + 125 * 50) / 60]
    assert windows["depth_shares"].tolist() == pytest.approx(expected)


def test_window_imbalances_add_up_to_the_whole_and_agree_between_window_lengths(short_session: Path) -> None:
    generator = np.random.default_rng(11)
    count = 400
    seconds = np.sort(generator.uniform(0, 240, count))
    bid = 1_000_000 + 100 * generator.integers(-2, 3, count)
    states = list(zip(bid, generator.integers(1, 900, count), bid + 100 * generator.integers(1, 4, count),
                      generator.integers(1, 900, count)))
    messages, book = messages_at(list(seconds)), book_of(states)
    total = int(imbalance.imbalance_by_row(book).sum())
    tables = {length: imbalance.window_table(messages, book, length) for length in (1, 10, 60)}
    for table in tables.values():
        assert int(table["ofi"].sum()) == total
    # Six windows of ten seconds make one of sixty: imbalances add, and so do price changes.
    assert tables[10]["ofi"].to_numpy().reshape(-1, 6).sum(axis=1).tolist() == tables[60]["ofi"].tolist()
    assert tables[1]["ofi"].to_numpy().reshape(-1, 10).sum(axis=1).tolist() == tables[10]["ofi"].tolist()
    changes = tables[10]["mid_change_ticks"].to_numpy().reshape(-1, 6)[1:].sum(axis=1)
    assert changes.tolist() == tables[60]["mid_change_ticks"].tolist()[1:]
    # Each window's price change is the mid after its last row minus the mid before its first.
    mid = (book["bid_price_1"] + book["ask_price_1"]).to_numpy() / 200
    time_ns = messages["time_ns"].to_numpy()
    for start, end, change in zip(tables[60]["start_ns"][1:], tables[60]["end_ns"][1:],
                                  tables[60]["mid_change_ticks"][1:]):
        before, inside = mid[time_ns < start], mid[time_ns < end]
        assert change == inside[-1] - before[-1]


def test_run_writes_the_window_tables_and_the_summary(short_session: Path) -> None:
    messages = messages_at([30, 65, 119.5, 120, 150, 190], numbers=[1, 2, 3, 4, 5, 6])
    save_tables(messages, book_of(EXAMPLE), "2019-03-27", "TEST")
    summary = imbalance.run()
    assert json.loads(imbalance.summary_path().read_text()) == summary
    assert summary["analysis_window"] == ["10:01:00.000000000", "10:03:00.000000000"]
    report = summary["days"]["2019-03-27"]["TEST"]
    assert report["rows_in_regular_session"] == 6
    assert report["rows_that_do_not_end_a_message"] == 0
    assert report["in_analysis_window"] == {
        "rows": 4,
        "rows_that_change_the_best_quotes": 4,
        "sum_of_imbalance_shares": 200 + 300 - 150 - 700,
        "sum_of_imbalance_by_row_shares": 200 + 300 - 150 - 700,
        "rows_where_the_two_measures_differ": 0,
    }
    minute = report["windows"]["60s"]
    assert minute["windows"] == 2 and minute["windows_with_price_change_known"] == 2
    assert minute["windows_with_no_imbalance"] == 0 and minute["windows_with_no_price_change"] == 0
    assert minute["ofi_mean_shares"] == (500 - 850) / 2
    assert minute["abs_mid_change_mean_ticks"] == 0.75
    assert report["windows"]["10s"]["windows"] == 12 and report["windows"]["1s"]["windows"] == 120
    saved = imbalance.load_windows("2019-03-27", "TEST", 60)
    pd.testing.assert_frame_equal(saved, imbalance.window_table(messages, book_of(EXAMPLE), 60))


def test_main_prints_one_line_for_each_stock(short_session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save_tables(messages_at([30, 65, 119.5, 120, 150, 190]), book_of(EXAMPLE), "2019-03-27", "TEST")
    imbalance.main()
    printed = capsys.readouterr().out
    assert "TEST: 12 windows of 10s" in printed
    assert "the two measures differ in 0" in printed
