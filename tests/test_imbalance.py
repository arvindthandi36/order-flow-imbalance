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
from ofi.book import EMPTY_ASK_PRICE, EMPTY_BID_PRICE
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

# A session with three replaced orders. Each takes two rows with one message number: the old order
# leaving, then the new one arriving. The first row of the session is the opening state:
# bid 100.00 x 500, ask 100.05 x 300. Beside each later row: its imbalance row by row, and state by state.
REPLACED_SECONDS: list[float] = [10, 20, 20, 60, 75, 75, 90, 100, 130, 130, 150, 200, 220]
REPLACED_NUMBERS: list[int] = [1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10]
REPLACED_STATES: list[tuple[int, int, int, int]] = [
    # Minute 1, left out. Message 2 moves the only order at the best bid from 100.00 up to 100.01.
    (1_000_000, 500, 1_000_500, 300),  # 10:00:10  the first state                         0      0
    (999_900, 400, 1_000_500, 300),  # 10:00:20  the 500 leave, the bid falls to 99.99      -500      0
    (1_000_100, 200, 1_000_500, 300),  # 10:00:20  200 arrive at 100.01, the bid rises      +200   +200
    # Minute 2, kept. Message 4 replaces 100 of the 300 at the bid by 250 at the same price.
    (1_000_100, 300, 1_000_500, 300),  # 10:01:00  a buy order for 100 joins the bid        +100   +100
    (1_000_100, 200, 1_000_500, 300),  # 10:01:15  the 100 leave: 300 -> 200                -100      0
    (1_000_100, 450, 1_000_500, 300),  # 10:01:15  250 arrive: 200 -> 450 (300 -> 450)      +250   +150
    (1_000_100, 450, 1_000_500, 300),  # 10:01:30  an order far from the best quotes           0      0
    (1_000_100, 450, 1_000_400, 250),  # 10:01:40  a sell order for 250 arrives at 100.04   -250   -250
    # Minute 3, kept. Message 7 moves the only order at the best ask from 100.04 down to 100.03.
    (1_000_100, 450, 1_000_500, 300),  # 10:02:10  the 250 leave, the ask rises to 100.05   +250      0
    (1_000_100, 450, 1_000_300, 180),  # 10:02:10  180 arrive at 100.03, the ask falls      -180   -180
    (1_000_200, 120, 1_000_300, 180),  # 10:02:30  a buy order for 120 arrives at 100.02    +120   +120
    # Minute 4, left out.
    (1_000_200, 200, 1_000_300, 180),  # 10:03:20  a buy order for 80 joins the bid          +80    +80
    (1_000_200, 120, 1_000_300, 180),  # 10:03:40  and is cancelled                          -80    -80
]
REPLACED_BY_ROW = [0, -500, 200, 100, -100, 250, 0, -250, 250, -180, 120, 80, -80]
REPLACED_BY_STATE = [0, 0, 200, 100, 0, 150, 0, -250, 0, -180, 120, 80, -80]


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


def replaced_orders_session() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The message table and the order book table of the session with three replaced orders."""
    return messages_at(REPLACED_SECONDS, numbers=REPLACED_NUMBERS), book_of(REPLACED_STATES)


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
        "sum_of_absolute_imbalance_shares": 200 + 300 + 150 + 700,
        # Only event 1 (+200) leaves both best prices where they were: event 2 moves the ask up,
        # event 3 moves it down and event 4 moves the bid down.
        "share_of_absolute_imbalance_at_unchanged_prices": 200 / 1350,
        "sum_of_imbalance_by_row_shares": 200 + 300 - 150 - 700,
        "rows_where_the_two_measures_differ": 0,
        "messages_where_the_two_measures_differ": 0,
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


def test_a_row_without_an_ask_is_refused() -> None:
    book = book_of([(1_000_000, 500, 1_000_100, 300), (1_000_000, 500, EMPTY_ASK_PRICE, 0)])
    with pytest.raises(ValueError, match="1 rows have no bid or no ask"):
        imbalance.imbalance_by_row(book)
    with pytest.raises(ValueError, match="1 rows have no bid or no ask"):
        imbalance.imbalance_by_state(messages_at([1, 2]), book)


def test_message_totals_add_up_the_rows_of_each_message() -> None:
    # Five rows in three messages: one row, two rows, two rows.
    messages = messages_at([1, 2, 2, 3, 3], numbers=[10, 11, 11, 12, 12])
    values = np.array([1, 20, 300, 4_000, 50_000])
    assert imbalance.message_totals(messages, values).tolist() == [1, 20 + 300, 4_000 + 50_000]
    # A last message of one row, after one of two rows.
    assert imbalance.message_totals(messages_at([1, 1, 2], numbers=[7, 7, 8]), np.array([5, -2, 9])).tolist() == [3, 9]
    # Without message numbers every row is a message of its own.
    assert imbalance.message_totals(messages_at([1, 2, 2]), np.array([5, -2, 9])).tolist() == [5, -2, 9]


def test_message_totals_of_an_empty_table_are_empty() -> None:
    empty = np.array([], dtype=np.int64)
    assert imbalance.message_totals(messages_at([], numbers=[]), empty).tolist() == []
    assert imbalance.message_totals(messages_at([]), empty).tolist() == []


def test_message_totals_of_the_session_with_replaced_orders() -> None:
    messages, book = replaced_orders_session()
    assert imbalance.imbalance_by_row(book).tolist() == REPLACED_BY_ROW
    assert imbalance.imbalance_by_state(messages, book).tolist() == REPLACED_BY_STATE
    # Messages 2, 4 and 7 have two rows. Row by row: -500 + 200, -100 + 250 and 250 - 180.
    by_row = imbalance.message_totals(messages, np.array(REPLACED_BY_ROW))
    assert by_row.tolist() == [0, -300, 100, 150, 0, -250, 70, 120, 80, -80]
    # State by state the last row carries the whole message. Message 4, at an unchanged price, has
    # the same total either way (150). Messages 2 and 7, which move the best price, do not.
    by_state = imbalance.message_totals(messages, np.array(REPLACED_BY_STATE))
    assert by_state.tolist() == [0, 200, 100, 150, 0, -250, -180, 120, 80, -80]


def test_windows_of_a_session_with_replaced_orders(short_session: Path) -> None:
    messages, book = replaced_orders_session()
    minutes = imbalance.window_table(messages, book, 60)
    assert minutes["in_analysis_window"].tolist() == [False, True, True, False]
    # State by state: minute 1 has +200, minute 2 has 100 + 150 + 0 - 250 = 0,
    # minute 3 has -180 + 120 = -60, minute 4 has 80 - 80 = 0.
    assert minutes["ofi"].tolist() == [200, 0, -60, 0]
    # Row by row: minute 1 has -500 + 200 = -300, minute 2 has 100 - 100 + 250 + 0 - 250 = 0,
    # minute 3 has 250 - 180 + 120 = 190, minute 4 has 80 - 80 = 0.
    assert minutes["ofi_by_row"].tolist() == [-300, 0, 190, 0]
    # Every row counts, the first row of a replaced order included.
    assert minutes["rows"].tolist() == [3, 5, 3, 2]
    # Rows whose value state by state is not 0. Minute 2: the rows at 10:01:00 and 10:01:40 and the
    # second row of message 4 (not its first row, and not the row at 10:01:30, which changes nothing).
    assert minutes["rows_that_change_the_best_quotes"].tolist() == [1, 3, 2, 2]
    # Mid price in ticks in force at 10:01 10003 (100.01 and 100.05), at 10:02 10002.5 (100.01 and
    # 100.04), at 10:03 and at 10:04 10002.5 (100.02 and 100.03).
    assert np.isnan(minutes["mid_change_ticks"][0])
    assert minutes["mid_change_ticks"].tolist()[1:] == [-0.5, 0.0, 0.0]

    # Windows of ten seconds, the twelve of the hours kept (10:01:00 to 10:03:00). The two rows of a
    # replaced order share a window. Only the window of message 7 (10:02:10) differs: -180 against 250 - 180.
    tens = imbalance.window_table(messages, book, 10)[6:18]
    assert tens["ofi"].tolist() == [100, 150, 0, 0, -250, 0, 0, -180, 0, 120, 0, 0]
    assert tens["ofi_by_row"].tolist() == [100, 150, 0, 0, -250, 0, 0, 70, 0, 120, 0, 0]
    assert tens["rows"].tolist() == [1, 2, 0, 1, 1, 0, 0, 2, 0, 1, 0, 0]
    assert tens["rows_that_change_the_best_quotes"].tolist() == [1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0]


def test_the_summary_counts_replaced_orders_by_row_and_by_message(short_session: Path) -> None:
    messages, book = replaced_orders_session()
    save_tables(messages, book, "2019-03-27", "TEST")
    report = imbalance.run()["days"]["2019-03-27"]["TEST"]
    assert report["rows_in_regular_session"] == 13
    # The first rows of messages 2, 4 and 7.
    assert report["rows_that_do_not_end_a_message"] == 3
    # The hours kept hold the eight rows from 10:01:00 to 10:02:30.
    assert report["in_analysis_window"] == {
        "rows": 8,
        # State by state: +100, +150, -250, -180 and +120 are not 0.
        "rows_that_change_the_best_quotes": 5,
        "sum_of_imbalance_shares": 100 + 0 + 150 + 0 - 250 + 0 - 180 + 120,  # -60
        "sum_of_absolute_imbalance_shares": 100 + 150 + 250 + 180 + 120,  # 800
        # Messages 3 (+100) and 4 (+150) change sizes at prices that stay where they were. Message 6
        # (-250) and message 7 (-180) move the best ask, and message 8 (+120) the best bid.
        "share_of_absolute_imbalance_at_unchanged_prices": (100 + 150) / 800,  # 0.3125
        "sum_of_imbalance_by_row_shares": 100 - 100 + 250 + 0 - 250 + 250 - 180 + 120,  # 190
        # Both rows of message 4 (-100 against 0, +250 against +150) and the first row of message 7
        # (+250 against 0). Its second row has -180 either way.
        "rows_where_the_two_measures_differ": 3,
        # Message 7 (70 against -180). Message 4 has 150 either way. Message 2 (-300 against 200)
        # is stamped 10:00:20, outside the hours kept.
        "messages_where_the_two_measures_differ": 1,
    }
    for seconds in (60, 10):
        saved = imbalance.load_windows("2019-03-27", "TEST", seconds)
        pd.testing.assert_frame_equal(saved, imbalance.window_table(messages, book, seconds))


def test_the_description_covers_only_the_windows_of_the_hours_kept(short_session: Path) -> None:
    # In the session with replaced orders the minutes left out (1 and 4) differ from the minutes
    # kept (2 and 3) in everything described:
    #                         minute 1   minute 2   minute 3   minute 4
    #   ofi                      200         0        -60         0
    #   ofi row by row          -300         0        190         0
    #   price change, ticks   not known    -0.5        0          0
    #   depth, shares            280      347.92     238.33     163.33
    messages, book = replaced_orders_session()
    save_tables(messages, book, "2019-03-27", "TEST")
    described = imbalance.run()["days"]["2019-03-27"]["TEST"]["windows"]
    # Depth (bid size + ask size) / 2. Minute 2: 300 for 15 s, 375 for 25 s, 350 for 20 s, so 20875 / 60.
    # Minute 3: 350 for 10 s, 315 for 20 s, 150 for 30 s, so 14300 / 60.
    assert described["60s"] == {
        "windows": 2,
        "windows_with_price_change_known": 2,
        "windows_with_no_imbalance": 1,  # minute 2
        "windows_with_no_price_change": 1,  # minute 3
        "windows_where_the_two_measures_differ": 1,  # minute 3
        "ofi_mean_shares": (0 - 60) / 2,
        # Sample standard deviation of 0 and -60: the mean is -30, so sqrt((30**2 + 30**2) / (2 - 1)).
        "ofi_standard_deviation_shares": pytest.approx(1800**0.5),
        "abs_mid_change_mean_ticks": (0.5 + 0) / 2,
        "depth_mean_shares": pytest.approx((20875 / 60 + 14300 / 60) / 2),  # 293.125
    }
    # The twelve windows of ten seconds kept have 100, 150, -250, -180, 120 and seven times 0.
    # Sum -60, mean -5. Sum of squares 10000 + 22500 + 62500 + 32400 + 14400 = 141800, so the sum of
    # squared distances from the mean is 141800 - 12 * 5**2 = 141500, over 12 - 1.
    # The price changes in three of them: -0.5 at 10:01:40, -0.5 at 10:02:10 and +0.5 at 10:02:30.
    # Depth: 300, (300 + 375) / 2, 375, 375, 350, 350, 350, 315, 315, 150, 150, 150, which add up to 3517.5.
    assert described["10s"] == {
        "windows": 12,
        "windows_with_price_change_known": 12,
        "windows_with_no_imbalance": 7,
        "windows_with_no_price_change": 9,
        "windows_where_the_two_measures_differ": 1,
        "ofi_mean_shares": -60 / 12,
        "ofi_standard_deviation_shares": pytest.approx((141500 / 11) ** 0.5),  # 113.42
        "abs_mid_change_mean_ticks": 1.5 / 12,
        "depth_mean_shares": pytest.approx(3517.5 / 12),  # 293.125
    }
    assert imbalance.describe_windows(imbalance.window_table(messages, book, 60)) == described["60s"]


def test_a_window_table_has_its_own_file_for_each_day_stock_and_length(short_session: Path) -> None:
    folder = config.PROCESSED_DIR
    assert imbalance.windows_path("2019-03-27", "AAPL", 10) == folder / "2019-03-27" / "windows" / "AAPL_10s.parquet"
    assert imbalance.windows_path("2012-06-21", "AAPL", 10) == folder / "2012-06-21" / "windows" / "AAPL_10s.parquet"
    assert imbalance.windows_path("2019-03-27", "MSFT", 10) == folder / "2019-03-27" / "windows" / "MSFT_10s.parquet"
    assert imbalance.windows_path("2019-03-27", "AAPL", 60) == folder / "2019-03-27" / "windows" / "AAPL_60s.parquet"
    assert imbalance.windows_path("2012-06-21", "MSFT", 1) == folder / "2012-06-21" / "windows" / "MSFT_1s.parquet"


def test_run_writes_a_table_for_each_day_stock_and_window_length(
    short_session: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days, tickers = ("2019-03-27", "2012-06-21"), ("ONE", "TWO")
    monkeypatch.setattr(config, "DAYS", days)
    monkeypatch.setattr(config, "TICKERS", tickers)
    # The worked example four times over, with 0, 100, 200 and 300 more shares at the bid, so that
    # no two of the four sessions give the same table.
    messages = messages_at([30, 65, 119.5, 120, 150, 190])
    books: dict[tuple[str, str], pd.DataFrame] = {}
    for position, (day, ticker) in enumerate([(day, ticker) for day in days for ticker in tickers]):
        more = 100 * position
        books[day, ticker] = book_of([(bid, size + more, ask, ask_size) for bid, size, ask, ask_size in EXAMPLE])
        save_tables(messages, books[day, ticker], day, ticker)
    summary = imbalance.run()
    assert {day: list(stocks) for day, stocks in summary["days"].items()} == {day: list(tickers) for day in days}
    for seconds in (10, 1, 60):
        for position, ((day, ticker), book) in enumerate(books.items()):
            saved = imbalance.load_windows(day, ticker, seconds)
            assert len(saved) == 240 // seconds
            # The first depth known is that of the first state: (500 + 300) / 2, and 50 more for each 100 at the bid.
            assert saved["depth_shares"].dropna().iloc[0] == 400 + 50 * position
            pd.testing.assert_frame_equal(saved, imbalance.window_table(messages, book, seconds))


def test_a_row_at_the_start_of_the_hours_kept_is_inside_and_one_at_the_end_is_not(short_session: Path) -> None:
    # The hours kept are [10:01:00, 10:03:00). A replaced order has its first row just before
    # 10:01:00 and its second exactly at 10:01:00. Another row is stamped exactly 10:03:00.
    states = [
        (1_000_000, 500, 1_000_500, 300),  # 10:00:30    the first state
        (999_900, 400, 1_000_500, 300),  # 10:00:59.5  the 500 at 100.00 leave: -500 row by row
        (1_000_100, 200, 1_000_500, 300),  # 10:01:00    200 arrive at 100.01: +200 either way
        (1_000_100, 260, 1_000_500, 300),  # 10:03:00    a buy order for 60 joins the bid: +60
    ]
    messages = messages_at([30, 59.5, 60, 180], numbers=[1, 2, 2, 3])
    save_tables(messages, book_of(states), "2019-03-27", "TEST")
    report = imbalance.run()["days"]["2019-03-27"]["TEST"]
    assert report["rows_in_regular_session"] == 4
    assert report["in_analysis_window"] == {
        "rows": 1,  # the row at 10:01:00 only
        "rows_that_change_the_best_quotes": 1,
        "sum_of_imbalance_shares": 200,
        "sum_of_absolute_imbalance_shares": 200,
        # The one message kept moves the best bid from 100.00 (after message 1) to 100.01.
        "share_of_absolute_imbalance_at_unchanged_prices": 0.0,
        "sum_of_imbalance_by_row_shares": 200,
        "rows_where_the_two_measures_differ": 0,
        # The replaced order has -500 + 200 row by row and +200 state by state. It is counted by
        # its last row, at 10:01:00, although its first row lies outside.
        "messages_where_the_two_measures_differ": 1,
    }
    minutes = imbalance.load_windows("2019-03-27", "TEST", 60)
    assert minutes["in_analysis_window"].tolist() == [False, True, True, False]
    assert minutes["ofi"].tolist() == [0, 200, 0, 60]
    assert minutes["ofi_by_row"].tolist() == [-500, 200, 0, 60]
    assert report["windows"]["60s"]["ofi_mean_shares"] == (200 + 0) / 2


def test_rows_outside_the_regular_session_are_left_out(short_session: Path) -> None:
    # The session is [10:00:00, 10:04:00). Prices never move; only the size at the bid changes.
    states = [
        (1_000_000, 500, 1_000_500, 300),  # 09:59:30  before the open
        (1_000_000, 600, 1_000_500, 300),  # 10:00:00  exactly at the open: the first state of the session
        (1_000_000, 650, 1_000_500, 300),  # 10:01:30  +50
        (1_000_000, 700, 1_000_500, 300),  # 10:04:00  exactly at the close: outside
        (1_000_000, 900, 1_000_500, 300),  # 10:04:10  after the close
    ]
    messages = messages_at([-30, 0, 90, 240, 250], numbers=[1, 2, 3, 4, 5])
    save_tables(messages, book_of(states), "2019-03-27", "TEST")
    report = imbalance.run()["days"]["2019-03-27"]["TEST"]
    assert report["rows_in_regular_session"] == 2
    assert report["in_analysis_window"]["rows"] == 1
    assert report["in_analysis_window"]["sum_of_imbalance_shares"] == 50
    minutes = imbalance.load_windows("2019-03-27", "TEST", 60)
    # The row at 10:00:00 has no state before it in the session, so it adds nothing (not 600 - 500),
    # and no mid price is known as the first minute begins, although a row was stamped before it.
    assert minutes["ofi"].tolist() == [0, 50, 0, 0]
    assert minutes["rows"].tolist() == [1, 1, 0, 0]
    assert np.isnan(minutes["mid_start_ticks"][0]) and np.isnan(minutes["mid_change_ticks"][0])
    assert minutes["mid_change_ticks"].tolist()[1:] == [0.0, 0.0, 0.0]
    assert minutes["seconds_quoted"].tolist() == [60.0, 60.0, 60.0, 60.0]
    # Depth: (600 + 300) / 2 from the open until 10:01:30, then (650 + 300) / 2 to the end of the session.
    assert minutes["depth_shares"].tolist() == [450.0, (450 + 475) / 2, 475.0, 475.0]


def test_the_line_main_prints_for_a_stock(short_session: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save_tables(*replaced_orders_session(), "2019-03-27", "TEST")
    imbalance.main()
    # Of the twelve windows of ten seconds kept, the price does not change in 9, while the imbalance
    # is 0 in 7. Their standard deviation is sqrt(141500 / 11) = 113.42; that of the two windows of
    # sixty seconds is 42.43 (test_the_description_covers_only_the_windows_of_the_hours_kept has the sums).
    assert capsys.readouterr().out.splitlines() == [
        "2019-03-27",
        "  TEST: 12 windows of 10s, imbalance standard deviation 113 shares, "
        "no price change in 9, the two measures differ in 1",
        f"written to {imbalance.summary_path()}",
    ]


def test_a_size_change_at_an_unchanged_price_does_not_move_a_best_price() -> None:
    # 500 -> 700 at the bid, then 300 -> 120 at the ask. Neither price moves.
    states = [(1_000_000, 500, 1_000_100, 300), (1_000_000, 700, 1_000_100, 300), (1_000_000, 700, 1_000_100, 120)]
    assert imbalance.moves_a_best_price(messages_at([1, 2, 3]), book_of(states)).tolist() == [False, False, False]


def test_a_change_of_the_best_bid_price_moves_a_best_price() -> None:
    # The bid rises from 100.00 to 100.01 with the same size, then falls back. The ask stays.
    states = [(1_000_000, 500, 1_000_300, 300), (1_000_100, 500, 1_000_300, 300), (1_000_000, 500, 1_000_300, 300)]
    assert imbalance.moves_a_best_price(messages_at([1, 2, 3]), book_of(states)).tolist() == [False, True, True]


def test_a_change_of_the_best_ask_price_moves_a_best_price() -> None:
    # The ask falls from 100.03 to 100.02 with the same size, then rises back. The bid stays.
    states = [(1_000_000, 500, 1_000_300, 300), (1_000_000, 500, 1_000_200, 300), (1_000_000, 500, 1_000_300, 300)]
    assert imbalance.moves_a_best_price(messages_at([1, 2, 3]), book_of(states)).tolist() == [False, True, True]


def test_the_first_row_moves_no_best_price_for_it_has_no_book_before_it() -> None:
    assert imbalance.moves_a_best_price(messages_at([1]), book_of(EXAMPLE[:1])).tolist() == [False]
    assert imbalance.moves_a_best_price(messages_at([]), book_of([])).tolist() == []
    # The worked example: event 1 changes a size, events 2 to 5 each move the ask or the bid.
    moved = imbalance.moves_a_best_price(messages_at([1, 2, 3, 4, 5, 6]), book_of(EXAMPLE))
    assert moved.tolist() == [False, False, True, True, True, True]


def test_a_replaced_order_moves_a_best_price_only_if_the_book_after_both_rows_has_another() -> None:
    # The only order at the best bid, 500 at 100.00, is replaced by 350 at the same price: its first
    # row takes the bid down to 99.99, its second puts it back at 100.00. Then the ask falls.
    states = [
        (1_000_000, 500, 1_000_300, 300),
        (999_900, 400, 1_000_300, 300),
        (1_000_000, 350, 1_000_300, 300),
        (1_000_000, 350, 1_000_200, 80),
    ]
    messages = messages_at([1, 2, 2, 3], numbers=[10, 11, 11, 12])
    # After message 11 the bid is at 100.00, as after message 10: no best price is another.
    assert imbalance.moves_a_best_price(messages, book_of(states)).tolist() == [False, False, False, True]
    # Taken row by row (no message numbers) both rows of the replacement would count as moving the bid.
    rows = imbalance.moves_a_best_price(messages_at([1, 2, 2, 3]), book_of(states))
    assert rows.tolist() == [False, True, True, True]


def test_the_first_row_of_a_replaced_order_never_counts_as_moving_a_best_price() -> None:
    # 500 at 100.00 is replaced by 200 at 100.01: the bid is 99.99 half-way and 100.01 after.
    states = [(1_000_000, 500, 1_000_500, 300), (999_900, 400, 1_000_500, 300), (1_000_100, 200, 1_000_500, 300)]
    messages = messages_at([1, 2, 2], numbers=[10, 11, 11])
    assert imbalance.moves_a_best_price(messages, book_of(states)).tolist() == [False, False, True]
    # The session with three replaced orders: messages 2, 6, 7 and 8 move a best price.
    moved = imbalance.moves_a_best_price(*replaced_orders_session())
    assert np.flatnonzero(moved).tolist() == [2, 7, 9, 10]


def test_the_share_at_unchanged_prices_is_not_given_when_nothing_in_the_hours_kept_has_imbalance(
    short_session: Path,
) -> None:
    # The hours kept are [10:01:00, 10:03:00). The one row inside them is an order far from the
    # best quotes, which changes nothing; the size at the bid changes only in the last minute.
    states = [
        (1_000_000, 500, 1_000_500, 300),  # 10:00:30  the first state
        (1_000_000, 500, 1_000_500, 300),  # 10:01:30  nothing at the best quotes changes: 0
        (1_000_000, 560, 1_000_500, 300),  # 10:03:10  +60, outside the hours kept
    ]
    save_tables(messages_at([30, 90, 190], numbers=[1, 2, 3]), book_of(states), "2019-03-27", "TEST")
    kept = imbalance.run()["days"]["2019-03-27"]["TEST"]["in_analysis_window"]
    assert kept["rows"] == 1 and kept["rows_that_change_the_best_quotes"] == 0
    assert kept["sum_of_absolute_imbalance_shares"] == 0
    assert kept["share_of_absolute_imbalance_at_unchanged_prices"] is None  # 0 / 0 is not a share
    assert json.loads(imbalance.summary_path().read_text())["days"]["2019-03-27"]["TEST"]["in_analysis_window"] == kept
