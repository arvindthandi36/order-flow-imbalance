"""Helpers that build ITCH messages for the tests.

Each function returns one message as bytes, packed with the layouts in
`ofi.itch`. Prices are in 1/10,000 dollar and times in nanoseconds after
midnight, exactly as in a real file.
"""

from __future__ import annotations

from ofi import itch


def _header(kind: bytes, locate: int, time_ns: int) -> tuple[bytes, int, int, bytes]:
    return kind, locate, 0, time_ns.to_bytes(6, "big")


def _stock(ticker: str) -> bytes:
    return ticker.encode("ascii").ljust(8)


def system_event(time_ns: int, code: bytes) -> bytes:
    return itch.LAYOUTS[itch.SYSTEM_EVENT].pack(*_header(itch.SYSTEM_EVENT, 0, time_ns), code)


def directory(time_ns: int, ticker: str, locate: int) -> bytes:
    return itch.LAYOUTS[itch.STOCK_DIRECTORY].pack(
        *_header(itch.STOCK_DIRECTORY, locate, time_ns),
        _stock(ticker), b"Q", b"N", 100, b"N", b"C", b"Z ", b"P", b"N", b"N", b"1", b"N", 0, b"N",
    )  # fmt: skip


def trading_action(time_ns: int, ticker: str, state: bytes, locate: int = 1) -> bytes:
    return itch.LAYOUTS[itch.TRADING_ACTION].pack(
        *_header(itch.TRADING_ACTION, locate, time_ns), _stock(ticker), state, b" ", b"    "
    )


def add(
    time_ns: int,
    reference: int,
    side: bytes,
    shares: int,
    price: int,
    ticker: str = "TEST",
    locate: int = 1,
    mpid: bytes | None = None,
) -> bytes:
    if mpid is None:
        return itch.LAYOUTS[itch.ADD_ORDER].pack(
            *_header(itch.ADD_ORDER, locate, time_ns), reference, side, shares, _stock(ticker), price
        )
    return itch.LAYOUTS[itch.ADD_ORDER_MPID].pack(
        *_header(itch.ADD_ORDER_MPID, locate, time_ns),
        reference, side, shares, _stock(ticker), price, mpid,
    )  # fmt: skip


def executed(time_ns: int, reference: int, shares: int, locate: int = 1) -> bytes:
    return itch.LAYOUTS[itch.ORDER_EXECUTED].pack(
        *_header(itch.ORDER_EXECUTED, locate, time_ns), reference, shares, 0
    )


def executed_with_price(
    time_ns: int, reference: int, shares: int, price: int, printable: bytes = b"Y", locate: int = 1
) -> bytes:
    return itch.LAYOUTS[itch.ORDER_EXECUTED_WITH_PRICE].pack(
        *_header(itch.ORDER_EXECUTED_WITH_PRICE, locate, time_ns), reference, shares, 0, printable, price
    )


def cancel(time_ns: int, reference: int, shares: int, locate: int = 1) -> bytes:
    return itch.LAYOUTS[itch.ORDER_CANCEL].pack(
        *_header(itch.ORDER_CANCEL, locate, time_ns), reference, shares
    )


def delete(time_ns: int, reference: int, locate: int = 1) -> bytes:
    return itch.LAYOUTS[itch.ORDER_DELETE].pack(*_header(itch.ORDER_DELETE, locate, time_ns), reference)


def replace(
    time_ns: int, old_reference: int, new_reference: int, shares: int, price: int, locate: int = 1
) -> bytes:
    return itch.LAYOUTS[itch.ORDER_REPLACE].pack(
        *_header(itch.ORDER_REPLACE, locate, time_ns), old_reference, new_reference, shares, price
    )


def trade(
    time_ns: int, side: bytes, shares: int, price: int, ticker: str = "TEST", locate: int = 1
) -> bytes:
    return itch.LAYOUTS[itch.TRADE].pack(
        *_header(itch.TRADE, locate, time_ns), 0, side, shares, _stock(ticker), price, 0
    )


def cross(
    time_ns: int, shares: int, price: int, cross_type: bytes, ticker: str = "TEST", locate: int = 1
) -> bytes:
    return itch.LAYOUTS[itch.CROSS_TRADE].pack(
        *_header(itch.CROSS_TRADE, locate, time_ns), shares, _stock(ticker), price, 0, cross_type
    )


def imbalance(time_ns: int, cross_type: bytes, ticker: str = "TEST", locate: int = 1) -> bytes:
    """An auction-imbalance message with nothing to match: no shares, no prices."""
    return itch.LAYOUTS[itch.IMBALANCE].pack(
        *_header(itch.IMBALANCE, locate, time_ns), 0, 0, b"N", _stock(ticker), 0, 0, 0, cross_type, b" "
    )


def other(kind: bytes, locate: int = 1) -> bytes:
    """A message of a type the project does not decode, of the right length."""
    length = itch.MESSAGE_LENGTHS[kind]
    return kind + locate.to_bytes(2, "big") + bytes(length - 3)
