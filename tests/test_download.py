"""Tests for the downloader (no network: the byte source is faked)."""

from __future__ import annotations

import hashlib
import http.client
from collections.abc import Iterator
from pathlib import Path

import pytest

from ofi.download import download, download_range, file_digests, part_ranges

PAYLOAD = bytes(range(256)) * 40  # 10,240 bytes of known content


def serve_payload(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
    """A fake server: yields the requested slice of PAYLOAD."""
    yield PAYLOAD[first_byte:end_byte]


def test_file_digests_match_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(PAYLOAD)
    assert file_digests(path) == {
        "md5": hashlib.md5(PAYLOAD).hexdigest(),
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
    }


def test_part_ranges_hand_example() -> None:
    assert part_ranges(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert part_ranges(8, 4) == [(0, 4), (4, 8)]  # exact multiple: no empty last part
    assert part_ranges(3, 4) == [(0, 3)]  # smaller than one part


def test_part_ranges_cover_every_byte_exactly_once() -> None:
    ranges = part_ranges(len(PAYLOAD), 1000)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == len(PAYLOAD)
    for (_, end_of_this), (start_of_next, _) in zip(ranges, ranges[1:]):
        assert end_of_this == start_of_next  # no gap and no overlap


def test_download_range_fetches_exactly_its_range(tmp_path: Path) -> None:
    dest = tmp_path / "part.bin"
    download_range("https://example.invalid/file", dest, 1000, 4000, chunks=serve_payload)
    assert dest.read_bytes() == PAYLOAD[1000:4000]


@pytest.mark.parametrize(
    "failure",
    [OSError("connection reset"), http.client.IncompleteRead(b"partial body")],
)
def test_download_range_resumes_after_a_dropped_connection(
    tmp_path: Path, failure: Exception
) -> None:
    requests_seen: list[tuple[int, int]] = []

    def flaky(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        requests_seen.append((first_byte, end_byte))
        if len(requests_seen) == 1:
            yield PAYLOAD[first_byte : first_byte + 300]  # 300 bytes arrive, then it fails
            raise failure
        yield PAYLOAD[first_byte:end_byte]

    dest = tmp_path / "part.bin"
    download_range(
        "https://example.invalid/file", dest, 1000, 4000, chunks=flaky, retry_wait_s=0.0
    )

    # The retry asked only for the bytes still missing: 1000 + 300 = 1300 onwards.
    assert requests_seen == [(1000, 4000), (1300, 4000)]
    assert dest.read_bytes() == PAYLOAD[1000:4000]


def test_download_range_gives_up_after_the_attempt_limit(tmp_path: Path) -> None:
    def always_fails(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        raise OSError("network unreachable")
        yield b""  # unreachable, but makes this function a generator

    with pytest.raises(RuntimeError):
        download_range(
            "https://example.invalid/file",
            tmp_path / "part.bin",
            0,
            100,
            chunks=always_fails,
            max_attempts=3,
            retry_wait_s=0.0,
        )


def test_download_range_skips_a_part_that_is_already_complete(tmp_path: Path) -> None:
    def no_requests(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        raise AssertionError("nothing should be requested for a complete part")

    dest = tmp_path / "part.bin"
    dest.write_bytes(PAYLOAD[:500])
    download_range("https://example.invalid/file", dest, 0, 500, chunks=no_requests)
    assert dest.read_bytes() == PAYLOAD[:500]


def test_download_range_refuses_a_part_larger_than_its_range(tmp_path: Path) -> None:
    dest = tmp_path / "part.bin"
    dest.write_bytes(PAYLOAD[:501])
    with pytest.raises(RuntimeError):
        download_range("https://example.invalid/file", dest, 0, 500, chunks=serve_payload)


def test_download_joins_the_parts_in_order_and_removes_them(tmp_path: Path) -> None:
    dest = tmp_path / "data" / "file.bin"
    download(
        "https://example.invalid/file",
        dest,
        len(PAYLOAD),
        chunks=serve_payload,
        part_bytes=1000,  # 10,240 bytes -> 11 parts, the last one 240 bytes
        connections=4,
    )
    assert dest.read_bytes() == PAYLOAD
    assert sorted(path.name for path in dest.parent.iterdir()) == ["file.bin"]


def test_download_reuses_parts_left_by_an_interrupted_run(tmp_path: Path) -> None:
    requests_seen: list[tuple[int, int]] = []

    def recording(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        requests_seen.append((first_byte, end_byte))
        yield PAYLOAD[first_byte:end_byte]

    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part000").write_bytes(PAYLOAD[:5000])  # complete first part
    (tmp_path / "file.bin.part001").write_bytes(PAYLOAD[5000:5100])  # 100 bytes of the second

    download(
        "https://example.invalid/file",
        dest,
        len(PAYLOAD),
        chunks=recording,
        part_bytes=5000,
        connections=2,
    )

    assert dest.read_bytes() == PAYLOAD
    # Part 0 was complete, part 1 resumed at byte 5100, part 2 was fetched whole.
    assert sorted(requests_seen) == [(5100, 10000), (10000, 10240)]


def test_download_raises_when_a_part_fails(tmp_path: Path) -> None:
    def refuses_ranges(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        raise RuntimeError("server ignored the range request (HTTP 200)")
        yield b""  # unreachable, but makes this function a generator

    dest = tmp_path / "file.bin"
    with pytest.raises(RuntimeError):
        download(
            "https://example.invalid/file",
            dest,
            len(PAYLOAD),
            chunks=refuses_ranges,
            part_bytes=5000,
            connections=2,
        )
    assert not dest.exists()  # no final file unless every part arrived
