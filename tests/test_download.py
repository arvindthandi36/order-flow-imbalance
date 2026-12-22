"""Tests for the downloader (no network: the byte source is faked)."""

from __future__ import annotations

import hashlib
import http.client
from collections.abc import Iterator
from pathlib import Path

import pytest

from ofi import config
from ofi import download as downloader
from ofi.download import (
    download,
    download_range,
    fetch_itch_file,
    fetch_small_file,
    file_digests,
    part_ranges,
    read_manifest,
    record_in_manifest,
)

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


# --- The manifest: what was downloaded, from where, when, and its fingerprint ---


def test_record_in_manifest_keeps_the_other_entries(tmp_path: Path) -> None:
    manifest = tmp_path / "data" / "manifest.json"
    assert read_manifest(manifest) == {"files": {}}  # no file yet: an empty manifest
    record_in_manifest(manifest, "first", {"bytes": 1})
    record_in_manifest(manifest, "second", {"bytes": 2})
    record_in_manifest(manifest, "first", {"bytes": 3})  # the same name again replaces its entry
    assert read_manifest(manifest) == {"files": {"first": {"bytes": 3}, "second": {"bytes": 2}}}


class FakeResponse:
    """Stands in for an open HTTP response: usable in a `with` block, has read()."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *details: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_fetch_small_file_downloads_once_and_records_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    urls_opened: list[str] = []

    def fake_open(url: str) -> FakeResponse:
        urls_opened.append(url)
        return FakeResponse(b"<html>meeting dates</html>")

    monkeypatch.setattr(downloader, "_open", fake_open)
    dest, manifest = tmp_path / "pages" / "fed.html", tmp_path / "manifest.json"

    first = fetch_small_file("https://example.invalid/fed", dest, manifest, "calendar/fed.html")
    second = fetch_small_file("https://example.invalid/fed", dest, manifest, "calendar/fed.html")

    assert first == second == dest.read_bytes() == b"<html>meeting dates</html>"
    assert urls_opened == ["https://example.invalid/fed"]  # the second call used the copy on disk
    entry = read_manifest(manifest)["files"]["calendar/fed.html"]
    assert entry["source_url"] == "https://example.invalid/fed"
    assert entry["bytes"] == 26
    assert entry["sha256"] == hashlib.sha256(b"<html>meeting dates</html>").hexdigest()
    assert entry["downloaded_at_utc"].endswith("+00:00")  # a time in UTC


def test_fetch_small_file_does_not_trust_a_copy_that_was_never_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(downloader, "_open", lambda url: FakeResponse(b"from the server"))
    dest, manifest = tmp_path / "page.html", tmp_path / "manifest.json"
    dest.write_bytes(b"put here by hand")
    assert fetch_small_file("https://example.invalid/page", dest, manifest, "page") == b"from the server"
    assert read_manifest(manifest)["files"]["page"]["bytes"] == 15


def test_fetch_small_file_refuses_a_copy_that_changed_after_it_was_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(downloader, "_open", lambda url: FakeResponse(b"original"))
    dest, manifest = tmp_path / "page.html", tmp_path / "manifest.json"
    fetch_small_file("https://example.invalid/page", dest, manifest, "page")
    dest.write_bytes(b"edited by hand")
    with pytest.raises(RuntimeError, match="does not match"):
        fetch_small_file("https://example.invalid/page", dest, manifest, "page")


@pytest.fixture
def fake_nasdaq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Point the downloader at a temporary folder and a fake server that holds PAYLOAD."""
    calls = {"size_requests": 0, "downloads": 0}

    def fake_info(url: str) -> tuple[int, str]:
        calls["size_requests"] += 1
        return len(PAYLOAD), "Thu, 28 Mar 2019 18:26:55 GMT"

    def fake_download(url: str, dest: Path, total_bytes: int) -> None:
        calls["downloads"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(PAYLOAD)

    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(downloader, "remote_file_info", fake_info)
    monkeypatch.setattr(downloader, "download", fake_download)
    return calls


def test_fetch_itch_file_downloads_and_records_the_first_time(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    assert path == config.RAW_DIR / config.ITCH_FILENAME
    assert path.read_bytes() == PAYLOAD
    assert fake_nasdaq == {"size_requests": 1, "downloads": 1}
    entry = read_manifest(config.MANIFEST_PATH)["files"][config.ITCH_FILENAME]
    assert entry["source_url"] == config.ITCH_URL
    assert entry["trade_date"] == config.TRADE_DATE.isoformat()
    assert entry["bytes"] == len(PAYLOAD)
    assert entry["md5"] == hashlib.md5(PAYLOAD).hexdigest()
    assert entry["sha256"] == hashlib.sha256(PAYLOAD).hexdigest()
    assert entry["server_last_modified"] == "Thu, 28 Mar 2019 18:26:55 GMT"


def test_fetch_itch_file_needs_no_network_the_second_time(fake_nasdaq: dict[str, int]) -> None:
    fetch_itch_file()
    before = read_manifest(config.MANIFEST_PATH)
    assert fetch_itch_file() == config.RAW_DIR / config.ITCH_FILENAME
    assert fake_nasdaq == {"size_requests": 1, "downloads": 1}  # nothing new was requested
    assert read_manifest(config.MANIFEST_PATH) == before  # and the record was not rewritten


def test_fetch_itch_file_refuses_a_file_that_changed_on_disk(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    path.write_bytes(PAYLOAD[:-1] + b"!")  # same size, one byte different
    with pytest.raises(RuntimeError, match="does not match the fingerprint"):
        fetch_itch_file()


def test_fetch_itch_file_downloads_again_if_the_file_was_deleted(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    path.unlink()
    assert fetch_itch_file().read_bytes() == PAYLOAD  # the new copy matches the old record
    assert fake_nasdaq == {"size_requests": 2, "downloads": 2}


def test_fetch_itch_file_refuses_a_remote_file_of_another_size(
    fake_nasdaq: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_itch_file().unlink()
    monkeypatch.setattr(downloader, "remote_file_info", lambda url: (len(PAYLOAD) + 1, ""))
    with pytest.raises(RuntimeError, match="the manifest recorded"):
        fetch_itch_file()
