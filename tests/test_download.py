"""Tests for the downloader (no network: the byte source is faked)."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import os
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from ofi import config
from ofi import download as downloader
from ofi.download import (
    DownloadStopped,
    check_gzip,
    download,
    download_range,
    fetch_itch_file,
    fetch_small_file,
    file_digests,
    http_chunks,
    modified_at_utc,
    only_one_download,
    part_ranges,
    read_manifest,
    record_in_manifest,
    remote_file_info,
)

PAYLOAD = bytes(range(256)) * 40  # 10,240 bytes of known content
GZIP_FILE = gzip.compress(PAYLOAD * 5, mtime=0)  # a small, sound gzip file
# 64,000 bytes with no pattern in them, which gzip cannot shorten: packed, they
# are still about 64,000 bytes long.
NOISE = b"".join(hashlib.sha256(number.to_bytes(2, "big")).digest() for number in range(2_000))
# 2020-01-02 03:04:05 UTC as seconds since the start of 1970:
# 18,263 days x 86,400 + 3 x 3,600 + 4 x 60 + 5.
FINISHED_AT = 1_577_934_245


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


def test_file_digests_cover_a_file_read_in_many_pieces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The real file is read a mebibyte at a time. Here the pieces are 1,000
    # bytes, so the 10,240-byte file takes eleven reads, the last one of 240.
    monkeypatch.setattr(downloader, "CHUNK_BYTES", 1_000)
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
    with pytest.raises(RuntimeError, match="delete that file"):
        download_range("https://example.invalid/file", dest, 0, 500, chunks=serve_payload)


def test_download_range_never_writes_past_the_end_of_its_range(tmp_path: Path) -> None:
    def sends_too_much(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        yield PAYLOAD[first_byte:end_byte]
        yield b"surplus"

    dest = tmp_path / "part.bin"
    with pytest.raises(RuntimeError, match="sent more than"):
        download_range("https://example.invalid/file", dest, 0, 500, chunks=sends_too_much)
    assert dest.read_bytes() == PAYLOAD[:500]  # the surplus was not written


def test_download_range_stops_at_the_next_chunk_when_told_to(tmp_path: Path) -> None:
    stop = threading.Event()

    def one_byte_at_a_time(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        for position in range(first_byte, end_byte):
            if position == 10:
                stop.set()  # as Ctrl-C, or the failure of another part, would
            yield PAYLOAD[position : position + 1]

    dest = tmp_path / "part.bin"
    with pytest.raises(DownloadStopped):
        download_range("https://example.invalid/file", dest, 0, 500, chunks=one_byte_at_a_time, stop=stop)
    assert dest.read_bytes() == PAYLOAD[:10]  # what had arrived is kept for the next run


def test_download_range_does_not_wait_to_retry_once_told_to_stop(tmp_path: Path) -> None:
    stop = threading.Event()

    def fails_and_stops(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        stop.set()
        raise OSError("connection reset")
        yield b""  # unreachable, but makes this function a generator

    started = time.monotonic()
    with pytest.raises(DownloadStopped):
        download_range(
            "https://example.invalid/file",
            tmp_path / "part.bin",
            0,
            500,
            chunks=fails_and_stops,
            retry_wait_s=60.0,
            stop=stop,
        )
    assert time.monotonic() - started < 10  # it did not sit out the 60 second wait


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
    (tmp_path / "file.bin.part-0-5000").write_bytes(PAYLOAD[:5000])  # complete first part
    (tmp_path / "file.bin.part-5000-10000").write_bytes(PAYLOAD[5000:5100])  # 100 bytes of the second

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


def test_download_ignores_parts_made_for_other_ranges(tmp_path: Path) -> None:
    # Left behind by a run that used parts of 2,500 bytes. Its second part holds
    # bytes 2500-5000, which must not be mistaken for the start of another range.
    dest = tmp_path / "file.bin"
    (tmp_path / "file.bin.part-0-2500").write_bytes(PAYLOAD[:2500])
    (tmp_path / "file.bin.part-2500-5000").write_bytes(PAYLOAD[2500:5000])

    download(
        "https://example.invalid/file", dest, len(PAYLOAD), chunks=serve_payload, part_bytes=5000, connections=2
    )

    assert dest.read_bytes() == PAYLOAD
    assert sorted(path.name for path in tmp_path.iterdir()) == ["file.bin"]  # old parts are cleared away too


def test_download_stops_the_other_parts_when_one_fails(tmp_path: Path) -> None:
    def first_part_fails_second_is_slow(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
        if first_byte == 0:
            raise RuntimeError("server ignored the range request (HTTP 200)")
        for position in range(first_byte, end_byte):  # 5,000 bytes at 100 a second: 50 seconds
            time.sleep(0.01)
            yield PAYLOAD[position : position + 1]

    dest = tmp_path / "file.bin"
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="ignored the range"):
        download(
            "https://example.invalid/file",
            dest,
            10_000,
            chunks=first_part_fails_second_is_slow,
            part_bytes=5000,
            connections=2,
        )
    assert time.monotonic() - started < 20  # the slow part was stopped, not waited for
    assert not dest.exists()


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


class FakeRangeResponse:
    """Stands in for the reply to a range request: status, headers, and a body read in chunks."""

    def __init__(self, status: int, content_range: str, body: bytes) -> None:
        self.status = status
        self.headers = {"Content-Range": content_range}
        self.body = body

    def __enter__(self) -> FakeRangeResponse:
        return self

    def __exit__(self, *details: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        chunk, self.body = self.body[:size], self.body[size:]
        return chunk


class FakeHeadResponse:
    """Stands in for the reply to a request for a file's headers only."""

    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers

    def __enter__(self) -> FakeHeadResponse:
        return self

    def __exit__(self, *details: object) -> None:
        return None


def test_remote_file_info_reads_the_size_and_the_date_from_the_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    methods: list[str] = []
    headers = {"Content-Length": "5510131732", "Last-Modified": "Thu, 28 Mar 2019 18:26:55 GMT"}

    def fake_open(url: str, method: str = "GET") -> FakeHeadResponse:
        methods.append(method)
        return FakeHeadResponse(headers)

    monkeypatch.setattr(downloader, "_open", fake_open)
    assert remote_file_info("https://example.invalid/file") == (5_510_131_732, "Thu, 28 Mar 2019 18:26:55 GMT")
    assert methods == ["HEAD"]  # only the headers are asked for, not the file itself
    del headers["Last-Modified"]  # a server that gives no date
    assert remote_file_info("https://example.invalid/file") == (5_510_131_732, "")


def test_open_asks_for_exactly_the_bytes_wanted(monkeypatch: pytest.MonkeyPatch) -> None:
    requests_made: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, context: object, timeout: float) -> str:
        requests_made.append(request)
        return "the reply"

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert downloader._open("https://example.invalid/file", byte_range=(100, 300)) == "the reply"
    assert downloader._open("https://example.invalid/file", method="HEAD") == "the reply"

    ranged, head = requests_made
    assert ranged.full_url == "https://example.invalid/file"
    assert ranged.get_method() == "GET"
    # The header names the first and the LAST byte wanted: the 200 bytes [100, 300) are 100-299.
    assert ranged.get_header("Range") == "bytes=100-299"
    assert ranged.get_header("User-agent") == "order-flow-imbalance-research"
    assert head.get_method() == "HEAD"
    assert head.get_header("Range") is None  # no range: the question is about the whole file


def test_http_chunks_accepts_only_the_bytes_it_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    # Read 64 bytes at a time, so that the 200-byte reply arrives in four pieces.
    monkeypatch.setattr(downloader, "CHUNK_BYTES", 64)

    def reply_with(status: int, content_range: str) -> None:
        monkeypatch.setattr(
            downloader,
            "_open",
            lambda url, byte_range: FakeRangeResponse(status, content_range, PAYLOAD[100:300]),
        )

    reply_with(206, "bytes 100-299/10240")  # the header names the first and the LAST byte
    pieces = list(http_chunks("https://example.invalid/file", 100, 300))
    assert [len(piece) for piece in pieces] == [64, 64, 64, 8]
    assert b"".join(pieces) == PAYLOAD[100:300]

    reply_with(206, "bytes 0-199/10240")  # some other part of the file
    with pytest.raises(RuntimeError, match="asked for bytes 100-299"):
        list(http_chunks("https://example.invalid/file", 100, 300))

    reply_with(200, "")  # the whole file, not a part of it
    with pytest.raises(RuntimeError, match="ignored the range"):
        list(http_chunks("https://example.invalid/file", 100, 300))


def test_only_one_download_at_a_time(tmp_path: Path) -> None:
    dest = tmp_path / "raw" / "file.gz"
    with only_one_download(dest):
        assert (tmp_path / "raw" / "file.gz.lock").exists()
        with pytest.raises(RuntimeError, match="another download"):
            with only_one_download(dest):
                pass
        assert (tmp_path / "raw" / "file.gz.lock").exists()  # the refused attempt left the lock alone
    assert not (tmp_path / "raw" / "file.gz.lock").exists()

    with pytest.raises(KeyError):  # the lock is released even if the download fails
        with only_one_download(dest):
            raise KeyError("some failure")
    with only_one_download(dest):
        pass


def test_check_gzip_accepts_a_sound_file_and_refuses_damaged_ones(tmp_path: Path) -> None:
    path = tmp_path / "file.gz"
    path.write_bytes(GZIP_FILE)
    check_gzip(path)  # no error

    damaged = {
        "cut short": GZIP_FILE[:-5],
        "one byte changed": GZIP_FILE[:40] + bytes([GZIP_FILE[40] ^ 0xFF]) + GZIP_FILE[41:],
        "two halves swapped": GZIP_FILE[60:] + GZIP_FILE[:60],
        "not gzip at all": PAYLOAD,
    }
    for what, content in damaged.items():
        path.write_bytes(content)
        with pytest.raises(RuntimeError, match="not a sound gzip file"):
            check_gzip(path)
        assert path.exists(), what  # the file is left for the user to look at or delete


def test_check_gzip_reads_a_long_file_to_its_very_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Unpack 16 x 256 = 4,096 bytes at a time, so that the 64,000 bytes take
    # sixteen reads. A fault near the end is found only by reading that far.
    monkeypatch.setattr(downloader, "CHUNK_BYTES", 256)
    sound = gzip.compress(NOISE, mtime=0)
    assert len(sound) > 60_000  # the data did not shrink: the faults below lie far beyond the first read
    path = tmp_path / "file.gz"
    path.write_bytes(sound)
    check_gzip(path)  # no error

    faults = {
        "one byte of the data changed, 2,000 bytes before the end": len(sound) - 2_000,
        "the last byte of the file changed (part of the recorded length)": len(sound) - 1,
    }
    for what, position in faults.items():
        path.write_bytes(sound[:position] + bytes([sound[position] ^ 0xFF]) + sound[position + 1 :])
        with pytest.raises(RuntimeError, match="not a sound gzip file"):
            check_gzip(path)
        assert path.stat().st_size == len(sound), what


# --- The manifest: what was downloaded, from where, when, and its fingerprint ---


def test_modified_at_utc_is_the_moment_the_file_was_last_written(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(b"contents")
    os.utime(path, (FINISHED_AT, FINISHED_AT))  # set the file's "last read" and "last written" times
    assert modified_at_utc(path) == "2020-01-02T03:04:05+00:00"



def test_record_in_manifest_keeps_the_other_entries(tmp_path: Path) -> None:
    manifest = tmp_path / "data" / "manifest.json"
    assert read_manifest(manifest) == {"files": {}}  # no file yet: an empty manifest
    record_in_manifest(manifest, "first", {"bytes": 1})
    record_in_manifest(manifest, "second", {"bytes": 2})
    record_in_manifest(manifest, "first", {"bytes": 3})  # the same name again replaces its entry
    assert read_manifest(manifest) == {"files": {"first": {"bytes": 3}, "second": {"bytes": 2}}}


def test_a_damaged_manifest_stops_the_run_with_an_explanation(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"files": {"first": {"bytes"')  # cut short
    with pytest.raises(RuntimeError, match="not valid JSON"):
        read_manifest(manifest)
    with pytest.raises(RuntimeError, match="not valid JSON"):
        record_in_manifest(manifest, "second", {"bytes": 2})
    assert manifest.read_text() == '{"files": {"first": {"bytes"'  # and it is not overwritten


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


def test_fetch_small_file_leaves_no_cut_off_file_under_the_final_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(downloader, "_open", lambda url: FakeResponse(b"the whole page"))
    dest, manifest = tmp_path / "page.html", tmp_path / "manifest.json"
    write_whole = Path.write_bytes

    def write_half_then_fail(path: Path, data: bytes) -> int:
        write_whole(path, data[: len(data) // 2])
        raise OSError("the disk is full")

    # The write stops half-way, as it would if the run were killed.
    with monkeypatch.context() as patched:
        patched.setattr(Path, "write_bytes", write_half_then_fail)
        with pytest.raises(OSError, match="the disk is full"):
            fetch_small_file("https://example.invalid/page", dest, manifest, "page")
    assert not dest.exists()  # the final name was never given to half a file
    assert read_manifest(manifest) == {"files": {}}

    # The next run downloads the page again, and nothing temporary is left behind.
    assert fetch_small_file("https://example.invalid/page", dest, manifest, "page") == b"the whole page"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "page.html"]


@pytest.fixture
def fake_nasdaq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Point the downloader at a temporary folder and a fake server that holds GZIP_FILE."""
    calls = {"size_requests": 0, "downloads": 0}

    def fake_info(url: str) -> tuple[int, str]:
        calls["size_requests"] += 1
        return len(GZIP_FILE), "Thu, 28 Mar 2019 18:26:55 GMT"

    def fake_download(url: str, dest: Path, total_bytes: int) -> None:
        calls["downloads"] += 1
        assert dest.with_name(dest.name + ".lock").exists()  # downloads run under the lock
        dest.write_bytes(GZIP_FILE)
        os.utime(dest, (FINISHED_AT, FINISHED_AT))  # as if the download had finished at that moment

    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(downloader, "remote_file_info", fake_info)
    monkeypatch.setattr(downloader, "download", fake_download)
    return calls


def test_fetch_itch_file_downloads_and_records_the_first_time(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    assert path == config.RAW_DIR / config.ITCH_FILENAME
    assert path.read_bytes() == GZIP_FILE
    assert sorted(entry.name for entry in config.RAW_DIR.iterdir()) == [config.ITCH_FILENAME]  # no lock left
    assert fake_nasdaq == {"size_requests": 1, "downloads": 1}
    entry = read_manifest(config.MANIFEST_PATH)["files"][config.ITCH_FILENAME]
    assert entry["source_url"] == config.ITCH_URL
    assert entry["source_folder"] == config.ITCH_FOLDER_URL
    assert entry["trade_date"] == config.TRADE_DATE.isoformat()
    assert entry["downloaded_at_utc"] == "2020-01-02T03:04:05+00:00"  # when the file was written, not "now"
    assert entry["bytes"] == len(GZIP_FILE)
    assert entry["md5"] == hashlib.md5(GZIP_FILE).hexdigest()
    assert entry["sha256"] == hashlib.sha256(GZIP_FILE).hexdigest()
    assert entry["server_last_modified"] == "Thu, 28 Mar 2019 18:26:55 GMT"


def test_fetch_itch_file_does_not_record_a_damaged_first_download(
    fake_nasdaq: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The right size, but two pieces of the file have changed places, as could
    # happen if parts of a download were put together wrongly.
    scrambled = GZIP_FILE[60:] + GZIP_FILE[:60]
    monkeypatch.setattr(downloader, "download", lambda url, dest, total_bytes: dest.write_bytes(scrambled))
    with pytest.raises(RuntimeError, match="not a sound gzip file"):
        fetch_itch_file()
    assert read_manifest(config.MANIFEST_PATH) == {"files": {}}  # nothing was recorded as the reference


def test_fetch_itch_file_needs_no_network_the_second_time(fake_nasdaq: dict[str, int]) -> None:
    fetch_itch_file()
    before = read_manifest(config.MANIFEST_PATH)
    assert fetch_itch_file() == config.RAW_DIR / config.ITCH_FILENAME
    assert fake_nasdaq == {"size_requests": 1, "downloads": 1}  # nothing new was requested
    assert read_manifest(config.MANIFEST_PATH) == before  # and the record was not rewritten


def test_fetch_itch_file_refuses_a_file_that_changed_on_disk(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    path.write_bytes(GZIP_FILE[:-1] + b"!")  # same size, one byte different
    with pytest.raises(RuntimeError, match="does not match the fingerprint"):
        fetch_itch_file()


def test_fetch_itch_file_downloads_again_if_the_file_was_deleted(fake_nasdaq: dict[str, int]) -> None:
    path = fetch_itch_file()
    path.unlink()
    assert fetch_itch_file().read_bytes() == GZIP_FILE  # the new copy matches the old record
    assert fake_nasdaq == {"size_requests": 2, "downloads": 2}


def test_fetch_itch_file_refuses_a_remote_file_of_another_size(
    fake_nasdaq: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_itch_file().unlink()
    monkeypatch.setattr(downloader, "remote_file_info", lambda url: (len(GZIP_FILE) + 1, ""))
    with pytest.raises(RuntimeError, match="the manifest recorded"):
        fetch_itch_file()
