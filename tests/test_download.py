"""Tests for the resumable downloader (no network: the byte source is faked)."""

from __future__ import annotations

import hashlib
import http.client
from collections.abc import Iterator
from pathlib import Path

import pytest

from ofi.download import download, file_digests

PAYLOAD = bytes(range(256)) * 40  # 10,240 bytes of known content


def test_file_digests_match_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(PAYLOAD)
    assert file_digests(path) == {
        "md5": hashlib.md5(PAYLOAD).hexdigest(),
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
    }


def test_download_writes_the_whole_file(tmp_path: Path) -> None:
    def chunks(url: str, first_byte: int) -> Iterator[bytes]:
        yield PAYLOAD[first_byte:]

    dest = tmp_path / "file.bin"
    download("https://example.invalid/file", dest, len(PAYLOAD), chunks=chunks)
    assert dest.read_bytes() == PAYLOAD


@pytest.mark.parametrize(
    "failure",
    [OSError("connection reset"), http.client.IncompleteRead(b"partial body")],
)
def test_download_resumes_after_a_dropped_connection(tmp_path: Path, failure: Exception) -> None:
    offsets_requested: list[int] = []

    def flaky_chunks(url: str, first_byte: int) -> Iterator[bytes]:
        offsets_requested.append(first_byte)
        if len(offsets_requested) == 1:
            yield PAYLOAD[:3000]  # first attempt delivers 3,000 bytes, then fails
            raise failure
        yield PAYLOAD[first_byte:]  # second attempt delivers the rest

    dest = tmp_path / "file.bin"
    download(
        "https://example.invalid/file", dest, len(PAYLOAD), chunks=flaky_chunks, retry_wait_s=0.0
    )

    assert offsets_requested == [0, 3000]  # the retry asked only for the missing bytes
    assert dest.read_bytes() == PAYLOAD


def test_download_gives_up_after_the_attempt_limit(tmp_path: Path) -> None:
    def always_fails(url: str, first_byte: int) -> Iterator[bytes]:
        raise OSError("network unreachable")
        yield b""  # unreachable, but makes this function a generator

    dest = tmp_path / "file.bin"
    with pytest.raises(RuntimeError):
        download(
            "https://example.invalid/file",
            dest,
            len(PAYLOAD),
            chunks=always_fails,
            max_attempts=3,
            retry_wait_s=0.0,
        )


def test_download_skips_a_file_that_is_already_complete(tmp_path: Path) -> None:
    def no_chunks(url: str, first_byte: int) -> Iterator[bytes]:
        raise AssertionError("nothing should be requested for a complete file")

    dest = tmp_path / "file.bin"
    dest.write_bytes(PAYLOAD)
    download("https://example.invalid/file", dest, len(PAYLOAD), chunks=no_chunks)
    assert dest.read_bytes() == PAYLOAD


def test_download_refuses_a_file_larger_than_the_remote_one(tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.write_bytes(PAYLOAD + b"extra")
    with pytest.raises(RuntimeError):
        download("https://example.invalid/file", dest, len(PAYLOAD), chunks=lambda url, first: iter(()))
