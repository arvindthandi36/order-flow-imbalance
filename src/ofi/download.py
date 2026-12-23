"""Download the Nasdaq ITCH sample file for the study day and record where it came from.

Run with:  python -m ofi.download

The file is several gigabytes and Nasdaq's server limits the speed of each
connection, so the file is fetched in parts over a few connections at once.
Every part resumes where it stopped if its connection drops. Nothing is
unpacked to disk: the compressed file is stored as it came from Nasdaq and is
only ever read as a stream (see ofi.itch).

How the file is known to be right. The first time, there is nothing to compare
it with, so the file is tested against itself: a gzip file carries a checksum
of its unpacked contents, which fails if any part of the download is damaged
or out of place. Only then are its size and fingerprints written to the
manifest (data/manifest.json). Every later run of this download step compares
the file on disk with that record. ofi.prepare does not read the day's file
again as long as it can reuse its split: that is, as long as the split files
match their recorded fingerprints and the record of the day's file is
unchanged.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import shutil
import ssl
import threading
import urllib.request
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

from ofi import config
from ofi.files import write_json

CHUNK_BYTES: int = 1 << 20  # read and write one mebibyte at a time
PART_BYTES: int = 256 * CHUNK_BYTES  # the file is fetched in parts of 256 MiB
CONNECTIONS: int = 6  # parts fetched at the same time (what a web browser uses per site)
USER_AGENT: str = "order-flow-imbalance-research"

# A function that yields bytes [first_byte, end_byte) of a URL, a chunk at a time.
ChunkSource = Callable[[str, int, int], Iterator[bytes]]


def _open(url: str, method: str = "GET", byte_range: tuple[int, int] | None = None) -> Any:
    """Open a URL, verifying the server's certificate against the certifi bundle."""
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    if byte_range is not None:
        # An HTTP "range request" asks for part of a file. The header names the
        # first and the LAST byte wanted, so the half-open range [a, b) is a..b-1.
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1] - 1}")
    context = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(request, context=context, timeout=120)


def remote_file_info(url: str) -> tuple[int, str]:
    """Return (size in bytes, Last-Modified header) of the file at `url`."""
    with _open(url, method="HEAD") as response:
        return int(response.headers["Content-Length"]), str(response.headers.get("Last-Modified", ""))


def get(url: str) -> tuple[bytes, str]:
    """Download a small file whole. Returns (its contents, its Last-Modified header)."""
    with _open(url) as response:
        return response.read(), str(response.headers.get("Last-Modified", ""))


def http_chunks(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
    """Yield bytes [first_byte, end_byte) of `url`, one chunk at a time."""
    with _open(url, byte_range=(first_byte, end_byte)) as response:
        if response.status != 206:
            # 206 means "partial content". Anything else means the server ignored
            # the range and is sending the whole file, which must not be appended.
            raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
        # The reply says which bytes it holds, as "bytes first-last/total".
        sent = str(response.headers.get("Content-Range", ""))
        if not sent.startswith(f"bytes {first_byte}-{end_byte - 1}/"):
            raise RuntimeError(f"asked for bytes {first_byte}-{end_byte - 1} but the server sent {sent!r}")
        while chunk := response.read(CHUNK_BYTES):
            yield chunk


def part_ranges(total_bytes: int, part_bytes: int) -> list[tuple[int, int]]:
    """Split [0, total_bytes) into consecutive half-open ranges of `part_bytes`.

    Example: 10 bytes in parts of 4 gives [(0, 4), (4, 8), (8, 10)].
    """
    return [
        (start, min(start + part_bytes, total_bytes)) for start in range(0, total_bytes, part_bytes)
    ]


class DownloadStopped(Exception):
    """The download was told to stop (Ctrl-C, or another part failed)."""


def download_range(
    url: str,
    dest: Path,
    first_byte: int,
    end_byte: int,
    chunks: ChunkSource = http_chunks,
    max_attempts: int = 50,
    retry_wait_s: float = 5.0,
    stop: threading.Event | None = None,
) -> None:
    """Download bytes [first_byte, end_byte) of `url` into the file `dest`.

    Each attempt appends to `dest` starting after the bytes it already holds,
    so a dropped connection costs only a retry, not the bytes already fetched.
    Setting the `stop` flag from another thread ends the work at the next chunk.
    """
    stop = stop or threading.Event()
    wanted = end_byte - first_byte
    for attempt in range(1, max_attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == wanted:
            return
        if have > wanted:
            raise RuntimeError(
                f"{dest} holds {have} bytes but its range is only {wanted}: delete that file and start again"
            )
        try:
            with dest.open("ab") as out:
                for chunk in chunks(url, first_byte + have, end_byte):
                    if stop.is_set():
                        raise DownloadStopped(dest.name)
                    have += len(chunk)
                    if have > wanted:  # never write past the end of the range
                        raise RuntimeError(f"the server sent more than bytes {first_byte}-{end_byte - 1}")
                    out.write(chunk)
        except (OSError, http.client.HTTPException) as error:
            # Network failures: refused or reset connections, timeouts, a body cut short.
            print(f"{dest.name}, attempt {attempt}: {error!r}; resuming", flush=True)
            if stop.wait(retry_wait_s):  # waits, but returns at once (True) when told to stop
                raise DownloadStopped(dest.name) from None
    if dest.stat().st_size != wanted:
        raise RuntimeError(f"{dest} is incomplete after {max_attempts} attempts")


def download(
    url: str,
    dest: Path,
    total_bytes: int,
    chunks: ChunkSource = http_chunks,
    part_bytes: int = PART_BYTES,
    connections: int = CONNECTIONS,
    progress_every_s: float = 60.0,
) -> None:
    """Download `url` to `dest` in parts, several parts at a time, then join them."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ranges = part_ranges(total_bytes, part_bytes)
    # A part's name states the bytes it is for, so a part left behind by an
    # interrupted run can only ever be continued for exactly the same range.
    parts = [
        dest.with_name(f"{dest.name}.part-{first_byte}-{end_byte}") for first_byte, end_byte in ranges
    ]

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=connections) as pool:
        jobs = [
            pool.submit(download_range, url, part, first_byte, end_byte, chunks, stop=stop)
            for part, (first_byte, end_byte) in zip(parts, ranges)
        ]
        try:
            while True:
                # Wake up when everything is done, when a part fails, or after a while.
                finished, running = wait(jobs, timeout=progress_every_s, return_when=FIRST_EXCEPTION)
                for job in finished:
                    job.result()  # re-raises the error if that part failed
                if not running:
                    break
                fetched = sum(part.stat().st_size for part in parts if part.exists())
                print(f"fetched {fetched:,} of {total_bytes:,} bytes", flush=True)
        finally:
            # Reached on success, when a part fails and on Ctrl-C alike. Parts
            # still running stop at their next chunk and parts not yet started
            # are cancelled, so the program ends promptly. What was fetched
            # stays on disk for the next run to continue.
            stop.set()
            for job in jobs:
                job.cancel()

    # Join the parts in order under a temporary name, then rename: the final
    # file name only ever refers to a complete file.
    joined = dest.with_name(dest.name + ".joining")
    with joined.open("wb") as out:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
    if joined.stat().st_size != total_bytes:
        raise RuntimeError(f"joined file is {joined.stat().st_size} bytes, expected {total_bytes}")
    joined.replace(dest)
    # Remove the parts, including any left over from a run with other ranges.
    for leftover in dest.parent.glob(f"{dest.name}.part-*"):
        leftover.unlink()


@contextmanager
def only_one_download(dest: Path) -> Iterator[None]:
    """Hold a lock file next to `dest` so that two downloads never write the same parts."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock = dest.with_name(dest.name + ".lock")
    try:
        lock.open("x").close()  # "x" creates the file and fails if it already exists
    except FileExistsError:
        raise RuntimeError(
            f"{lock} exists, so another download of this file seems to be running. "
            "If none is (for example after a crash), delete that file and start again."
        ) from None
    try:
        yield
    finally:
        lock.unlink()


def check_gzip(path: Path) -> None:
    """Read a gzip file to its end, which tests it against the checksum it carries.

    The last eight bytes of a gzip file hold a checksum (CRC-32) of the
    unpacked contents and their length. The length field is only four bytes
    wide, so for contents of 4 GiB or more (as here) it holds the remainder
    after dividing by 2**32. Python's gzip module compares both when it
    reaches the end, and raises an error if the file is damaged or cut short.
    Nothing is written: the unpacked bytes are discarded as they are read.
    """
    try:
        with gzip.open(path, "rb") as source:
            while source.read(16 * CHUNK_BYTES):
                pass
    except (OSError, EOFError, zlib.error) as error:
        raise RuntimeError(
            f"{path} is not a sound gzip file ({error!r}). The download is damaged: "
            "delete that file and run the download again."
        ) from None


def file_digests(path: Path) -> dict[str, str]:
    """Return the MD5 and SHA-256 fingerprints of a file as hex strings.

    SHA-256 is the fingerprint this project relies on. MD5 is recorded as well
    because Nasdaq's folder lists an ".md5sum" file next to each sample file.
    Its server did not hand those files out when this was written (HTTP 404),
    so the recorded MD5 is there for anyone who obtains one to compare.
    """
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            md5.update(chunk)
            sha256.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def read_manifest(path: Path) -> dict[str, Any]:
    """Load the manifest of downloaded files, or an empty one if none exists yet."""
    if path.exists():
        try:
            loaded: dict[str, Any] = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"{path} is not valid JSON ({error}). It records every file that was downloaded "
                "and is kept in git: restore the last committed version, then run again."
            ) from None
        return loaded
    return {"files": {}}


def record_in_manifest(path: Path, name: str, entry: dict[str, Any]) -> None:
    """Add one file's entry to the manifest, keeping every other entry."""
    manifest = read_manifest(path)
    manifest["files"][name] = entry
    write_json(path, manifest, sort_keys=True)


def modified_at_utc(path: Path) -> str:
    """When a file was last written, as text: the moment its download finished."""
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def fetch_small_file(url: str, dest: Path, manifest_path: Path, name: str) -> bytes:
    """Return the contents of a small file, downloading it on first use.

    The file is kept at `dest`, and the download is recorded in the manifest
    under `name` with its source link, time, size and SHA-256 fingerprint.
    A copy on disk is used only if it matches that record.
    """
    recorded = read_manifest(manifest_path)["files"].get(name)
    if recorded is not None and dest.exists():
        content = dest.read_bytes()
        if hashlib.sha256(content).hexdigest() != recorded["sha256"]:
            raise RuntimeError(f"{dest} does not match the fingerprint recorded in the manifest")
        return content
    with _open(url) as response:
        content = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Written under a temporary name and renamed when complete, so that the
    # final name only ever refers to a whole file.
    partial = dest.with_name(dest.name + ".partial")
    partial.write_bytes(content)
    partial.replace(dest)
    record_in_manifest(
        manifest_path,
        name,
        {
            "source_url": url,
            "downloaded_at_utc": modified_at_utc(dest),
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        },
    )
    return content


def fetch_itch_file() -> Path:
    """Make sure the study day's ITCH file is on disk, verified and recorded.

    First run: download, test the file against the checksum it carries,
    fingerprint it, and write the manifest entry (source link, download time,
    size, fingerprints). Later runs need no network: the file on disk is
    checked against the recorded fingerprint. If the file has been deleted it
    is downloaded again and must match the record.
    """
    dest = config.RAW_DIR / config.ITCH_FILENAME
    recorded = read_manifest(config.MANIFEST_PATH)["files"].get(config.ITCH_FILENAME)

    if recorded is None or not dest.exists():
        total_bytes, last_modified = remote_file_info(config.ITCH_URL)
        if recorded is not None and recorded["bytes"] != total_bytes:
            raise RuntimeError(
                f"the remote file is {total_bytes} bytes but the manifest recorded {recorded['bytes']}"
            )
        if not (dest.exists() and dest.stat().st_size == total_bytes):
            print(f"downloading {config.ITCH_URL} ({total_bytes:,} bytes)", flush=True)
            with only_one_download(dest):
                download(config.ITCH_URL, dest, total_bytes)

    if recorded is None:
        print("testing the file against its own checksum", flush=True)
        check_gzip(dest)
    print("computing fingerprints", flush=True)
    digests = file_digests(dest)
    if recorded is not None:
        if recorded["sha256"] != digests["sha256"]:
            raise RuntimeError(
                f"{dest.name} does not match the fingerprint recorded in the manifest: "
                f"expected {recorded['sha256']}, got {digests['sha256']}. Either the copy on disk is "
                "damaged (delete it and run again) or Nasdaq has changed the file since it was "
                "recorded (then the saved results describe a file that can no longer be downloaded)."
            )
    else:
        record_in_manifest(
            config.MANIFEST_PATH,
            config.ITCH_FILENAME,
            {
                "source_url": config.ITCH_URL,
                "source_folder": config.ITCH_FOLDER_URL,
                "trade_date": config.TRADE_DATE.isoformat(),
                "downloaded_at_utc": modified_at_utc(dest),
                "bytes": total_bytes,
                "md5": digests["md5"],
                "sha256": digests["sha256"],
                "server_last_modified": last_modified,
            },
        )
    print(f"{dest.name}: {dest.stat().st_size:,} bytes, sha256 {digests['sha256']}", flush=True)
    return dest


if __name__ == "__main__":
    fetch_itch_file()
