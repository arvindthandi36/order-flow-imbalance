"""Download the Nasdaq ITCH sample file for the study day and record where it came from.

Run with:  python -m ofi.download

The file is several gigabytes and Nasdaq's server limits the speed of each
connection, so the file is fetched in parts over a few connections at once.
Every part resumes where it stopped if its connection drops. Nothing is
unpacked here: the compressed file is stored as it came from Nasdaq and is only
ever read as a stream (see ofi.itch).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import ssl
import time
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

from ofi import config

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


def http_chunks(url: str, first_byte: int, end_byte: int) -> Iterator[bytes]:
    """Yield bytes [first_byte, end_byte) of `url`, one chunk at a time."""
    with _open(url, byte_range=(first_byte, end_byte)) as response:
        if response.status != 206:
            # 206 means "partial content". Anything else means the server ignored
            # the range and is sending the whole file, which must not be appended.
            raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
        while chunk := response.read(CHUNK_BYTES):
            yield chunk


def part_ranges(total_bytes: int, part_bytes: int) -> list[tuple[int, int]]:
    """Split [0, total_bytes) into consecutive half-open ranges of `part_bytes`.

    Example: 10 bytes in parts of 4 gives [(0, 4), (4, 8), (8, 10)].
    """
    return [
        (start, min(start + part_bytes, total_bytes)) for start in range(0, total_bytes, part_bytes)
    ]


def download_range(
    url: str,
    dest: Path,
    first_byte: int,
    end_byte: int,
    chunks: ChunkSource = http_chunks,
    max_attempts: int = 50,
    retry_wait_s: float = 5.0,
) -> None:
    """Download bytes [first_byte, end_byte) of `url` into the file `dest`.

    Each attempt appends to `dest` starting after the bytes it already holds,
    so a dropped connection costs only a retry, not the bytes already fetched.
    """
    wanted = end_byte - first_byte
    for attempt in range(1, max_attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == wanted:
            return
        if have > wanted:
            raise RuntimeError(f"{dest} holds {have} bytes but its range is only {wanted}")
        try:
            with dest.open("ab") as out:
                for chunk in chunks(url, first_byte + have, end_byte):
                    out.write(chunk)
        except (OSError, http.client.HTTPException) as error:
            # Network failures: refused or reset connections, timeouts, a body cut short.
            print(f"{dest.name}, attempt {attempt}: {error!r}; resuming", flush=True)
            time.sleep(retry_wait_s)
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
    parts = [dest.with_name(f"{dest.name}.part{number:03d}") for number in range(len(ranges))]

    with ThreadPoolExecutor(max_workers=connections) as pool:
        jobs = [
            pool.submit(download_range, url, part, first_byte, end_byte, chunks)
            for part, (first_byte, end_byte) in zip(parts, ranges)
        ]
        while wait(jobs, timeout=progress_every_s).not_done:
            fetched = sum(part.stat().st_size for part in parts if part.exists())
            print(f"fetched {fetched:,} of {total_bytes:,} bytes", flush=True)
        for job in jobs:
            job.result()  # re-raises the error if a part failed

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
    for part in parts:
        part.unlink()


def file_digests(path: Path) -> dict[str, str]:
    """Return the MD5 and SHA-256 fingerprints of a file as hex strings.

    SHA-256 is the fingerprint this project relies on. MD5 is recorded as well
    because it is the checksum Nasdaq publishes next to its sample files.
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
        loaded: dict[str, Any] = json.loads(path.read_text())
        return loaded
    return {"files": {}}


def record_in_manifest(path: Path, name: str, entry: dict[str, Any]) -> None:
    """Add one file's entry to the manifest, keeping every other entry."""
    manifest = read_manifest(path)
    manifest["files"][name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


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
    dest.write_bytes(content)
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

    First run: download, fingerprint, and write the manifest entry (source link,
    download time, size, checksums). Later runs need no network: the file on
    disk is checked against the recorded fingerprint. If the file has been
    deleted it is downloaded again and must match the record.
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
            download(config.ITCH_URL, dest, total_bytes)

    print("computing checksums", flush=True)
    digests = file_digests(dest)
    if recorded is not None:
        if recorded["sha256"] != digests["sha256"]:
            raise RuntimeError(
                f"{dest.name} does not match the fingerprint recorded in the manifest: "
                f"expected {recorded['sha256']}, got {digests['sha256']}"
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
