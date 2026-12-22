"""Download the Nasdaq ITCH sample file for the study day and record where it came from.

Run with:  python -m ofi.download

The file is several gigabytes, so the download resumes where it stopped if the
connection drops. Nothing is unpacked here: the compressed file is stored as it
came from Nasdaq and is only ever read as a stream (see ofi.itch).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import ssl
import time
import urllib.request
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

from ofi import config

CHUNK_BYTES: int = 1 << 20  # read and write one mebibyte at a time
USER_AGENT: str = "order-flow-imbalance-research"

# A function that yields the bytes of a URL starting at a given byte offset.
ChunkSource = Callable[[str, int], Iterator[bytes]]


def _open(url: str, method: str = "GET", first_byte: int = 0) -> Any:
    """Open a URL, verifying the server's certificate against the certifi bundle."""
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    if first_byte > 0:
        # Ask the server for the rest of the file only (an HTTP "range request").
        request.add_header("Range", f"bytes={first_byte}-")
    context = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(request, context=context, timeout=120)


def remote_file_info(url: str) -> tuple[int, str]:
    """Return (size in bytes, Last-Modified header) of the file at `url`."""
    with _open(url, method="HEAD") as response:
        return int(response.headers["Content-Length"]), str(response.headers.get("Last-Modified", ""))


def http_chunks(url: str, first_byte: int) -> Iterator[bytes]:
    """Yield the bytes of `url` from `first_byte` onwards, one chunk at a time."""
    with _open(url, first_byte=first_byte) as response:
        if first_byte > 0 and response.status != 206:
            # 206 means "partial content". Anything else means the server sent the
            # whole file again, and appending it would corrupt the partial file.
            raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
        while chunk := response.read(CHUNK_BYTES):
            yield chunk


def download(
    url: str,
    dest: Path,
    total_bytes: int,
    chunks: ChunkSource = http_chunks,
    max_attempts: int = 50,
    retry_wait_s: float = 5.0,
) -> None:
    """Download `url` to `dest`, resuming from the bytes already on disk.

    Each attempt appends to the partial file starting at its current size, so a
    dropped connection costs only a retry, not the bytes already fetched.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_attempts + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have == total_bytes:
            return
        if have > total_bytes:
            raise RuntimeError(f"{dest} is larger ({have}) than the remote file ({total_bytes})")
        try:
            with dest.open("ab") as out:
                for chunk in chunks(url, have):
                    out.write(chunk)
        except (OSError, http.client.HTTPException) as error:
            # Network failures: refused or reset connections, timeouts, a body cut short.
            print(f"attempt {attempt}: connection problem ({error!r}); resuming", flush=True)
            time.sleep(retry_wait_s)
    if dest.stat().st_size != total_bytes:
        raise RuntimeError(f"download incomplete after {max_attempts} attempts")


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


def fetch_itch_file() -> Path:
    """Make sure the study day's ITCH file is on disk, verified and recorded.

    First run: download, fingerprint, and write the manifest entry (source link,
    download time, size, checksums). Later runs: check the file on disk against
    the recorded fingerprint, and download again only if it is missing.
    """
    dest = config.RAW_DIR / config.ITCH_FILENAME
    manifest = read_manifest(config.MANIFEST_PATH)
    recorded = manifest["files"].get(config.ITCH_FILENAME)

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
    if recorded is not None and recorded["sha256"] != digests["sha256"]:
        raise RuntimeError(
            f"{dest.name} does not match the fingerprint recorded in the manifest: "
            f"expected {recorded['sha256']}, got {digests['sha256']}"
        )
    if recorded is None:
        manifest["files"][config.ITCH_FILENAME] = {
            "source_url": config.ITCH_URL,
            "source_folder": config.ITCH_FOLDER_URL,
            "trade_date": config.TRADE_DATE.isoformat(),
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": total_bytes,
            "md5": digests["md5"],
            "sha256": digests["sha256"],
            "server_last_modified": last_modified,
        }
        config.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{dest.name}: {total_bytes:,} bytes, sha256 {digests['sha256']}", flush=True)
    return dest


if __name__ == "__main__":
    fetch_itch_file()
