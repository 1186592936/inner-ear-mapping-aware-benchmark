"""Parallel HTTP-range resume for a partially downloaded public HF file."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import pathlib
import threading
import time

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mb", type=int, default=4)
    args = parser.parse_args()
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_bytes(b"")
    existing = output.stat().st_size
    if existing > args.expected_size:
        raise ValueError("Partial file exceeds expected size")
    chunk = args.chunk_mb * 1024 * 1024
    ranges = [
        (start, min(start + chunk - 1, args.expected_size - 1))
        for start in range(existing, args.expected_size, chunk)
    ]
    lock = threading.Lock()
    completed = 0
    started = time.time()

    def fetch(bounds: tuple[int, int]) -> tuple[int, int, bytes]:
        start, end = bounds
        last_error = None
        for attempt in range(6):
            try:
                response = requests.get(
                    args.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    allow_redirects=True,
                    timeout=(30, 180),
                )
                if response.status_code != 206:
                    raise RuntimeError(f"HTTP {response.status_code} for {start}-{end}")
                payload = response.content
                if len(payload) != end - start + 1:
                    raise RuntimeError(
                        f"Short range {start}-{end}: {len(payload)} bytes"
                    )
                return start, end, payload
            except Exception as exc:
                last_error = exc
                time.sleep(2 + attempt * 2)
        raise RuntimeError(f"Range {start}-{end} failed: {last_error}")

    with output.open("r+b") as handle, concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for future in concurrent.futures.as_completed(futures):
            start, end, payload = future.result()
            with lock:
                handle.seek(start)
                handle.write(payload)
                completed += len(payload)
            if completed % (64 * 1024 * 1024) < chunk:
                rate = completed / max(time.time() - started, 1)
                print(
                    f"{completed / 1e6:.1f} MB / {(args.expected_size-existing)/1e6:.1f} MB "
                    f"at {rate/1e6:.2f} MB/s",
                    flush=True,
                )
    actual = output.stat().st_size
    digest = hashlib.sha256()
    with output.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    actual_hash = digest.hexdigest()
    if actual != args.expected_size or actual_hash != args.expected_sha256.lower():
        raise RuntimeError(
            f"Verification failed: size={actual}, sha256={actual_hash}"
        )
    print(f"complete size={actual} sha256={actual_hash}")


if __name__ == "__main__":
    main()
