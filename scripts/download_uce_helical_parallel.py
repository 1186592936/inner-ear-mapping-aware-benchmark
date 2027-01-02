"""Parallel-range download of UCE assets from Helical's public S3 mirror."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import time

import requests


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work/models/UCE_helical/uce"
BASE = "https://helicalpackage.s3.eu-west-2.amazonaws.com/"
FILES = [
    "uce/4layer_model.torch",
    "uce/all_tokens.torch",
    "uce/species_chrom.csv",
    "uce/species_offsets.json",
    "uce/protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt",
]
CHUNK = 64 * 1024 * 1024
WORKERS = 16


def fetch_range(url, start, end, path):
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return expected
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(60, 300),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"Expected 206, received {response.status_code}")
                with path.open("wb") as handle:
                    for block in response.iter_content(4 * 1024 * 1024):
                        if block:
                            handle.write(block)
            if path.stat().st_size != expected:
                raise RuntimeError("Range size mismatch")
            return expected
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    session = requests.Session()
    for remote in FILES:
        name = pathlib.PurePosixPath(remote).name
        destination = OUT / name if "protein_embeddings" not in remote else OUT / "protein_embeddings" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + remote
        head = session.head(url, timeout=60)
        head.raise_for_status()
        size = int(head.headers["content-length"])
        if destination.exists() and destination.stat().st_size == size:
            digest = hashlib.sha256()
            with destination.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            manifest.append(
                {
                    "remote": remote,
                    "local": str(destination),
                    "bytes": size,
                    "etag": head.headers.get("etag"),
                    "sha256": digest.hexdigest(),
                    "status": "already_complete",
                }
            )
            continue
        parts_dir = destination.with_name(destination.name + ".parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        ranges = []
        index = 0
        for start in range(0, size, CHUNK):
            end = min(start + CHUNK - 1, size - 1)
            ranges.append((index, start, end, parts_dir / f"{index:04d}.part"))
            index += 1
        started = time.time()
        print(json.dumps({"event": "download_parallel_start", "file": remote, "bytes": size, "chunks": len(ranges)}), flush=True)
        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(fetch_range, url, start, end, path): (idx, path)
                for idx, start, end, path in ranges
            }
            for future in concurrent.futures.as_completed(futures):
                completed += future.result()
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "file": remote,
                            "mb": round(completed / 1024**2, 1),
                            "percent": round(100 * completed / size, 2),
                        }
                    ),
                    flush=True,
                )
        temp = destination.with_suffix(destination.suffix + ".assembling")
        digest = hashlib.sha256()
        with temp.open("wb") as output:
            for _, _, _, path in ranges:
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        output.write(block)
                        digest.update(block)
        temp.replace(destination)
        if destination.stat().st_size != size:
            raise RuntimeError("Assembled file size mismatch")
        manifest.append(
            {
                "remote": remote,
                "local": str(destination),
                "bytes": size,
                "etag": head.headers.get("etag"),
                "sha256": digest.hexdigest(),
                "seconds": round(time.time() - started, 2),
                "status": "downloaded",
            }
        )
        print(json.dumps({"event": "download_done", **manifest[-1]}), flush=True)
    (ROOT / "work/models/UCE_helical/download_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"event": "all_complete", "files": len(manifest)}), flush=True)


if __name__ == "__main__":
    main()
