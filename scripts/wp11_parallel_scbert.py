"""Run CPU-safe scBERT inference in parallel shards and monitor progress."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "work/scripts/wp11_scbert_embed.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-cells", type=int, default=1677)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--input-dir", type=pathlib.Path, default=None)
    parser.add_argument(
        "--output-root",
        type=pathlib.Path,
        default=ROOT / "work/wp11_independent_models/scbert/gse207817_raw_parallel",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    bounds = [round(i * args.n_cells / args.workers) for i in range(args.workers + 1)]
    processes = []
    for worker in range(args.workers):
        start, stop = bounds[worker], bounds[worker + 1]
        if stop <= start:
            continue
        shard_dir = args.output_root / f"shard_{worker:02d}_{start}_{stop}"
        metadata = shard_dir / f"metadata_{start}_{stop}.json"
        log_path = args.output_root / f"worker_{worker:02d}.log"
        if metadata.exists():
            print(json.dumps({"event": "skip_completed", "worker": worker}), flush=True)
            continue
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["MKL_NUM_THREADS"] = str(args.threads)
        env["PYTHONUNBUFFERED"] = "1"
        log = log_path.open("w", encoding="utf-8")
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--start",
            str(start),
            "--stop",
            str(stop),
            "--batch-size",
            "1",
            "--threads",
            str(args.threads),
            "--output-dir",
            str(shard_dir),
        ]
        if args.input_dir is not None:
            cmd.extend(["--input-dir", str(args.input_dir)])
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((worker, proc, log, start, stop))
        print(
            json.dumps(
                {
                    "event": "started",
                    "worker": worker,
                    "pid": proc.pid,
                    "range": [start, stop],
                }
            ),
            flush=True,
        )

    started = time.time()
    try:
        while any(proc.poll() is None for _, proc, _, _, _ in processes):
            completed = 0
            failed = []
            for worker, proc, _, start, stop in processes:
                progress = (
                    args.output_root
                    / f"shard_{worker:02d}_{start}_{stop}"
                    / f"progress_{start}_{stop}.jsonl"
                )
                if progress.exists():
                    completed += sum(1 for _ in progress.open(encoding="utf-8"))
                if proc.poll() is not None and proc.returncode != 0:
                    failed.append((worker, proc.returncode))
            print(
                json.dumps(
                    {
                        "event": "monitor",
                        "completed_cells": completed,
                        "total_cells": args.n_cells,
                        "percent": round(100 * completed / args.n_cells, 2),
                        "elapsed_minutes": round((time.time() - started) / 60, 2),
                        "failed": failed,
                    }
                ),
                flush=True,
            )
            if failed:
                raise RuntimeError(f"Worker failures: {failed}")
            time.sleep(20)
        for _, proc, log, _, _ in processes:
            log.close()
            if proc.returncode != 0:
                raise RuntimeError(f"Worker exited {proc.returncode}")
    finally:
        for _, proc, log, _, _ in processes:
            if proc.poll() is None:
                proc.terminate()
            if not log.closed:
                log.close()
    print(json.dumps({"event": "all_complete", "cells": args.n_cells}), flush=True)


if __name__ == "__main__":
    main()
