"""Balanced arbitrary-index scFoundation queue with resume support."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "work/scripts/wp11_scfoundation_embed_indices.py"
MODEL = ROOT / "work/models/scFoundation/models.ckpt"
CODE = ROOT / "work/external/scFoundation/model"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-cells", type=int, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--input-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output-root", type=pathlib.Path, required=True)
    parser.add_argument("--completed-from", type=pathlib.Path, default=None)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.completed_from is not None:
        for progress in args.completed_from.glob("*/progress_*.jsonl"):
            for line in progress.open(encoding="utf-8"):
                if line.strip():
                    completed.add(int(json.loads(line)["global_index"]))
    remaining = np.asarray(sorted(set(range(args.n_cells)) - completed), dtype=np.int32)
    rng = np.random.default_rng(20270102)
    remaining = remaining[rng.permutation(len(remaining))]
    tasks = [part.tolist() for part in np.array_split(remaining, args.workers) if len(part)]
    processes = []
    for worker, indices in enumerate(tasks):
        task_dir = args.output_root / f"task_{worker:02d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        indices_path = task_dir / "input_indices.json"
        indices_path.write_text(json.dumps(indices), encoding="utf-8")
        log = (args.output_root / f"worker_{worker:02d}.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["MKL_NUM_THREADS"] = str(args.threads)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--input-dir",
            str(args.input_dir),
            "--model",
            str(MODEL),
            "--code-dir",
            str(CODE),
            "--indices-json",
            str(indices_path),
            "--output-dir",
            str(task_dir),
            "--threads",
            str(args.threads),
        ]
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        processes.append((worker, proc, log, len(indices)))
        print(json.dumps({"event": "started", "worker": worker, "pid": proc.pid, "cells": len(indices)}), flush=True)
    started = time.time()
    total = sum(item[3] for item in processes)
    try:
        while any(proc.poll() is None for _, proc, _, _ in processes):
            done = 0
            failed = []
            for worker, proc, _, _ in processes:
                progress = args.output_root / f"task_{worker:02d}" / "progress.jsonl"
                if progress.exists():
                    done += sum(1 for _ in progress.open(encoding="utf-8"))
                if proc.poll() is not None and proc.returncode != 0:
                    failed.append((worker, proc.returncode))
            print(json.dumps({"event": "monitor", "completed": done, "total": total, "percent": round(100 * done / total, 2), "elapsed_minutes": round((time.time() - started) / 60, 2), "failed": failed}), flush=True)
            if failed:
                raise RuntimeError(f"Worker failures: {failed}")
            time.sleep(20)
        for _, proc, log, _ in processes:
            log.close()
            if proc.returncode != 0:
                raise RuntimeError("Worker failed")
    finally:
        for _, proc, log, _ in processes:
            if proc.poll() is None:
                proc.terminate()
            if not log.closed:
                log.close()
    print(json.dumps({"event": "all_complete", "cells": total}), flush=True)


if __name__ == "__main__":
    main()
