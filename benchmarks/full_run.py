"""Reproduce the SoH benchmark suite from local author checkouts."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.stages import commands
from soh.constants import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT, help="Directory containing artifacts/article_sources")
    parser.add_argument("--output", type=Path, required=True, help="Working directory for new fits and their logs")
    parser.add_argument("--pgkan-source", type=Path, help="PGKAN checkout if outside artifacts/article_sources/pgkan")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--author-device", choices=["release","cpu","cuda"], default="release",
                        help="Use the recorded device for each original network, or set an explicit device")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--start-at", help="Continue with this stage and all subsequent stages in the same output")
    stages.add_argument("--steps", nargs="+", help="Run specific steps in the given order")
    parser.add_argument("--resume-peng", action="store_true", help="Continue the Peng HPO stage using its stored protocol")
    parser.add_argument("--list", action="store_true", help="Print the resolved commands without fitting")
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.output.resolve()
    pgkan = args.pgkan_source.resolve() if args.pgkan_source else workspace / "artifacts/article_sources/pgkan"
    training_keys = {name + suffix for name in ("liu", "wang", "pgkan") for suffix in ("", "_cpu", "_cuda")}
    include_authors = not args.steps or bool(training_keys.intersection(args.steps))
    jobs = commands(workspace, output, args.device, pgkan, args.author_device, include_authors)
    if args.resume_peng:
        jobs["peng"].append("--resume")
    selected = []
    for step in args.steps or list(jobs):
        if step in ("liu", "wang", "pgkan") and step not in jobs:
            selected.extend(key for key in jobs if key in (f"{step}_cpu", f"{step}_cuda"))
        else:
            selected.append(step)
    if args.start_at:
        if args.start_at not in selected:
            parser.error("Unknown stage: " + args.start_at)
        selected = selected[selected.index(args.start_at):]
    if len(set(selected)) != len(selected) or set(selected) - jobs.keys():
        parser.error("Use distinct steps from: " + ", ".join(jobs))
    env = os.environ.copy()
    env.setdefault("SKB_DATA_DIRECTORY", str(output / "cache" / "skrub"))
    # Historical scripts import recharge_baseline. Prefer this checkout to any neighbouring editable installation.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT), str(PROJECT_ROOT / "Model"),
                                                     env.get("PYTHONPATH")]))
    for name in selected:
        command = [sys.executable, "-m", *map(str, jobs[name])]
        if args.list:
            print(name, json.dumps(command, ensure_ascii=False))
            continue
        output.mkdir(parents=True, exist_ok=True)
        log = output / f"{name}.log"
        if log.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            log = output / f"{name}.{stamp}.log"
        print(f"{name} -> {log}", flush=True)
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run(command, env=env, cwd=PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
