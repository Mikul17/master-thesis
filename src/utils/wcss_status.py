"""Read-only WCSS campaign progress and estimated Slurm allocation use."""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import statistics
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path


def _read_metrics(run: Path, archive: Path) -> list[dict[str, str]]:
    try:
        if archive.is_file():
            with zipfile.ZipFile(archive) as zipped:
                return list(csv.DictReader(io.StringIO(zipped.read("metrics.csv").decode("utf-8"))))
        with (run / "results" / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    except (OSError, KeyError, zipfile.BadZipFile):
        return []


def _eta(run: Path, epoch: int, total: int) -> str:
    if epoch >= total:
        return "-"
    pattern = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)\].*epoch (\d+) val_loss=")
    entries = []
    try:
        with (run / "main.log").open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if match := pattern.match(line):
                    entries.append((int(match[2]), datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S,%f")))
    except OSError:
        return "-"
    intervals = [(b[1] - a[1]).total_seconds() for a, b in zip(entries, entries[1:], strict=False) if b[0] == a[0] + 1 and b[1] > a[1]]
    return f"{statistics.median(intervals[-5:]) * (total - epoch) / 3600:.1f}h" if intervals else "-"


def _command(args: list[str]) -> str:
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=30, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Slurm query unavailable: {error}")
        return ""


def _allocation_hours(account: str) -> tuple[float, float] | None:
    # Allocation hours (not necessarily WCSS billed hours). -X suppresses
    # individual batch/extern steps to avoid double counting.
    result = _command(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-u",
            os.environ["USER"],
            "-A",
            account,
            "-S",
            "2000-01-01",
            "-o",
            "ElapsedRaw,AllocCPUS,AllocTRES%150",
        ]
    )
    if not result:
        return None
    gpu_hours = cpu_hours = 0.0
    for line in result.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        elapsed, cpus = int(parts[0]) / 3600, int(parts[1])
        tres = dict(value.split("=", 1) for value in parts[2].split(",") if "=" in value)
        try:
            gpus = (
                int(tres["gres/gpu"]) if "gres/gpu" in tres else sum(int(count) for key, count in tres.items() if key.startswith("gres/gpu:"))
            )
        except ValueError:
            continue
        gpu_hours += gpus * elapsed
        cpu_hours += cpus * elapsed
    return gpu_hours, cpu_hours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    campaign = parser.parse_args().campaign
    settings = dict(line.split("=", 1) for line in (campaign / "settings.txt").read_text(encoding="utf-8").splitlines())
    plan = [line.split("\t") for line in (campaign / "plan.tsv").read_text(encoding="utf-8").splitlines()]
    total_epochs = int(settings["epochs"])
    active = _command(["squeue", "-h", "-u", os.environ["USER"], "-A", settings["account"], "-r", "-o", "%i|%j|%t|%M|%l|%R"])
    training = {}
    name = f"brats-{campaign.parent.name}-{campaign.name}-train"
    for line in active.splitlines():
        fields = line.split("|", 5)
        if len(fields) == 6 and fields[1] == name and (match := re.search(r"_(\d+)$", fields[0])):
            training[int(match[1])] = (fields[2], fields[3])
    print(f"Campaign: {campaign}")
    print(f"{'TASK':>4} {'SEED':>5}  {'MODEL':<23} {'STATUS':<18} {'EPOCH':>9} {'ELAPSED':>11} {'ETA':>7}  PR")
    for task, (seed, model) in enumerate(plan):
        run = campaign / "runs" / model / f"seed-{seed}"
        archive = campaign / "archives" / f"run_{seed}_{model}.zip"
        rows = _read_metrics(run, archive)
        epoch = max((int(row["epoch"]) for row in rows if row["split"] == "validation"), default=0)
        status = (
            "ARCHIVED"
            if archive.is_file()
            else "AWAITING ARCHIVE" if (run / ".training-complete").is_file() else "INCOMPLETE" if run.exists() else "NOT STARTED"
        )
        pr_file = run / ".publication-status"
        pr = pr_file.read_text(encoding="utf-8").strip() if pr_file.is_file() else "-"
        state, elapsed = training.get(task, ("", "-"))
        if state and status not in {"ARCHIVED", "AWAITING ARCHIVE"}:
            status = {"R": "RUNNING", "PD": "PENDING"}.get(state, state)
        print(
            f"{task:>4} {seed:>5}  {model:<23} {status:<18} {f'{epoch}/{total_epochs}':>9} {elapsed:>11} {_eta(run, epoch, total_epochs):>7}  {pr}"
        )

    print("\nActive Slurm jobs (R=running, PD=pending):")
    print(active)
    if hours := _allocation_hours(settings["account"]):
        gpu, cpu = hours
        print(f"\nEstimated granted-account allocation: {gpu:.1f} GPUh, {cpu:.1f} CPUh (verify official grant balance)")


if __name__ == "__main__":
    main()
