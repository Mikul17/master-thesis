"""Finalize finished WCSS runs and optionally publish Colab-style report PRs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)
REQUIRED_REPORTS = {"config.yaml", "metrics.csv", "test_metrics.json", "run.json"}
REQUIRED_ARCHIVE = REQUIRED_REPORTS | {"best.pt", "main.log"}


def _report_entry(name: str) -> bool:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        return False
    return (
        name in REQUIRED_REPORTS | {"main.log"}
        or (len(path.parts) > 1 and path.parts[0] in {"validation", "test"} and path.suffix == ".png")
        or (len(path.parts) > 1 and path.parts[0] == "tb" and path.name.startswith("events.out.tfevents."))
    )


def _source_files(run: Path) -> dict[str, Path]:
    sources = {"best.pt": run / "ckpts" / "best.pt", "main.log": run / "main.log"}
    report = run / "results"
    for path in report.rglob("*"):
        if path.is_file() and _report_entry(path.relative_to(report).as_posix()):
            sources[path.relative_to(report).as_posix()] = path
    return {name: path for name, path in sources.items() if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(run)}


def _check_archive(path: Path) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(path) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        if len(infos) != len(archive.infolist()) or not REQUIRED_ARCHIVE.issubset(infos):
            raise ValueError(f"{path} lacks required unique result files")
        if any(name != "best.pt" and not _report_entry(name) for name in infos):
            raise ValueError(f"{path} contains unexpected entries")
        if archive.testzip() is not None:
            raise ValueError(f"ZIP integrity check failed for {path}")
        statistics = json.loads(archive.read("test_metrics.json"))
        if statistics.get("checkpoint") != "best.pt":
            raise ValueError("The test report must evaluate best.pt")
        return infos


def _crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return crc


def archive_run(run: Path, destination: Path) -> Path:
    """Atomic archive + verify, then remove only archived files and obsolete last.pt.

    The SLURM wrapper holds the run's flock exclusively. A retry can recover a
    finished archive even if the previous cleanup was interrupted.
    """
    run = run.resolve()
    destination = destination.resolve()
    if not (run / ".training-complete").is_file():
        raise ValueError(f"Training/test did not finish in {run}")
    if destination.is_relative_to(run):
        raise ValueError("Archive must reside outside the source run")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sources = _source_files(run)
    if not destination.exists():
        if not REQUIRED_ARCHIVE.issubset(sources):
            raise ValueError(f"Missing completed run artifacts: {sorted(REQUIRED_ARCHIVE - sources.keys())}")
        # Older archives must not be overwritten. Use a new campaign for a new run.
        tmp = destination.with_suffix(".zip.tmp")
        try:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                for name, source in sorted(sources.items()):
                    archive.write(source, arcname=name)
            _check_archive(tmp)
            with tmp.open("rb+") as stream:
                os.fsync(stream.fileno())
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)

    infos = _check_archive(destination)
    # Also compare any remaining source bytes before deleting anything. Never
    # delete a changed/new result merely because an old archive exists.
    for name, source in sources.items():
        info = infos.get(name)
        if info is None or info.file_size != source.stat().st_size or info.CRC != _crc32(source):
            raise ValueError(f"Archive differs from {source}; retaining all sources")
    for source in sources.values():
        source.unlink()
    # last.pt is only needed for resuming unfinished training.
    (run / "ckpts" / "last.pt").unlink(missing_ok=True)
    for folder in sorted((p for p in (run / "results").rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            folder.rmdir()
        except OSError:
            pass
    log.info("Verified run archive %s (%.2f GB)", destination, destination.stat().st_size / 1e9)
    return destination


def publish_archive(path: Path, base: str = "main") -> str | None:
    """Extract only allowed small report files; never transfer weights or raw data."""
    from src.utils.colab import publish_results

    # Check sizes before extracting, including the total uncompressed report.
    with zipfile.ZipFile(path) as archive:
        reports = [info for info in archive.infolist() if _report_entry(info.filename)]
        if any(info.file_size > 90 * 1024**2 for info in reports) or sum(info.file_size for info in reports) > 100 * 1024**2:
            raise ValueError("Report exceeds the existing GitHub publication limit; the full ZIP remains available")
        with tempfile.TemporaryDirectory(prefix="brats-report-") as directory:
            root = Path(directory)
            for info in reports:
                target = root.joinpath(*PurePosixPath(info.filename).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
            return publish_results(root, base=base)


def try_publish(path: Path, base: str = "main") -> str:
    try:
        url = publish_archive(path, base)
        return f"published {url}" if url else "warning: PR not published; check GitHub credentials"
    except Exception as error:
        log.warning("Optional PR not published (%s); ZIP retained: %s", error, path)
        return "warning: PR not published; retry separately"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    finalize = sub.add_parser("finalize")
    finalize.add_argument("--run-dir", type=Path, required=True)
    finalize.add_argument("--archive", type=Path, required=True)
    finalize.add_argument("--publish-pr", action="store_true")
    finalize.add_argument("--base", default="main")
    publish = sub.add_parser("publish")
    publish.add_argument("archive", type=Path)
    publish.add_argument("--base", default="main")
    args = parser.parse_args()
    if args.action == "publish":
        print(try_publish(args.archive, args.base))
        return
    path = archive_run(args.run_dir, args.archive)
    status = try_publish(path, args.base) if args.publish_pr else "skipped"
    try:
        (args.run_dir / ".publication-status").write_text(status + "\n", encoding="utf-8")
    except OSError as error:
        log.warning("Could not save optional publication status: %s", error)
    print(status)


if __name__ == "__main__":
    main()
