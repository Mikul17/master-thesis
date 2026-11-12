from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, get_args

from filelock import FileLock

from src.data.cases import patient_id, split_cases
from src.data.consts import Case, CaseSplit, Splits

_SPLITS = get_args(Splits)


class _SplitSettings(TypedDict):
    version: int
    seed: int
    val_frac: float
    test_frac: float


def load_or_create_split(cases: list[Case], path: Path, *, val_frac: float, test_frac: float, seed: int) -> CaseSplit:
    settings: _SplitSettings = {
        "version": 1,
        "seed": seed,
        "val_frac": val_frac,
        "test_frac": test_frac,
    }
    cases_by_id = {case["case_id"]: case for case in cases}
    if len(cases_by_id) != len(cases):
        raise ValueError("Duplicate case IDs in the BraTS dataset.")

    if not path.exists():
        _create_manifest(cases, path, settings)

    manifest = _read_manifest(path, settings)
    return _resolve_split(manifest, cases_by_id, path)


def _create_manifest(cases: list[Case], path: Path, settings: _SplitSettings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path}.lock"):
        if path.exists():
            return

        split = split_cases(
            cases,
            val_frac=settings["val_frac"],
            test_frac=settings["test_frac"],
            seed=settings["seed"],
        )
        manifest = {
            **settings,
            "train": [case["case_id"] for case in split.train],
            "val": [case["case_id"] for case in split.val],
            "test": [case["case_id"] for case in split.test],
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


def _read_manifest(path: Path, settings: _SplitSettings) -> dict[str, object]:
    manifest: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or any(manifest.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Split settings in {path} differ from the configuration.")
    return manifest


def _resolve_split(manifest: dict[str, object], cases_by_id: dict[str, Case], path: Path) -> CaseSplit:
    assigned: set[str] = set()
    patient_splits: dict[str, str] = {}
    subsets: dict[str, list[Case]] = {}

    for name in _SPLITS:
        case_ids = manifest.get(name)
        if not isinstance(case_ids, list) or not case_ids:
            raise ValueError(f"Invalid or empty {name} split in {path}.")
        subsets[name] = []
        for case_id in case_ids:
            if not isinstance(case_id, str) or case_id not in cases_by_id:
                raise ValueError(f"Unknown case {case_id!r} in {path}.")

            if case_id in assigned:
                raise ValueError(f"Duplicate case {case_id} in {path}.")

            patient = patient_id(case_id)
            if patient_splits.setdefault(patient, name) != name:
                raise ValueError(f"Patient {patient} belongs to multiple splits in {path}.")

            assigned.add(case_id)
            subsets[name].append(cases_by_id[case_id])

    if assigned != cases_by_id.keys():
        raise ValueError(f"Some available BraTS cases are missing from the split file {path}.")

    return CaseSplit(train=subsets["train"], val=subsets["val"], test=subsets["test"])
