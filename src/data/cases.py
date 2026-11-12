from __future__ import annotations

import re
from collections import defaultdict
from math import ceil
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data.consts import Case, CaseSplit

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
SEG_SUFFIX = "seg"
_CASE_ID_PATTERN = re.compile(r"(BraTS-GLI-[0-9]{5})-[0-9]{3}")


def patient_id(case_id: str) -> str:
    match = _CASE_ID_PATTERN.fullmatch(case_id)
    if match is None:
        raise ValueError(f"Invalid BraTS GLI case ID: {case_id!r}")
    return match.group(1)


def list_cases(data_root: Path | str) -> list[Case]:
    """List all BraTS cases

    Each case directory is expected to contain four modality NIfTI files
    and one segmentation file, following the BraTS 2023 naming convention::

        BraTS-GLI-XXXXX-YYY/
            BraTS-GLI-XXXXX-YYY-t1n.nii.gz
            BraTS-GLI-XXXXX-YYY-t1c.nii.gz
            BraTS-GLI-XXXXX-YYY-t2w.nii.gz
            BraTS-GLI-XXXXX-YYY-t2f.nii.gz
            BraTS-GLI-XXXXX-YYY-seg.nii.gz

    Returns a sorted list of dicts compatible with MONAI dictionary
    """
    root_path = Path(data_root)
    cases: list[Case] = []
    skipped: list[str] = []

    for case_dir in sorted(root_path.iterdir()):
        if not case_dir.is_dir() or not case_dir.name.startswith("BraTS-GLI-"):
            continue

        case_id = case_dir.name
        image_paths = [case_dir / f"{case_id}-{mod}.nii.gz" for mod in MODALITIES]
        label_path = case_dir / f"{case_id}-{SEG_SUFFIX}.nii.gz"

        # Skip incomplete cases
        if not all(p.exists() for p in image_paths) or not label_path.exists():
            skipped.append(case_id)
            continue

        cases.append(
            {
                "case_id": case_id,
                "image": image_paths,
                "label": label_path,
            }
        )

    if skipped:
        print(f"Dataset contains incompleted data, skipped {len(skipped)} cases")
    return cases


def split_cases(
    cases: list[Case],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> CaseSplit:

    if not (0 < val_frac and 0 < test_frac and val_frac + test_frac < 1):
        raise ValueError("Validation and test fractions must be positive and sum to < 1.")

    cases_by_patient: dict[str, list[Case]] = defaultdict(list)

    for case in sorted(cases, key=lambda c: c["case_id"]):
        cases_by_patient[patient_id(case["case_id"])].append(case)

    # Label each patient by whether they have one scan or multiple scans.
    def stratify_dataset(patients: list[str], fraction: float) -> list[bool] | None:
        multiple_scans = [len(cases_by_patient[patient]) > 1 for patient in patients]
        n_multiple = sum(multiple_scans)
        n_holdout = ceil(len(patients) * fraction)

        if (
            min(
                n_multiple,
                len(patients) - n_multiple,
                n_holdout,
                len(patients) - n_holdout,
            )
            < 2
        ):
            return None

        return multiple_scans

    patients = sorted(cases_by_patient)
    train_val, test = train_test_split(
        patients,
        test_size=test_frac,
        random_state=seed,
        stratify=stratify_dataset(patients, test_frac),
    )
    # After removing the test set, validation takes val_frac / (1 - test_frac).
    # For a 70/15/15 split, this is 0.15 / 0.85,
    relative_val = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=stratify_dataset(train_val, relative_val),
    )

    # Collect all scans for the selected patients in patient ID order.
    def scans(patients: list[str]) -> list[Case]:
        return [case for patient in sorted(patients) for case in cases_by_patient[patient]]

    return CaseSplit(train=scans(train), val=scans(val), test=scans(test))
