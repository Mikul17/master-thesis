from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from sklearn.model_selection import train_test_split

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
SEG_SUFFIX = "seg"


class Case(TypedDict):
    case_id: str
    image: list[Path]
    label: Path


@dataclass(frozen=True)
class CaseSplit:
    train: list[Case]
    val: list[Case]
    test: list[Case]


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
    """Split cases into train / val / test with a fixed random seed."""
    train_val, test = train_test_split(
        cases,
        test_size=test_frac,
        random_state=seed,
    )
    relative_val = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
    )
    return CaseSplit(train=train, val=val, test=test)
