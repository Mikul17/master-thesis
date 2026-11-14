from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

DataMode = Literal["2d", "3d"]
Splits = Literal["train", "val", "test"]
Modalities = ("t1n", "t1c", "t2w", "t2f")


class Case(TypedDict):
    case_id: str
    image: list[Path]
    label: Path


@dataclass(frozen=True)
class CaseSplit:
    train: list[Case]
    val: list[Case]
    test: list[Case]
