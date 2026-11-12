from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from omegaconf.errors import OmegaConfBaseException

from src.data.cases import patient_id
from src.data.data_loader import load_data_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate a BraTS patient split")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args()

    try:
        config_path = args.config.resolve()
        with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
            cfg = compose(config_name=config_path.name, overrides=args.overrides)
        split = load_data_split(cfg)
    except (HydraException, OSError, ValueError, OmegaConfBaseException) as error:
        print(f"Split check failed: {error}", file=sys.stderr)
        return 1

    for name, cases in (
        ("train", split.train),
        ("val", split.val),
        ("test", split.test),
    ):
        patients = {patient_id(case["case_id"]) for case in cases}
        print(f"{name}: {len(patients)} patients, {len(cases)} volumes")

    print("OK: all cases are assigned and patient subsets are disjoint.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
