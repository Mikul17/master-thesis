import argparse
import re
import webbrowser
from pathlib import Path

from tensorboard import program


def main() -> None:
    parser = argparse.ArgumentParser(description="Display TensorBoard logs")
    parser.add_argument("--model", help="Model name", required=True)
    parser.add_argument("--tag", help="Training run id", required=True)
    args = parser.parse_args()

    runs_dir = Path(__file__).resolve().parents[1] / "results" / "runs" / args.model
    if not runs_dir.is_dir():
        parser.error(f"Model results directory does not exist: {runs_dir}")

    regex = re.compile(rf"\d{{4}}-\d{{2}}-\d{{2}}_\d{{2}}-\d{{2}}-\d{{2}}_{re.escape(args.tag)}")
    result_dir = next(
        (path for path in runs_dir.iterdir() if path.is_dir() and regex.fullmatch(path.name)),
        None,
    )
    if result_dir is None:
        parser.error(f"No run found for tag {args.tag!r} in {runs_dir}")

    tb_dir = result_dir / "tb"
    if not tb_dir.is_dir():
        parser.error(f"TensorBoard log directory does not exist: {tb_dir}")

    tb = program.TensorBoard()
    tb.configure(argv=["tensorboard", "--logdir", str(tb_dir)])
    url = tb.launch()

    print(f"TensorBoard: {url}")
    webbrowser.open(url)
    input("Press Enter to stop TensorBoard...")


if __name__ == "__main__":
    main()
