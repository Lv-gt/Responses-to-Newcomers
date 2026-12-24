import argparse
from pathlib import Path
from math import sqrt
import csv, json

ROOT = Path(__file__).resolve().parents[2]


def e_value(x):
    ratio = max(x, 1 / x)
    return ratio + sqrt(ratio * (ratio - 1))


def e_values(folder=ROOT / "estimation"):
    for model in (
        "between_responder", "between_responder_state", "between_support", "between_support_state"
    ):
        for row in json.loads((folder / (model + ".json")).read_bytes())["rows"]:
            if "irr" not in row:
                continue
            bound = max(row["low"], min(1, row["high"]))
            yield [model, row["comparison"], e_value(row["irr"]), e_value(bound)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute E-values from one set of RQ3 estimates.")
    parser.add_argument("--estimates", type=Path, default=ROOT / "estimation",
                        help="Defaults to the released estimates. Use results/estimation for new fits.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "estimation")
    args = parser.parse_args()
    rows = list(e_values(args.estimates))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "e_values.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "comparison", "E_value", "CI_E_value"])
        writer.writerows(rows)
