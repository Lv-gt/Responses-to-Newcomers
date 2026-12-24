"""Shared command-line options for the RQ3 models and their samples."""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
MODEL_NAMES = (
    "between_responder",
    "within_responder",
    "between_responder_additive",
    "within_responder_additive",
    "between_responder_state",
    "within_responder_state",
    "between_responder_late",
    "within_responder_late",
    "between_responder_norepeat",
    "within_responder_norepeat",
    "between_responder_agent",
    "within_responder_agent",
    "between_responder_daily",
    "between_responder_periods",
    "between_support",
    "within_support",
    "between_support_state",
    "within_support_state",
    "between_support_late",
    "within_support_late",
    "between_support_norepeat",
    "within_support_norepeat",
    "between_support_agent",
    "within_support_agent",
    "between_support_daily",
    "between_subtype",
    "within_subtype",
)


def model_args():
    parser = argparse.ArgumentParser(description="Select an RQ3 model.")
    parser.add_argument("job", choices=MODEL_NAMES, help="Model to estimate or extract the sample for")
    parser.add_argument("--panel-dir", type=Path, default=HERE, help="Directory of inputs from panel.py")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "estimation")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args
