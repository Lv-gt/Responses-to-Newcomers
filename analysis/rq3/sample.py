from model_cli import model_args
import numpy as np
from estimate import specification, load_data, extend_state
from inference import codes


def members(data, model):
    rows, _ = data.row_selection(model)
    persons = data.pr[rows]
    groups = data.repo[persons]
    if model.conditional:
        groups = persons
    elif model.cross_period:
        groups = 2 * groups + data.recent[persons]
    groups = codes(groups)
    counts = np.bincount(groups, weights=data.panel[model.outcome][rows])
    active = counts[groups] > 0
    ids = np.unique(persons[active])
    return ids


if __name__ == "__main__":
    args = model_args()
    job = args.job
    model = specification(job)
    data = load_data(args.panel_dir / "panel.npz")
    if job.endswith("_late"):
        data.panel = extend_state(data, args.panel_dir)
        data.pr = data.panel["pr"]
    ids = members(data, model)
    np.savez_compressed(args.output_dir / (job + "_sample.npz"), index=ids.astype(np.uint32))
