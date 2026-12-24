"""Construct the RQ3 interval grids from the released PRs, responses and events."""
import argparse
import csv
from collections import defaultdict
from operator import itemgetter
from pathlib import Path

import numpy as np

from models import STATES
from panel import BANDS, ROOT, exposures, records

DAYS = 84
WINDOW = 31
DAY = 86400
OPEN, MERGED, SELF, OTHER, UNKNOWN = (
    STATES.index(s) for s in ("open", "merged", "closed_by_author", "closed_by_others", "unknown")
)


def event_state(event):
    kind = event["event_type"]
    if kind == "reopened":
        return OPEN
    if kind == "merged":
        return MERGED
    if kind != "closed":
        raise ValueError(f"Unexpected event {kind!r}")
    own = event["closed_by_author"]
    if own is None:
        return UNKNOWN
    if not isinstance(own, bool):
        raise ValueError("closed_by_author must be a boolean or null")
    return SELF if own else OTHER


def lifecycle(pr, events):
    """A change takes effect on the next day. A merge ends the event sequence."""
    created = pr["created_epoch"]
    merged = pr["merged_at"]
    if merged is None or merged < created:
        merged = next((e["event_at"] for e in events if e["event_type"] == "merged"), None)
    changes = {0: OPEN}
    for event in events:
        at = event["event_at"]
        if merged is not None and at >= merged:
            break
        day = (at - created) // DAY + 1
        if 0 < day < DAYS and event["event_type"] != "merged":
            changes[day] = event_state(event)

    terminal = merged if merged is not None else pr["decision_epoch"]
    if terminal is not None:
        day = (terminal - created) // DAY + 1
        if 0 < day < DAYS:
            if merged is not None:
                changes[day] = MERGED
            elif not any(e["event_type"] == "closed" and e["event_at"] == terminal for e in events):
                changes[day] = UNKNOWN

    # The first-PR record also identifies unknown initial states and the
    # closing party at the end of the response window.
    at_window = STATES.index(pr["state31"])
    last = max(t for t in changes if t <= WINDOW)
    if not events and terminal is None and at_window == UNKNOWN:
        changes[0] = UNKNOWN
    if changes[last] == UNKNOWN and at_window in (SELF, OTHER):
        changes[last] = at_window
    if changes[last] != at_window:
        raise ValueError(f"State at day {WINDOW} disagrees for PR {pr['pr_id']}")
    return changes


def read_inputs():
    with (ROOT / "data/panel_index.csv").open(encoding="utf-8-sig", newline="") as source:
        index = {row["pr_id"]: int(row["index"]) for row in csv.DictReader(source)}
    n = len(index)
    if sorted(index.values()) != list(range(n)):
        raise ValueError("Expected consecutive PR indices")
    created = np.zeros(n, dtype=np.int64)
    focal = np.zeros(n, dtype=bool)
    events = defaultdict(list)
    for event in records("state_events"):
        events[event["pr_id"]].append(event)
    states = {}
    for pr in records("first_prs"):
        key = pr["pr_id"]
        i = index[key]
        if created[i]:
            raise ValueError(f"Duplicate first PR {key}")
        created[i] = pr["created_epoch"]
        focal[i] = pr["cohort"] == "recent"
        timeline = events.pop(key, [])
        timeline.sort(key=itemgetter("event_at", "event_order", "event_id"))
        states[i] = lifecycle(pr, timeline)
    if events or len(states) != n:
        raise ValueError("First PRs and lifecycle events do not match the index")
    return index, created, focal, states


def build():
    index, created, focal, states = read_inputs()
    # The first 21 columns describe responder and support onsets. T1 and
    # T2 are pooled here and separated only for the subtype models.
    times = exposures(index, created)[:, :21]
    cuts = np.zeros((len(index), DAYS), dtype=bool)
    cuts[:, [*BANDS[:-1], WINDOW]] = True
    for column in times.T:
        ids = np.flatnonzero(column <= WINDOW)
        cuts[ids, column[ids]] = True

    # Keep lifecycle boundaries even if two actions on a day cancel out.
    status = np.zeros_like(cuts, dtype=np.uint8)
    for i, changes in states.items():
        for day, code in sorted(changes.items()):
            if day <= WINDOW or focal[i]:
                cuts[i, day] = True
                status[i, day:] = code
    del states
    # Freeze the first PR's state at day 31 for the standard models.
    standard = cuts.copy()
    standard[:, WINDOW + 1:] = False
    standard[:, [b for b in BANDS if WINDOW < b < DAYS]] = True
    pr, start = np.nonzero(standard)
    grid = dict(pr=pr.astype(np.uint32), start=start.astype(np.uint8),
                state=status[pr, np.minimum(start, WINDOW)])
    del standard, pr, start

    # For the sensitivity analysis, only the state changes after day 31.
    # The response indicators are supplied by estimate.extend_state.
    cuts[~focal] = False
    cuts[:, :WINDOW] = False
    pr, start = np.nonzero(cuts)
    stop = np.full(len(start), DAYS, dtype=np.uint8)
    same = pr[:-1] == pr[1:]
    stop[:-1][same] = start[1:][same]
    keys = pr * DAYS + start
    counts = np.zeros(len(pr), dtype=np.uint32)
    event_keys = []
    for event in records("followups"):
        i = index[event["first_pr_id"]]
        if focal[i]:
            day = event["day"]
            if not 0 <= day < DAYS:
                raise ValueError("Subsequent PR outside the 12-week period")
            if day >= WINDOW:
                event_keys.append(i * DAYS + day)
    rows = np.searchsorted(keys, np.asarray(event_keys, dtype=np.int64), side="right") - 1
    np.add.at(counts, rows, 1)
    extended = dict(pr=pr.astype(np.uint32), start=start.astype(np.uint8), stop=stop,
                    band=(np.searchsorted(BANDS, start, side="right") - 1).astype(np.uint8),
                    state=status[pr, start], Y_all=counts)
    return {"intervals.npz": grid, "updated_states.npz": extended}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for newly constructed interval files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("intervals.npz", "updated_states.npz"):
        if (args.output / name).exists():
            raise FileExistsError(args.output / name)
    for name, values in build().items():
        with (args.output / name).open("xb") as stream:
            np.savez_compressed(stream, **values)


if __name__ == "__main__":
    main()
