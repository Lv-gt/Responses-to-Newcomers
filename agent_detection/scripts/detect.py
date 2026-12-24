"""Read first-PR snapshots as JSON lines and emit the detected status and tool names."""

import json
import sys

from detector_core.registry import Registry
from detector_core.matching import EvidenceScanner


def detect(record, registry):
    snapshot = record["snapshot"]
    branch = record.get("head_ref_name")
    branch_ok = isinstance(branch, str) and bool(branch)
    body_ok = snapshot.get("body_status") in ("available", "empty") and isinstance(
        snapshot.get("body"), str
    )
    body = snapshot.get("body") if body_ok else None
    commits = snapshot.get("snapshot_commits")
    commit_ok = snapshot.get("commit_set_status") == "complete" and isinstance(commits, list)
    if commit_ok:
        commit_ok = (
            len(commits) == snapshot.get("snapshot_commit_count")
            and len({c.get("sha") for c in commits}) == len(commits)
            and all(c.get("sha") and isinstance(c.get("message"), str) for c in commits)
        )

    scanner = EvidenceScanner(registry)
    scanner.identity((snapshot.get("pr_author") or {}).get("login"))
    scanner.text(body)
    for commit in commits or []:
        author = commit.get("author") or {}
        account = commit.get("github_author") or {}
        scanner.identity(account.get("login"), author.get("name"), author.get("email"))
        scanner.text(commit.get("message"), commit=True)
    if branch_ok:
        scanner.branch(branch)

    # Positive evidence is sufficient even when another channel is incomplete.
    if scanner.tools:
        status = "agent_trace_detected"
    elif body_ok and commit_ok and branch_ok:
        status = "no_trace_detected"
    else:
        status = "unavailable"
    return {"pr_id": record["first_pr_id"], "status": status, "tools": sorted(scanner.tools)}


if __name__ == "__main__":
    registry = Registry()
    for line in sys.stdin:
        print(json.dumps(detect(json.loads(line), registry)))
