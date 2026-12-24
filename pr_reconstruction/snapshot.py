"""Reconstruct first-PR snapshots from local GitHub history records.

Run python pr_reconstruction/snapshot.py < history.jsonl > creation.jsonl
The output can be piped to python agent_detection/scripts/detect.py.

Each input line has a target (first_pr_id, first_pr_created_at, author_id,
repo_id, pr_number), the GitHub PR object in pr, and these history fields:
  timeline: chronological GitHub timeline nodes including force pushes,
    title changes, base changes and draft transitions.
  body_node: PR body and lastEditedAt. edits: userContentEdits nodes.
  current_commits: PR commits. ancestors: Git commit objects keyed by SHA.
  comparisons: GitHub comparisons keyed by base...head, with all pages of
    commits combined. Supply merge_commit_metadata for a merged PR if
    its base cannot be inferred from the current commit graph.
  head_ref_name: observed branch name, when recorded separately.
Omit unavailable history. Empty arrays indicate known empty histories.
The released snapshots/creation_*.jsonl.gz files are outputs. To use the
detector directly, decompress those files and feed their lines to detect.py.
Raw GitHub histories are separate inputs and are not bundled.
"""
import json
import sys
from collections import deque
from datetime import datetime


def dt(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def metadata(obj):
    git = obj.get("commit", obj)
    return dict(
        sha=obj["sha"],
        message=git["message"],
        author=git["author"],
        committer=git["committer"],
        parents=[v["sha"] for v in obj.get("parents", [])],
        tree=git.get("tree"),
        github_author=obj.get("author") if "commit" in obj else None,
        github_committer=obj.get("committer") if "commit" in obj else None,
        verification=git.get("verification"),
        url=obj.get("url"),
        html_url=obj.get("html_url"),
    )


def ancestors(sha, graph):
    todo, seen = [sha], set()
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            if node in graph:
                todo.extend(graph[node]["parents"])
    return seen


def maximal(shas, graph):
    ids, remove = set(shas), set()
    for sha in ids:
        remove.update((ancestors(sha, graph) - {sha}) & ids)
    return sorted(ids - remove)


def external_boundary(sha, graph):
    included = ancestors(sha, graph) & graph.keys()
    return sorted({v for node in included for v in graph[node]["parents"] if v not in included})


def body_from_history(node, edits):
    if not edits:
        if node.get("lastEditedAt") is not None:
            return dict(body_status="history_unavailable", body=None)
        if "body" not in node:
            return dict(body_status="body_field_unavailable", body=None)
        value = node["body"]
        return dict(
            body_status="empty" if value is None or value == "" else "available",
            body="" if value is None else value,
            body_source="current_no_edits",
            body_source_was_null=value is None,
        )
    if any(not (v.get("editedAt") or v.get("createdAt")) for v in edits):
        return dict(body_status="history_time_unavailable", body=None)
    ordered = sorted(edits, key=lambda v: dt(v.get("editedAt") or v["createdAt"]))
    first = ordered[0]
    if first.get("deletedAt"):
        return dict(body_status="historical_version_deleted", body=None, body_version_id=first.get("id"))
    if "diff" not in first:
        return dict(body_status="body_field_unavailable", body=None)
    value = first["diff"]
    return dict(
        body_status="empty" if value is None or value == "" else "available",
        body="" if value is None else value,
        body_source="earliest_history_version",
        body_source_was_null=value is None,
        body_version_id=first.get("id"),
        body_version_at=first.get("editedAt") or first.get("createdAt"),
    )


def initial_texts(record, pr, result):
    timeline = record.get("timeline")
    if timeline is None:
        result["title_status"] = "unavailable"
    else:
        node = record.get("timeline_node", pr)
        renames = sorted(
            (v for v in timeline if v["__typename"] == "RenamedTitleEvent"), key=lambda v: v["createdAt"]
        )
        valid = not renames or (
            renames[-1]["currentTitle"] == node["title"]
            and all(a["currentTitle"] == b["previousTitle"] for a, b in zip(renames, renames[1:]))
        )
        if valid:
            result.update(
                title_status="available",
                title=renames[0]["previousTitle"] if renames else node["title"],
                title_source="rename_history" if renames else "current_no_renames",
            )
        else:
            result.update(title_status="rename_history_unresolved", title=None)
        transitions = sorted(
            (v for v in timeline if v["__typename"] in ("ReadyForReviewEvent", "ConvertToDraftEvent")),
            key=lambda v: v["createdAt"],
        )
        result.update(
            initial_draft=transitions[0]["__typename"] == "ReadyForReviewEvent"
            if transitions
            else node.get("isDraft", node.get("draft")),
            first_ready_at=next(
                (v["createdAt"] for v in transitions if v["__typename"] == "ReadyForReviewEvent"), None
            ),
        )
    if record.get("edits") is None or (
        not record["edits"] and "body_node" not in record and "lastEditedAt" not in pr
    ):
        result["body_status"] = "history_unavailable"
    else:
        result.update(body_from_history(record.get("body_node", pr), record["edits"]))
    return timeline


def resolve_head(record, pr, timeline, current, complete, result):
    t0 = dt(pr["created_at"])
    pushes = [v for v in timeline if v["__typename"] == "HeadRefForcePushedEvent"]
    after = sorted((v for v in pushes if dt(v["createdAt"]) > t0), key=lambda v: v["createdAt"])
    result.update(force_push_count=len(pushes), force_push_after_creation=len(after))
    if any(dt(v["createdAt"]) == t0 for v in pushes):
        result["head_status"] = "force_push_same_second_ambiguous"
        return [], dict(current)
    tip = (after[0].get("beforeCommit") or {}).get("oid") if after else pr["head"]["sha"]
    result.update(
        tip=tip,
        head_method="first_force_push_before_all_parents" if after else "current_pr_commits_all_parents",
    )
    graph = dict(current)
    if not tip:
        result["head_status"] = "first_force_push_before_null"
        return [], graph
    if not after and complete:
        candidates = maximal(
            [sha for sha, c in current.items() if dt(c["committer"]["date"]) <= t0], graph
        )
        if not candidates:
            result["head_status"] = "no_creation_time_pr_commit"
        return candidates, graph
    todo, seen, frontier = deque([tip]), set(), []
    while todo:
        sha = todo.popleft()
        if sha in seen:
            continue
        if len(seen) >= 256:
            result["head_status"] = "bounded_graph_limit"
            return [], graph
        seen.add(sha)
        if sha not in graph:
            obj = record["ancestors"][sha]
            if obj["sha"] != sha:
                raise ValueError("Unexpected ancestor identifier")
            graph[sha] = metadata(obj)
        if dt(graph[sha]["committer"]["date"]) <= t0:
            frontier.append(sha)
        else:
            todo.extend(graph[sha]["parents"])
    candidates = maximal(frontier, graph)
    if not candidates:
        result["head_status"] = "no_creation_time_ancestor"
    return candidates, graph


def select_base(record, pr, head, current, complete, timeline):
    if complete and head in current:
        boundary = external_boundary(head, current)
        if len(boundary) == 1:
            return boundary[0], "unique_external_parent_of_head_pr_ancestors"
    changes = [v for v in timeline if v["__typename"] == "BaseRefChangedEvent"]
    if pr.get("merged") and pr.get("merge_commit_sha") and not changes:
        obj = record["merge_commit_metadata"]
        parents = obj.get("parents", [])
        if len(parents) == 2 and parents[1]["sha"] == pr["head"]["sha"]:
            return parents[0]["sha"], "verified_normal_merge_target_parent"
    return pr["base"]["sha"], "pr_detail_base_sha"


def compare(record, base, head):
    data = record["comparisons"][base + "..." + head]
    commits = data["commits"]
    if len(commits) != len({c["sha"] for c in commits}) or len(commits) != data["total_commits"]:
        raise ValueError("Compare commit pagination incomplete")
    return dict(
        total_commits=data["total_commits"],
        merge_base=data["merge_base_commit"]["sha"],
        commits=commits,
        files=data.get("files"),
    )


def diff_fields(comp):
    files = comp["files"]
    if not isinstance(files, list):
        return dict(diff_status="files_unavailable", changed_files=None, additions=None, deletions=None)
    if len(files) >= 300:
        return dict(
            diff_status="files_capped",
            changed_files=300,
            changed_files_capped=True,
            additions=None,
            deletions=None,
            observed_file_additions=sum(f["additions"] for f in files),
            observed_file_deletions=sum(f["deletions"] for f in files),
        )
    return dict(
        diff_status="complete",
        changed_files=len(files),
        changed_files_capped=False,
        additions=sum(f["additions"] for f in files),
        deletions=sum(f["deletions"] for f in files),
    )


def reconstruct(record):
    target = record["target"]
    pr = record["pr"]
    if (
        str(pr["id"]) != str(target["first_pr_id"])
        or dt(pr["created_at"]) != dt(target["first_pr_created_at"])
    ):
        raise ValueError("PR identity/time mismatch")
    result = dict(
        pr_id=target["first_pr_id"], repo_id=target["repo_id"],
        created_at=pr["created_at"], pr_author=pr.get("user"),
        head_status="not_recovered", commit_set_status="not_recovered",
        diff_status="not_attempted", snapshot_commits=None, head_sha=None,
        title=None, body=None, changed_files=None, additions=None, deletions=None,
        time_anchor="PR creation",
    )
    timeline = initial_texts(record, pr, result)
    raw = record.get("current_commits", [])
    current = {v["sha"]: metadata(v) for v in raw}
    complete = len(raw) == len(current) == pr["commits"]
    try:
        if timeline is not None:
            candidates, graph = resolve_head(record, pr, timeline, current, complete, result)
            result["candidate_heads"] = candidates
            if len(candidates) == 1:
                result.update(
                    head_status="recovered", head_sha=candidates[0], head_metadata=graph[candidates[0]]
                )
            checks = []
            for sha in candidates:
                base, method = select_base(record, pr, sha, current, complete, timeline)
                comp = compare(record, base, sha)
                checks.append((sha, base, method, comp))
            result["candidate_checks"] = [
                dict(
                    head_sha=h,
                    base_sha=b,
                    base_method=m,
                    merge_base_sha=c["merge_base"],
                    total_commits=c["total_commits"],
                )
                for h, b, m, c in checks
            ]
            usable = [
                v
                for v in checks
                if v[3]["total_commits"] > 0
                and v[3]["merge_base"] != v[0]
                and v[0] in {c["sha"] for c in v[3]["commits"]}
            ]
            if len(usable) == 1:
                sha, base, method, comp = usable[0]
                commits = [metadata(v) for v in comp["commits"]]
                result.update(
                    head_status="recovered",
                    head_sha=sha,
                    head_metadata=graph[sha],
                    base_sha=base,
                    base_method=method,
                    merge_base_sha=comp["merge_base"],
                    snapshot_commits=commits,
                    snapshot_commit_count=len(commits),
                    commit_set_status="complete",
                )
                result.update(diff_fields(comp))
                result["files"] = [
                    {
                        k: f.get(k)
                        for k in (
                            "filename",
                            "previous_filename",
                            "status",
                            "additions",
                            "deletions",
                            "changes",
                        )
                    }
                    for f in comp["files"] or []
                ]
    except KeyError as missing:
        result["missing_history"] = str(missing)
        result["commit_set_status"] = "not_recovered"
        result["snapshot_commits"] = None
    return dict(
        first_pr_id=target["first_pr_id"], repo_id=target["repo_id"],
        pr_number=target["pr_number"], author_id=target["author_id"],
        head_ref_name=record.get("head_ref_name", pr["head"].get("ref")),
        snapshot=result,
    )


def main():
    for line in sys.stdin.buffer:
        if line.strip():
            print(json.dumps(reconstruct(json.loads(line)), ensure_ascii=True))


if __name__ == "__main__":
    main()
