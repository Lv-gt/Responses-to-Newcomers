from collections import Counter, defaultdict

from statistics import median

from scipy.stats import false_discovery_control

from tables_common import (
    SUBJECTS,
    LABELS,
    pd,
    np,
    STATES,
    ENDPOINTS,
    TIME_LIMITS,
    EXPOSURE_KEYS,
    pct,
    write_csv,
    Report,
    groups,
    periods,
    proportions,
    load,
    units,
    Models,
)

REPO_METRICS = ("H", "B", *(f"config_{i}" for i in range(1, 6)), "H_24h", "state_merged")


def coverage(report, df):
    rows = [dict(**key, newcomers=len(g), **proportions(g, EXPOSURE_KEYS)) for key, g in periods(df)]
    report.table("rq1_reach", rows)
    configs = []
    for row, g in periods(df):
        for kind, kinds in [("config5", range(1, 6)), ("config8", range(8))]:
            for cat in kinds:
                n = int(g[kind].eq(cat).sum())
                configs.append(
                    dict(
                        **row,
                        scheme=kind,
                        configuration=cat,
                        newcomers=len(g),
                        n=n,
                        percent=pct(n, len(g)),
                        only_U=int(g["only_U"].sum()) if kind == "config5" and cat == 1 else None,
                    )
                )
    report.table("rq1_responder_combinations", configs)


def unit_accounts():
    humans_by_repo = defaultdict(Counter)
    humans_by_group = defaultdict(set)
    human_pairs = Counter()
    bot = defaultdict(lambda: dict(repo=set(), quarter=set(), first=[], units=0, t=0, bits=Counter()))
    for p in units(("repo_id", "cohort", "quarter", "units")):
        c, q, rid = p["cohort"], p["quarter"], p["repo_id"]
        kept = [u for u in p["units"]]
        hs = [u for u in kept if u["source"] == "H"]
        hits = Counter((u["actor"] for u in hs if u["actor"]))
        humans_by_repo[c, rid].update(hits)
        for key in ((c,), (q,)):
            humans_by_group[key].update(hits)
            human_pairs[key] += len(hits)
        by_bot = defaultdict(list)
        for u in kept:
            if u["source"] in ("G", "B") and u["actor"]:
                by_bot[u["source"], u["actor"]].append(u)
        for (s, actor), rows in by_bot.items():
            dest = bot[s, actor]
            dest["repo"].add(rid)
            dest["quarter"].add(q)
            dest["first"].append(rows[0]["seconds"] / 3600)
            dest["units"] += len(rows)
            dest["t"] += sum((bool(u["bits"] & 7) for u in rows))
            for j, label in enumerate(LABELS):
                dest["bits"][label] += sum((bool(u["bits"] & 1 << j) for u in rows))
    return (humans_by_repo, humans_by_group, human_pairs, bot)


def actor_volume(report, df, repo_accounts, accounts, pairs):
    rows = []
    for key, g in periods(df):
        period = (key["period"],)
        unique = len(accounts[period])
        item = dict(
            **key,
            newcomers=len(g),
            human_responded=int(g["H"].sum()),
            human_accounts=unique,
            newcomers_per_human_account=pairs[period] / unique if unique else None,
        )
        for s in ("H", "G", "B"):
            item[s + "_units"] = int(g[s + "_n"].sum())
            item[s + "_units_per_newcomer"] = float(g[s + "_n"].mean())
        rows.append(item)
    report.table("rq1_human_supply", rows)
    results = []
    for key, g in groups(df, ("cohort",)):
        c = key["cohort"]
        repo_rows = []
        for rid, repo in g.groupby("repo_id"):
            account = repo_accounts[c, rid]
            n = len(account)
            n_events = sum(account.values())
            first = account.most_common(3)
            n_pairs = pairs[c, rid] if (c, rid) in pairs else None
            n_pairs = int(repo["H_distinct"].sum()) if n_pairs is None else n_pairs
            repo_rows.append(
                (
                    n,
                    n_pairs / n if n else None,
                    pct(first[0][1], n_events) if n_events else None,
                    pct(sum((v for _, v in first)), n_events),
                )
            )
        a_values = [[r[i] for r in repo_rows if r[i] is not None] for i in range(4)]
        results.append(
            dict(
                **key,
                repositories=len(repo_rows),
                repositories_with_humans=len(a_values[1]),
                median_accounts=median(a_values[0]),
                median_newcomers_per_account=median(a_values[1]),
                median_top1_share_pct=median(a_values[2]),
                median_top3_share_pct=median(a_values[3]),
            )
        )
    report.table("rq1_human_concentration", results)
    report.table(
        "rq1_unknown_accounts",
        [
            dict(
                **key,
                newcomers=len(g),
                H_lower_n=int(g["H"].sum()),
                H_lower_pct=pct(g["H"].sum(), len(g)),
                H_upper_n=int((g["H"] | g["U"]).sum()),
                H_upper_pct=pct((g["H"] | g["U"]).sum(), len(g)),
            )
            for key, g in groups(df, ("cohort",))
        ],
    )


def state_and_latency(report, df):
    state = []
    actor = []
    first = []
    for key, g in groups(df, ("cohort",)):
        merged = g[g["state_merged"]]
        none = merged[~merged["H_first_hours"].lt(merged["terminal31_hours"])]
        g_before_merge = int(none["G_first_hours"].lt(none["terminal31_hours"]).sum())
        state.append(
            dict(
                **key,
                merged=len(merged),
                no_H=len(none),
                no_H_pct=pct(len(none), len(merged)),
                no_H_with_G=g_before_merge,
                G_within_no_H_pct=pct(g_before_merge, len(none)),
                human_touched=int((g["H"] | g["nonauthor_human_terminal"]).sum()),
                denominator=len(g),
                human_touched_pct=pct((g["H"] | g["nonauthor_human_terminal"]).sum(), len(g)),
            )
        )
        for outcome, field in (("merged", "merged_actor_class"), ("closed", "closed_actor_class")):
            sub = merged if outcome == "merged" else g[g["state31"].str.startswith("closed_by")]
            for typ in (*SUBJECTS, "missing"):
                count = int(sub[field].eq(typ).sum() if typ != "missing" else sub[field].isna().sum())
                actor.append(
                    dict(
                        **key,
                        terminal=outcome,
                        actor=typ,
                        n=count,
                        denominator=len(sub),
                        percent=pct(count, len(sub)),
                    )
                )
    report.table("rq3_merges_and_human_responses", state)
    report.table("rq3_decision_accounts", actor)
    for key, g in periods(df):
        n_answer = int(g["answered"].sum())
        for s in SUBJECTS:
            sub = g[g["first_source"] == s]
            first.append(
                dict(
                    **key,
                    first_source=s,
                    n=len(sub),
                    all_newcomers=len(g),
                    answered=n_answer,
                    pct_all=pct(len(sub), len(g)),
                    pct_answered=pct(len(sub), n_answer),
                )
            )
    report.table("rq1_first_responder", first)
    timeline = []
    quantiles = []
    for key, g in groups(df, ("cohort",)):
        for endpoint in ENDPOINTS:
            v = np.sort(g[endpoint + "_latency"].dropna().to_numpy())
            for hours, title in TIME_LIMITS:
                n = int(np.searchsorted(v, hours, side="left"))
                timeline.append(
                    dict(
                        **key,
                        event=endpoint,
                        window=title,
                        hours=hours,
                        n=n,
                        denominator=len(g),
                        percent=pct(n, len(g)),
                    )
                )
            qs = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
            quantiles.append(
                dict(
                    **key,
                    event=endpoint,
                    denominator=len(v),
                    **dict(zip(("p10", "p25", "median", "p75", "p90"), qs)),
                )
            )
    report.table("rq1_reach_by_time", timeline)
    report.table("rq1_time_to_first_response", quantiles)


def repository_tables(report, df):
    repos = df.groupby(["repo_id", "cohort"], sort=True).agg(
        n=("pr_id", "size"), G=("G", "mean"), **{m: (m, "mean") for m in REPO_METRICS}
    )
    counts = repos["n"].unstack()
    eligible = counts.index[(counts >= 30).all(axis=1)]
    excluded = counts.drop(index=eligible)
    report.table(
        "rq1_repository_eligibility",
        [
            dict(
                scope=scope,
                repositories=len(sub),
                historical_newcomers=int(sub["historical"].sum()),
                recent_newcomers=int(sub["recent"].sum()),
            )
            for scope, sub in [("included", counts.loc[eligible]), ("excluded", excluded)]
        ],
    )
    annual = repos.loc[eligible]
    recent = annual.xs("recent", level="cohort")
    historical = annual.xs("historical", level="cohort")
    labels = np.select(
        [recent["G"].eq(0), recent["G"].le(0.1), recent["G"].le(0.5)],
        ["0", "(0,10%]", "(10%,50%]"],
        default=">50%",
    )
    categories = []
    for label in ("0", "(0,10%]", "(10%,50%]", ">50%"):
        h, r = (historical.loc[labels == label], recent.loc[labels == label])
        for metric in REPO_METRICS:
            for method in ("pooled", "repository_mean"):
                hist = (
                    float(np.average(h[metric], weights=h["n"]))
                    if method == "pooled" and len(h)
                    else h[metric].mean()
                )
                rec = (
                    float(np.average(r[metric], weights=r["n"]))
                    if method == "pooled" and len(r)
                    else r[metric].mean()
                )
                categories.append(
                    dict(
                        group=label,
                        method=method,
                        metric=metric,
                        repositories=len(r),
                        historical_newcomers=int(h["n"].sum()),
                        recent_newcomers=int(r["n"].sum()),
                        increase_pct=pct(r["n"].sum() - h["n"].sum(), h["n"].sum()),
                        historical_pct=100 * hist,
                        recent_pct=100 * rec,
                        difference_pp=100 * (rec - hist),
                    )
                )
    report.table("rq1_repository_groups", categories)


def profiles_and_models(report, df, models):
    recent = df[df["recent"] == 1]
    bands = {
        "NoPrior": df["NoPrior"].astype(int).astype(str),
        "prior_merged": pd.cut(
            df["prior_merged_prs"], [-0.1, 0, 9, np.inf], labels=["0", "1–9", "≥10"]
        ).astype("string"),
        "account_age": pd.cut(
            df["account_age_days"],
            [-0.1, 365, 1825, np.inf],
            labels=["<1 year", "1–5 years", ">5 years"],
            right=False,
        ).astype("string"),
        "agent": df["agent"].map({0: "0", 1: "1"}).fillna("unknown"),
    }
    bands["account_age"] = bands["account_age"].mask(df["account_age_days"] == 1825, "1–5 years")
    descriptions = []
    for field, series in bands.items():
        data = (
            df.assign(stratum=series.fillna("unknown"))
            if field != "agent"
            else recent.assign(stratum=series)
        )
        for key, g in groups(data, ("cohort", "stratum")):
            descriptions.append(
                dict(
                    variable=field,
                    **key,
                    denominator=len(g),
                    **proportions(g, ["H", "G", "H_T", "H_24h", *(f"config_{i}" for i in range(1, 6))]),
                )
            )
    report.table("rq1_newcomer_groups", descriptions)
    base = ["NoPrior", "log_prior_prs", "log_prior_merged_prs", "log_account_age_days"]
    inter = [k + "_x_recent" for k in base]
    data = df.assign(**{key: df[k] * df["recent"] for key, k in zip(inter, base)})
    contrasts = {}
    for k, v in zip(base, inter):
        contrasts[k + "_historical"] = {k: 1}
        contrasts[k + "_recent"] = {k: 1, v: 1}
        contrasts[k + "_interaction"] = {v: 1}
    models.record(
        "rq1_prior_experience_change",
        "OLS_interaction",
        "cohorts",
        data,
        "H",
        base + inter,
        [("repo_id", "cohort"), ("quarter",)],
        contrasts=contrasts,
    )
    report.table("rq1_prior_experience_change", models.for_table("rq1_prior_experience_change"))
    models.agent_models(
        "rq1_agent_difference",
        recent,
        ["H", "G", "config_3", "H_T", "H_T3", "H_S", "G_T", "B_P", "H_24h", "model_state_merged"],
    )
    agent_rows = models.for_table("rq1_agent_difference")
    reach = [row for row in agent_rows if row["outcome"] in ("H", "G") and row["term"] == "agent"]
    adjusted = false_discovery_control([row["p"] for row in reach], method="bh")
    for row, value in zip(reach, adjusted):
        row["p_BH"] = float(value)
    report.table("rq1_agent_difference", agent_rows)


def bot_accounts(report, bot):
    top = []
    for s in ("G", "B"):
        names = sorted((k for k in bot if k[0] == s), key=lambda k: (-len(bot[k]["first"]), k[1]))[:20]
        for rank, key in enumerate(names, 1):
            meta = bot[key]
            max_labels = sorted(meta["bits"], key=lambda k: (-meta["bits"][k], k))
            top.append(
                dict(
                    source=s,
                    rank=rank,
                    account=key[1],
                    repos=len(meta["repo"]),
                    newcomers=len(meta["first"]),
                    units=meta["units"],
                    first_quarter=min(meta["quarter"]),
                    median_first_hours=median(meta["first"]),
                    T_units=meta["t"],
                    T_pct=pct(meta["t"], meta["units"]),
                    highest_label=max_labels[0] if s == "B" else None,
                    highest_label_pct=pct(meta["bits"][max_labels[0]], meta["units"])
                    if s == "B"
                    else None,
                )
            )
    report.table("rq1_bot_accounts", top)


def period_models(report, df, models):
    models.m1(
        "rq1_period_models",
        df,
        [
            "answered",
            "H",
            "G",
            "B",
            *(f"config_{i}" for i in range(1, 6)),
            *(f"model_state_{s}" for s in STATES if s != "unknown"),
            "state_unknown",
            *(s + "_24h" for s in ENDPOINTS),
        ],
    )
    report.table("rq1_period_models", models.for_table("rq1_period_models"))


def export_reach_changes(rows):
    """Adjust the seven period comparisons in Figure 3 as one family."""
    outcomes = ("answered", "H", "G", "B", "any_24h", "H_or_G_24h", "H_24h")
    selected = {}
    for row in rows:
        key = row["outcome"]
        if key not in outcomes or row["specification"] != "M1" or row["term"] != "recent":
            continue
        if key in selected or row["model_status"] != "ok" or row["p"] is None:
            raise ValueError(f"Expected one valid period estimate for {key}")
        selected[key] = row
    if set(selected) != set(outcomes):
        raise ValueError(f"Missing period estimates: {sorted(set(outcomes) - selected.keys())}")

    estimates = [selected[key] for key in outcomes]
    adjusted = false_discovery_control([row["p"] for row in estimates], method="bh")
    # Only p-values are adjusted. The original intervals are in probability units.
    changes = [
        {
            "Outcome": row["outcome"],
            "Change (pp)": f"{100 * row['coefficient']:+.1f}",
            "95% CI low": f"{100 * row['CI95_low']:.1f}",
            "95% CI high": f"{100 * row['CI95_high']:.1f}",
            "p": row["p"],
            "p_BH": value,
        }
        for row, value in zip(estimates, adjusted)
    ]
    write_csv("rq1_change.csv", changes)


def main():
    frame = load()
    report = Report()
    models = Models()
    coverage(report, frame)
    repo_accounts, accounts, pairs, bot = unit_accounts()
    actor_volume(report, frame, repo_accounts, accounts, pairs)
    state_and_latency(report, frame)
    repository_tables(report, frame)
    profiles_and_models(report, frame, models)
    bot_accounts(report, bot)
    period_models(report, frame, models)
    export_reach_changes(models.for_table("rq1_period_models"))


if __name__ == "__main__":
    main()
