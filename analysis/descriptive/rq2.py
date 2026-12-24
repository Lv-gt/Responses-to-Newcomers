from collections import Counter, defaultdict

import re

from scipy.stats import false_discovery_control

from tables_common import (
    RESULTS,
    COHORTS,
    SUBJECTS,
    LABELS,
    SUPPORTS,
    np,
    pct,
    sure_float,
    csv_rows,
    Report,
    groups,
    proportions,
    load,
    units,
    Models,
)

CONTENTS = ("T", "T1", "T2", "T3", "P", "S")


def content_profiles(df, axes):
    out = []
    for key, g in groups(df, axes):
        for s in ("H", "G", "B"):
            exposed = g[g[s]]
            kinds = exposed[[f"{s}_{t}" for t in ("T", "P", "S")]].sum(axis=1)
            out.append(
                dict(
                    **key,
                    actor=s,
                    group_newcomers=len(g),
                    denominator=len(exposed),
                    **proportions(exposed, [f"{s}_{t}" for t in SUPPORTS]),
                    **{
                        f"support_types_{i}_{suffix}": int(kinds.eq(i).sum())
                        if suffix == "n"
                        else pct(kinds.eq(i).sum(), len(exposed))
                        for i in range(4)
                        for suffix in ("n", "pct")
                    },
                )
            )
    return out


def labels_by_source(df, axis, labels):
    rows = []
    for key, g in groups(df, axis):
        for label in labels:
            sources = [g[f"{src}_{label}"].to_numpy(dtype=np.int8) for src in ("H", "G", "B")]
            code = 4 * sources[0] + 2 * sources[1] + sources[2]
            n = np.bincount(code, minlength=8)
            supported = int(len(g) - n[0])
            names = {4: "only_H", 2: "only_G", 1: "only_B", 6: "H_G", 5: "H_B", 3: "G_B", 7: "H_G_B"}
            combinations = {names[k]: int(n[k]) for k in names}
            combinations.update(
                H_only=int(n[4]), automated_only=int(n[1:4].sum()), both=int(n[5:].sum())
            )
            for source, count in combinations.items():
                rows.append(
                    dict(
                        **key,
                        label=label,
                        source=source,
                        n=count,
                        all_newcomers=len(g),
                        supported=supported,
                        supported_pct=pct(supported, len(g)),
                        pct_all=pct(count, len(g)),
                        pct_supported=pct(count, supported),
                    )
                )
    return rows


def counters():
    return dict(rows=0, scores=Counter(), combined=0, zeros=Counter())


def units_content(report, df):
    detail = defaultdict(counters)
    reviews = Counter()
    reviewers = Counter()
    genai_top = [r["account"] for r in csv_rows(RESULTS / "rq1_bot_accounts.csv") if r["source"] == "G"]
    expressions = {}
    for login in genai_top:
        for term in {login, login.replace("-", " ")}:
            expressions.setdefault(term.casefold(), login)
    for login, brand in (
        ("coderabbitai", "CodeRabbit"),
        ("greptile-apps", "Greptile"),
        ("sourcery-ai", "Sourcery"),
        ("qodo-code-review", "Qodo"),
        ("gemini-code-assist", "Gemini"),
        ("bito-code-review", "Bito"),
        ("cubic-dev-ai", "Cubic Dev AI"),
        ("pr-agent", "PR Agent"),
    ):
        if login in genai_top:
            expressions.setdefault(brand.casefold(), login)
    pattern = re.compile(
        "(?<![\\w-])(?:"
        + "|".join(map(re.escape, sorted(expressions, key=lambda v: (-len(v), v))))
        + ")(?![\\w-])",
        re.I,
    )
    matches = Counter()
    mention_prs = defaultdict(set)
    for row in units():
        c, pid = row["cohort"], row["pr_id"]
        chosen = [u for u in row["units"]]
        have_g = any((u["source"] == "G" for u in chosen))
        review_set = set()
        for u in chosen:
            s = u["source"]
            one = detail[c, s]
            one["rows"] += 1
            one["combined"] += u["body_chars"] + u["inline_chars"]
            bits = u["bits"]
            for j, label in enumerate(LABELS):
                one["scores"][label] += bool(bits & 1 << j)
            if bits == 0:
                one["zeros"]["rule_zero" if u["rule_zero"] else "luna_zero"] += 1
            if u["review"]:
                reviews[c, s, u["state"]] += 1
                review_set.add((s, u["state"]))
                review_set.add((s, "any_review"))
            if s == "H":
                plain = u["human_body"] or ""
                matched = pattern.search(plain)
                if matched:
                    matches[have_g] += 1
                    mention_prs[have_g].add(pid)
        for s, state in review_set:
            reviewers[c, s, state] += 1
    unit_rows = []
    reviews_rows = []
    for c in COHORTS:
        g = df[df["cohort"] == c]
        all_chars = sum((detail[c, s]["combined"] for s in SUBJECTS))
        for s in SUBJECTS:
            obj = detail[c, s]
            subt = g[g[s]]
            n = obj["rows"]
            zero = obj["zeros"]["rule_zero"] + obj["zeros"]["luna_zero"]
            row = dict(
                cohort=c,
                actor=s,
                units=n,
                responded_newcomers=len(subt),
                mean_units_per_responded=sure_float(subt[f"{s}_n"].mean()),
                median_units_per_responded=sure_float(subt[f"{s}_n"].median()),
                chars_body_and_retained_inline=obj["combined"],
                all_chars=all_chars,
                chars_pct=pct(obj["combined"], all_chars),
                no_label_n=zero,
                no_label_pct=pct(zero, n),
                **{
                    f"{k}_{tail}": obj["zeros"][k] if tail == "n" else pct(obj["zeros"][k], n)
                    for k in ("rule_zero", "luna_zero")
                    for tail in ("n", "pct")
                },
            )
            row.update({k + "_pct": pct(obj["scores"][k], n) for k in LABELS})
            unit_rows.append(row)
            if s != "U":
                for state in ("APPROVED", "CHANGES_REQUESTED", "COMMENTED", "any_review"):
                    total = (
                        sum((v for (cc, ss, st), v in reviews.items() if cc == c and ss == s))
                        if state == "any_review"
                        else reviews[c, s, state]
                    )
                    count = reviewers[c, s, state]
                    reviews_rows.append(
                        dict(
                            cohort=c,
                            actor=s,
                            review_state=state,
                            units=total,
                            newcomers_with_review=count,
                            all_newcomers=len(g),
                            pct_newcomers=pct(count, len(g)),
                        )
                    )
    report.table("rq2_response_text", unit_rows)
    report.table("rq2_review_verdicts", reviews_rows)
    wordlist = [dict(term=k, reference_account=v) for k, v in sorted(expressions.items())]
    report.table("rq2_reviewer_names", wordlist)
    rows = []
    for flag, g in df.groupby("G"):
        n = int(g["H_n"].sum())
        with_h = int(g["H"].sum())
        rows.append(
            dict(
                G=int(flag),
                matched_units=matches[flag],
                human_units=n,
                human_unit_match_pct=pct(matches[flag], n),
                matched_newcomers=len(mention_prs[flag]),
                newcomers=len(g),
                newcomers_with_H=with_h,
                matched_newcomer_pct=pct(len(mention_prs[flag]), len(g)),
            )
        )
    report.table("rq2_name_mentions_by_genai_response", rows)

    # Section 5.4 uses the same focal-period group as the response-order analysis.
    both = df.loc[(df["recent"] == 1) & df["H"] & df["G"], "pr_id"]
    matched = int(both.isin(mention_prs[True]).sum())
    report.table(
        "rq2_name_mentions_among_both",
        [
            dict(
                cohort="recent",
                H_and_G=len(both),
                matched_newcomers=matched,
                matched_newcomer_pct=pct(matched, len(both)),
            )
        ],
    )


def decomposition(report, df, models):
    result = []
    historical = df[df["cohort"] == "historical"]
    recent = df[df["cohort"] == "recent"]
    for source, labels in (
        ("H", ("T", "T1", "T2", "T12", "T3", "P", "S", "none")),
        ("B", ("T", "P", "S", "none")),
    ):
        hcover = historical[source].mean()
        rcover = recent[source].mean()
        for label in labels:
            y = f"{source}_{label}"
            h = historical[y].mean()
            r = recent[y].mean()
            h_cond = h / hcover
            r_cond = r / rcover
            effect = (rcover - hcover) * (h_cond + r_cond) / 2
            change = (r_cond - h_cond) * (hcover + rcover) / 2
            result.append(
                dict(
                    source=source,
                    label=label,
                    historical_n=int(historical[y].sum()),
                    recent_n=int(recent[y].sum()),
                    historical_denominator=len(historical),
                    recent_denominator=len(recent),
                    historical_responded=int(historical[source].sum()),
                    recent_responded=int(recent[source].sum()),
                    historical_pct=100 * h,
                    recent_pct=100 * r,
                    historical_given_response_pct=100 * h_cond,
                    recent_given_response_pct=100 * r_cond,
                    change_pp=100 * (r - h),
                    coverage_pp=100 * effect,
                    content_pp=100 * change,
                )
            )
            models.m1("rq2_support_change_models", df, [y], f"{source}:all")
            models.m1("rq2_support_change_models", df[df[source]], [y], f"{source}:responded")
    report.table("rq2_reach_content", result)


def human_depth(report, df):
    h = df[df["H"]]
    rows = []
    for key, g in groups(h, ("cohort",)):
        hn = int(g["H_T"].sum())
        t3 = int(g["H_T3"].sum())
        rows.append(
            dict(
                **key,
                denominator=len(g),
                human_units_mean=g["H_n"].mean(),
                human_units_median=g["H_n"].median(),
                human_accounts_mean=g["H_distinct"].mean(),
                two_plus_n=int(g["H_2plus"].sum()),
                two_plus_pct=pct(g["H_2plus"].sum(), len(g)),
                span_hours_median=g["human_span_hours"].median(),
                T3_n=t3,
                received_H_T=hn,
                T3_among_T_pct=pct(t3, hn),
            )
        )
    report.table("rq2_human_responses", rows)
    recent = h[h["recent"] == 1]
    both = recent[recent["G"]]
    delays = both["H_first_hours"] - both["G_first_hours"]
    n = int(delays.gt(0).sum())
    report.table(
        "rq2_response_order",
        [
            dict(
                H_and_G=len(both),
                G_before_H=n,
                percentage=pct(n, len(both)),
                time_ties=int(delays.eq(0).sum()),
                median_H_minus_G_hours=delays.median(),
                median_gap_when_G_first_hours=delays[delays > 0].median(),
            )
        ],
    )


def main():
    df = load()
    report = Report()
    models = Models()
    report.table("rq2_support_by_responder", content_profiles(df, ("cohort",)))
    units_content(report, df)
    rows = labels_by_source(df, ("cohort",), CONTENTS)
    report.table("rq2_support_sources", rows)
    report.table("rq2_technical_support_by_quarter", labels_by_source(df, ("quarter",), ("T",)))
    outcomes = []
    for key, g in groups(df, ("cohort",)):
        fields = {
            "no_any_support": ~g["any_support"],
            "no_human_support": ~(g["H_T"] | g["H_P"] | g["H_S"]),
            "no_technical": ~g["any_T"],
            "automated_only_technical": g["auto_only_T"],
        }
        outcomes.append(
            dict(
                **key,
                denominator=len(g),
                **{
                    k + suffix: int(v.sum()) if suffix == "_n" else pct(v.sum(), len(g))
                    for k, v in fields.items()
                    for suffix in ("_n", "_pct")
                },
            )
        )
    report.table("rq2_support_coverage", outcomes)
    recent = df[df["recent"] == 1].copy()
    recent["agent_group"] = recent["agent"].map({0: "0", 1: "1"}).fillna("unknown")
    decomposition(report, df, models)
    human_depth(report, df)
    report.table("rq2_support_by_agent_status", content_profiles(recent, ("agent_group",)))
    report.table("rq2_technical_sources_by_agent_status", labels_by_source(recent, ("agent_group",), ("T",)))
    models.m1("rq2_technical_and_bot_support_change", df, ["any_T", "auto_only_T", "B_T", "B_P", "B_S", "G_T"])
    support = models.for_table("rq2_support_change_models")
    technical = models.for_table("rq2_technical_and_bot_support_change")
    comparisons = [row for row in support if row["contrast"] == "H:responded"
                   and row["outcome"] in ("H_T", "H_P", "H_S")]
    comparisons.extend(row for row in technical if row["outcome"] in ("any_T", "auto_only_T"))
    for row, p_bh in zip(comparisons, false_discovery_control([row["p"] for row in comparisons], method="bh")):
        row["p_BH"] = float(p_bh)
    report.table("rq2_support_change_models", support)
    report.table("rq2_technical_and_bot_support_change", technical)


if __name__ == "__main__":
    main()
