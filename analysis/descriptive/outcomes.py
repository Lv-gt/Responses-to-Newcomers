from tables_common import pq, OUT, np, pd, newcomer_file, write_csv

data = pq.read_table(
    newcomer_file(),
    columns=[
        "pr_id",
        "cohort",
        "H",
        "G",
        "state31",
        "merged_actor_class",
        "agent",
        "Y_all",
        "Y_clean",
    ],
).to_pandas()
idx = pd.read_csv(OUT.parents[1] / "data/panel_index.csv", dtype={"pr_id": str}).sort_values("index")
data = data.set_index("pr_id").loc[idx.pr_id]
daily = np.load(OUT.parent / "rq3/daily_events.npy", mmap_mode="r")
data["first_week"] = daily[:, :7].sum(axis=1)
d = data[data.cohort.eq("recent")]
merged = d[d.state31.eq("merged")]

write_csv("rq3_merged_first_prs.csv", [
    dict(human_response_share=merged.H.mean(), merged_by=actor, merged_prs=count)
    for actor, count in merged.merged_actor_class.value_counts(dropna=False).items()
])
states = pd.crosstab([d.H, d.G], d.state31, normalize="index")
write_csv("rq3_first_pr_state.csv", states.reset_index().to_dict("records"))
by_agent = d.groupby("agent")
summary = pd.DataFrame({
    "mean_subsequent_prs": by_agent.Y_all.mean(),
    "first_week_share": by_agent.first_week.sum() / by_agent.Y_all.sum(),
})
write_csv("rq3_subsequent_prs_by_agent.csv", summary.reset_index().to_dict("records"))
write_csv("rq3_subsequent_prs.csv", [dict(total=d.Y_all.sum(), excluding_repeats=d.Y_clean.sum())])
