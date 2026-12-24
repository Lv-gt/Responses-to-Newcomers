import pyarrow.parquet as pq
from tables_common import newcomer_file, write_csv

f = newcomer_file()
n = p = 0
for b in pq.ParquetFile(f).iter_batches(
    columns=["cohort", "units.list.element.source", "units.list.element.bits"], batch_size=4000
):
    for x in b.to_pylist():
        if x["cohort"] != "recent":
            continue
        for r in x["units"]:
            if r["source"] == "B" and r["bits"] & 16:
                n += 1
                p += bool(r["bits"] & 8)
                break
write_csv("rq3_bot_social_support.csv", [
    dict(newcomers=n, with_process=p, with_process_share=p / n if n else None)
])
