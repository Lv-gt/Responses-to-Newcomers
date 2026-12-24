"""Run a single response coding batch. No request is sent without --run."""
import argparse
import gzip
from itertools import islice
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
CODES = ("T1", "T2", "T3", "P", "S")
INSTRUCTIONS = (
    "Classify supplied text only. No tools, plans, commentary or external information. "
    "Return only the requested labels in the specified format."
)


def object_schema(properties):
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


def request(rows):
    if not 1 <= len(rows) <= 16:
        raise ValueError("Expected 1 to 16 response units")
    ids, slots = {}, {}
    for pos, row in enumerate(rows, 1):
        slot = f"p{pos:02}"
        if not row["unit_id"] or row["unit_id"] in ids.values():
            raise ValueError("Expected distinct response IDs")
        ids[slot] = row["unit_id"]
        slots[slot] = {k: row[k] for k in ("body", "inline")}
    rules = (HERE / "prompt.txt").read_bytes().decode("utf-8-sig")
    prompt = rules + "\n" + json.dumps(slots, ensure_ascii=False, separators=(",", ":"))
    if len(prompt.encode("utf-8")) > 90_000:
        raise ValueError("Request exceeds the batch budget. Use fewer whole responses.")
    labels = object_schema({k: dict(type="integer", enum=[0, 1]) for k in CODES})
    return ids, prompt, object_schema({slot: labels for slot in slots})


def classify(prompt, schema):
    from openai_codex import ApprovalMode, Codex, Sandbox

    with tempfile.TemporaryDirectory() as work, Codex() as client:
        thread = client.thread_start(
            model="gpt-6-luna", sandbox=Sandbox.read_only,
            approval_mode=ApprovalMode.deny_all, cwd=work, ephemeral=True,
            base_instructions=INSTRUCTIONS, config={"web_search": "disabled"},
        )
        result = thread.run(prompt, effort="low", output_schema=schema)
        if getattr(result.status, "value", result.status) != "completed" or result.error:
            raise RuntimeError("The coding request did not complete")
        items = [item.model_dump(mode="json") for item in result.items]
    if any(item["type"] not in ("userMessage", "agentMessage", "reasoning") for item in items):
        raise ValueError("Unexpected tool or message in the response")
    inputs = [item["content"] for item in items if item["type"] == "userMessage"]
    if len(inputs) != 1 or len(inputs[0]) != 1 or inputs[0][0].get("text") != prompt:
        raise ValueError("Request content mismatch")
    answers = [item for item in items if item["type"] == "agentMessage"]
    if not answers or any(item.get("phase") != "final_answer" for item in answers):
        raise ValueError("Expected a final response")
    return json.loads(answers[0]["text"])


def validate(ids, labels):
    if not isinstance(labels, dict) or labels.keys() != ids.keys():
        raise ValueError("Response slots do not match the input")
    records = []
    for slot, unit_id in ids.items():
        values = labels[slot]
        if not isinstance(values, dict) or set(values) != set(CODES) or any(
            type(v) is not int or v not in (0, 1) for v in values.values()
        ):
            raise ValueError(f"Invalid binary labels for {slot}")
        records.append({"unit_id": unit_id, **{k: values[k] for k in CODES}})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prepared JSONL or JSONL.GZ response units")
    parser.add_argument("--count", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--run", action="store_true", help="Send one batch to the model")
    args = parser.parse_args()
    reader = gzip.open if args.input.suffix == ".gz" else open
    with reader(args.input, "rt", encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in islice(f, args.count)]
    ids, prompt, schema = request(rows)
    if not args.run:
        print(f"{len(ids)} responses, {len(prompt.encode('utf-8'))} bytes. No request sent.")
        return
    for record in validate(ids, classify(prompt, schema)):
        print(json.dumps(record))


if __name__ == "__main__":
    main()
