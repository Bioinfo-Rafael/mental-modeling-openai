"""Join the workbook's 全回答 sheet to collected verdicts without exposing labels to the API."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from itertools import combinations

from .batch_judge import PAIRED, checked_plan, storage
from .inputs import write_csv

NUMERIC = {"1", "2", "3", "4", "5"}


def load_humans(workbook, version, slots, criterion_ids=None):
    from openpyxl import load_workbook
    wb = load_workbook(workbook, read_only=True, data_only=True)
    try:
        records = iter(wb["全回答"].values)
        header = next(records)
        rows = [dict(zip(header, record)) for record in records if any(v is not None for v in record)]
    finally:
        wb.close()
    replaced = {(r["rater_id"], r["supersedes"]) for r in rows if r["supersedes"]}
    humans = defaultdict(dict)
    for r in rows:
        if criterion_ids is not None and r["criterion_id"] not in criterion_ids:
            continue
        rater = r["rater_id"]
        if (rater, r["rating_id"]) in replaced:
            continue
        pair = (r["event_id"], r["criterion_id"])
        value = str(r["judgement"])
        if (r["rubric_version"] != version or pair not in slots or value not in slots[pair]["choices"]
                or pair in humans[rater] or not r["rationale"]):
            raise ValueError(f"Invalid, duplicate or unmatched human judgement: {rater} {pair}")
        humans[rater][pair] = {"judgement": value, "rationale": r["rationale"]}
    if not humans or any(values.keys() != slots.keys() for values in humans.values()):
        raise ValueError("The workbook does not cover every planned event/criterion for each rater")
    return humans


def load_judge(directory, manifest, slots):
    report = storage.read_json(directory / "collection_status.json")
    if not report["complete"]:
        raise ValueError("A complete collection is required for comparison")
    conditions = PAIRED if manifest.get("input_condition") == "paired" else (manifest.get("input_condition", "screen"),)
    judges = {condition: {} for condition in conditions}
    with (directory / "judge_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["event_id"], row["criterion_id"])
            condition = row.get("input_condition", "screen")
            if condition not in judges:
                raise ValueError(f"Unknown input condition in scores: {condition}")
            judge = judges[condition]
            if (key not in slots or key in judge or row["judgement"] not in slots[key]["choices"]
                    or row["rubric_version"] != manifest["rubric_version"] or row["judge_model"] != manifest["model"]
                    or not row["rationale"].strip()):
                raise ValueError(f"Unmatched or invalid judge result: {key}")
            judge[key] = row
    if any(judge.keys() != slots.keys() for judge in judges.values()):
        raise ValueError("Judge scores do not cover the planned event/criterion pairs")
    return judges


def metrics(pairs):
    numeric = [(int(a), int(b)) for a, b in pairs if a in NUMERIC and b in NUMERIC]
    n = len(numeric)
    matches = sum(a == b for a, b in numeric)
    left = Counter(a for a, _ in numeric)
    right = Counter(b for _, b in numeric)
    observed = sum((a - b) ** 2 for a, b in numeric)
    expected = sum((a - b) ** 2 * ca * cb for a, ca in left.items() for b, cb in right.items())
    return {
        "pairs": len(pairs), "numeric_pairs": n, "excluded": len(pairs) - n,
        "exact_matches": matches, "exact_rate": matches / n if n else "",
        "quadratic_weighted_kappa": 1 - n * observed / expected if n >= 2 and expected else "",
        "left_not_applicable": sum(a == "not_applicable" for a, _ in pairs),
        "right_not_applicable": sum(b == "not_applicable" for _, b in pairs),
        "left_cannot_judge": sum(a == "cannot_judge" for a, _ in pairs),
        "right_cannot_judge": sum(b == "cannot_judge" for _, b in pairs),
    }


def compare(directory, workbook, human_only=False):
    manifest = checked_plan(directory)
    slots = {(req["event_id"], cid): {"choices": choices, "episode": req["episode"], "aircraft": req["aircraft"],
                                      "step": req["step"], "kind": req["kind"]}
             for req in manifest["requests"].values() for cid, choices in req["choices"].items()}
    human = load_humans(workbook, manifest["rubric_version"], slots, manifest.get("criterion_ids"))
    conditions = PAIRED if manifest.get("input_condition") == "paired" else (manifest.get("input_condition", "screen"),)
    judges = {} if human_only else load_judge(directory, manifest, slots)
    for condition in conditions:
        out = directory / condition if len(conditions) > 1 else directory
        write_comparison(out, manifest["model"], condition, slots, human, judges.get(condition), human_only)
    return len(slots), len(human)


def write_comparison(directory, model, condition, slots, human, judge, human_only):
    groups = defaultdict(list)
    details = []
    raters = sorted(human)
    if human_only and len(raters) < 2:
        raise ValueError("Human agreement requires at least two raters")

    def add(group, left, right, criterion, a, b):
        for label in (criterion, "ALL"):
            groups[group, left, right, label].append((a, b))
            groups[group, "pooled", "pooled", label].append((a, b))

    for key, slot in slots.items():
        event_id, cid = key
        for a, b in combinations(raters, 2):
            add("human_human", a, b, cid, human[a][key]["judgement"], human[b][key]["judgement"])
        if not human_only:
            for rater in raters:
                h, j = human[rater][key], judge[key]
                add("human_judge", rater, model, cid, h["judgement"], j["judgement"])
                numeric = h["judgement"] in NUMERIC and j["judgement"] in NUMERIC
                details.append({
                    "event_id": event_id, "episode": slot["episode"], "aircraft": slot["aircraft"],
                    "step": slot["step"], "kind": slot["kind"], "criterion_id": cid, "rater_id": rater,
                    "judge_input_condition": condition,
                    "human_judgement": h["judgement"], "judge_judgement": j["judgement"],
                    "exact_numeric": int(h["judgement"] == j["judgement"]) if numeric else "",
                    "judge_minus_human": int(j["judgement"]) - int(h["judgement"]) if numeric else "",
                    "human_rationale": h["rationale"], "judge_rationale": j["rationale"],
                })
    summaries = [
        {"comparison": group, "left": left, "right": right, "criterion_id": cid,
         "judge_input_condition": condition if group == "human_judge" else "",
         **metrics(pairs)}
        for (group, left, right, cid), pairs in sorted(groups.items())
    ]
    if details:
        write_csv(directory / "human_judge_pairs.csv", details)
    write_csv(directory / ("human_agreement.csv" if human_only else "agreement.csv"), summaries)
