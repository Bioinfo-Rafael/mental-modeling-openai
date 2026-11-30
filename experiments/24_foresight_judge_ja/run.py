"""Local, round-based judge of Experiment 20 Japanese narratives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "experiments/20_foresight_LAG/results/foresight_short_v1"
XAVIER_YAML = ROOT.parent / "mtd-rl-xavier/configs/evaluation/judge.yaml"
RESULTS = HERE / "results"
SOURCE_MODELS = {
    "sol": "gpt-5.6-sol",
    "terra": "gpt-5.6-terra",
    "luna": "gpt-5.6-luna",
}
ROUND_ONE_MODEL = "gpt-6.2-astra"
AIRCRAFT = ("A0100", "A0200")
KIND_NOTE = "start, change, request (all criteria requested; Experiment 20 has no such event kind)"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def append_jsonl(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rubric_text(criterion: dict) -> str:
    notes = (
        ["conditional: not_applicable allowed"] if criterion.get("conditional") else []
    )
    if criterion.get("may_use_future"):
        notes.append("may use FUTURE")
    lines = [f"- [{criterion['id']}] ({'; '.join(notes)}) {criterion['text']}"]
    if criterion.get("guidance"):
        lines.append(criterion["guidance"])
    lines += [
        f'  "{score}": {criterion["levels"][score]}'
        for score in ("5", "4", "3", "2", "1")
    ]
    lines += [
        f"  {key}: {criterion[key]}"
        for key in ("cannot_judge", "not_applicable")
        if key in criterion
    ]
    return "\n".join(lines)


def trajectory(window: dict) -> str:
    """All 61 recorded steps and all aircraft, with bounded numeric precision."""
    lines = []
    for block in window["blocks"]:
        entities = []
        for entity in block["entities"]:
            if entity["entity_type"] != "aircraft":
                continue
            entities.append(
                {
                    "id": entity["object_id"],
                    "alive": entity["alive"],
                    "state_valid": entity["state_valid"],
                    "state": [
                        round(x, 5) if isinstance(x, (int, float)) else x
                        for x in entity["state"]
                    ]
                    if entity["state"] is not None
                    else None,
                    "action": entity["action"],
                    "missiles_remaining": entity["missiles_remaining"],
                }
            )
        lines.append(
            json.dumps(
                {
                    "step": block["step"],
                    "time_s": block["time_s"],
                    "aircraft": entities,
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)


def make_request(
    record: dict, response: dict, window: dict | None, config: dict,
    judge_model: str = ROUND_ONE_MODEL,
) -> dict:
    criterion_ids = [c["id"] for c in config["criteria"]]
    if len(criterion_ids) != len(set(criterion_ids)) or not criterion_ids:
        raise ValueError("criterion IDs must be unique and nonempty")
    if window is not None and (
        window["target_start_step"] != response["target_interval"][0]
        or window["target_end_step"] != response["target_interval"][1]
    ):
        raise ValueError(f"target interval mismatch: {record['sample_id']}")
    rating_rule = config["prompt"]["rating_rule"].format_map(
        {"rationale_language": config["rationale_language"]}
    )
    system = config["prompt"]["system"].format_map(
        {"rating_rule": rating_rule, "rationale_language": config["rationale_language"]}
    )
    target = record["aircraft_id"]
    values = {
        "intent": json.dumps(record["japanese"], ensure_ascii=False),
        "criteria": "\n".join(rubric_text(c) for c in config["criteria"]),
        "scale": ", ".join(json.dumps(v) for v in config["scale"]["values"]),
        "cannot_judge": config["scale"]["cannot_judge"],
        "not_applicable": config["scale"].get("not_applicable", ""),
        "rating_rule": rating_rule,
    }
    if window is not None:
        values.update({
            "target": f"aircraft {target}; retrospective interval [{window['target_start_step']}, {window['target_end_step']}]",
            "target_aircraft": target,
            "step": window["target_end_step"],
            "time_s": window["target_end_time_s"],
            "kinds": KIND_NOTE,
            "instructions": "- none provided in Experiment 20 window",
            "alarms": "- none provided in Experiment 20 window",
            "question": "- none; this is a retrospective interval description",
            "previous_translation": "- none provided",
            "trajectory": trajectory(window),
            "evidence": "- none provided; Experiment 20 output is one narrative per aircraft",
            "timeline": "- none provided; one description covers the full target interval",
            "future": "\n\n## EXPERIMENT 20 SCOPE\nThe description was written after observing through the target interval's end. There is no recorded FUTURE block after that endpoint. Criteria about real-time change, requests, or response time may lack applicable records.\n",
        })
    user = config["prompt"]["user"].format_map(values)
    judgements = [*config["scale"]["values"], "cannot_judge"]
    if any(c.get("conditional") for c in config["criteria"]):
        judgements.append("not_applicable")
    item_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "criterion_id": {"type": "string", "enum": criterion_ids},
            "rationale": {"type": "string"},
            "judgement": {
                "type": "string",
                "enum": judgements,
            },
        },
        "required": ["criterion_id", "rationale", "judgement"],
    }
    body = {
        "model": judge_model,
        "instructions": system,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": user}]}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": f"verdict_{config['rubric_version']}",
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "criteria": {
                            "type": "array",
                            "items": item_schema,
                            "minItems": len(criterion_ids),
                            "maxItems": len(criterion_ids),
                        }
                    },
                    "required": ["criteria"],
                },
                "strict": True,
            }
        },
        "reasoning": {"effort": config["model"].get("reasoning_effort", "medium")},
        "max_output_tokens": config["model"].get("max_output_tokens", 25000),
        "store": False,
    }
    return {
        "query_id": record["query_id"],
        "sample_id": record["sample_id"],
        "aircraft_id": target,
        "interval": response["target_interval"],
        "translation_sha256": record["source_sha256"],
        "criterion_ids": criterion_ids,
        "body": body,
    }


def round_directory(round_no: int, source_model: str = "sol") -> Path:
    prefix = f"{source_model}_n+30_A0100_A0200_"
    name = f"round_{round_no:03d}"
    existing = list(RESULTS.glob(f"{prefix}*/{name}/judge.yaml"))
    if len(existing) > 1:
        raise ValueError(f"multiple snapshots found for {source_model} {name}")
    if existing:
        return existing[0].parent
    judge = "astra" if round_no == 1 else yaml.safe_load(
        (HERE / "configs/working_judge.yaml").read_text(encoding="utf-8")
    )["model"]["name"]
    return RESULTS / f"{prefix}{judge}" / name


def plan(round_no: int, source_model: str = "sol") -> Path:
    directory = round_directory(round_no, source_model)
    model_name = SOURCE_MODELS[source_model]
    snapshot = directory / "judge.yaml"
    if snapshot.exists():
        raise ValueError(f"round already planned: {directory}")
    source_config = (
        XAVIER_YAML if round_no == 1 else HERE / "configs/working_judge.yaml"
    )
    if not source_config.is_file():
        raise FileNotFoundError(source_config)
    config_bytes = source_config.read_bytes()
    config = yaml.safe_load(config_bytes)
    judge_model = ROUND_ONE_MODEL if round_no == 1 else config["model"]["name"]
    narrative_only = config.get("input_scope") == "narrative_only"
    translations_path = SOURCE / "report/translations_ja.json"
    responses_path = SOURCE / "report/responses.json"
    translations = read_json(translations_path)["records"]
    responses = read_json(responses_path)
    by_query = {x["query_id"]: x for x in responses}
    selected = sorted(
        (
            x
            for x in translations
            if x["model"] == model_name
            and x["sample_id"].endswith("_n+30")
            and x["aircraft_id"] in AIRCRAFT
        ),
        key=lambda x: (int(x["sample_id"].split("_")[0][1:]), x["aircraft_id"]),
    )
    if (
        len(selected) != 12
        or len({(x["query_id"], x["aircraft_id"]) for x in selected}) != 12
    ):
        raise ValueError(
            f"{model_name}: expected 12 distinct Japanese narratives, found {len(selected)}"
        )
    requests = []
    for record in selected:
        response = by_query[record["query_id"]]
        if (
            response["status"] != "valid"
            or response["condition_id"] != f"{model_name}/n+30"
        ):
            raise ValueError(f"unexpected source response: {record['query_id']}")
        window = None
        if not narrative_only:
            window = read_json(SOURCE / "windows" / f"{record['sample_id']}.json")
            if len(window["blocks"]) != 61:
                raise ValueError(f"expected 61 recorded steps: {record['sample_id']}")
        requests.append(make_request(record, response, window, config, judge_model))
    directory.mkdir(parents=True, exist_ok=True)
    with snapshot.open("xb") as out:
        out.write(config_bytes)
    manifest = {
        "round": round_no,
        "model": judge_model,
        "source_model": model_name,
        "source_config": str(source_config),
        "config_sha256": digest(snapshot),
        "translations_sha256": digest(translations_path),
        "responses_sha256": digest(responses_path),
        "requests": len(requests),
        "criteria_per_request": len(config["criteria"]),
        "scope": f"Japanese {model_name} n+30 narratives, six intervals, A0100 and A0200; all recorded steps",
        "limitation": "Xavier pilot-5 criteria assume start/change/request at a point; Experiment 20 is retrospective over an interval.",
    }
    write_json(directory / "preview.json", requests)
    manifest.update(
        rubric_version=config["rubric_version"],
        criterion_ids=[criterion["id"] for criterion in config["criteria"]],
        preview_sha256=digest(directory / "preview.json"),
    )
    if narrative_only:
        manifest.update(
            scope=f"Japanese {model_name} n+30 narratives, six intervals, A0100 and A0200; narrative only",
            limitation="Descriptive specificity and internal coherence. Scores do not establish agreement with a trajectory or an actual intention."
            + (" Change reason is conditional on a stated transition." if "contribution.change_reason" in manifest["criterion_ids"] else ""),
        )
    write_json(directory / "manifest.json", manifest)
    with (directory / "dry_run.txt").open("w", encoding="utf-8") as out:
        out.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n\n")
        for index, item in enumerate(requests, 1):
            out.write(
                f"{'=' * 80}\nREQUEST {index}: {item['sample_id']} {item['aircraft_id']}\n"
            )
            out.write(f"MODEL: {judge_model}\nCRITERIA: {', '.join(item['criterion_ids'])}\n")
            out.write("\nSYSTEM PROMPT\n" + item["body"]["instructions"] + "\n")
            out.write(
                "\nUSER PROMPT\n"
                + item["body"]["input"][0]["content"][0]["text"]
                + "\n"
            )
    working = HERE / "configs/working_judge.yaml"
    working.parent.mkdir(exist_ok=True)
    if round_no == 1 and not working.exists():
        working.write_bytes(snapshot.read_bytes())
    print(
        json.dumps(
            {
                "status": "planned",
                "directory": str(directory),
                "requests": len(requests),
                "criteria_per_request": len(config["criteria"]),
                "dry_run": str(directory / "dry_run.txt"),
            },
            ensure_ascii=False,
        )
    )
    return directory


def jsonl(path: Path) -> list[dict]:
    return (
        [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if path.exists()
        else []
    )


def status(round_no: int, source_model: str = "sol") -> None:
    directory = round_directory(round_no, source_model)
    preview = read_json(directory / "preview.json")
    results = jsonl(directory / "results.jsonl")
    state = (
        read_json(directory / "batch_state.json")
        if (directory / "batch_state.json").exists()
        else {}
    )
    remote = (
        read_json(directory / "batch_status.json")
        if (directory / "batch_status.json").exists()
        else {}
    )
    collected = (
        read_json(directory / "collection_status.json")
        if (directory / "collection_status.json").exists()
        else {}
    )
    print(
        json.dumps(
            {
                "round": round_no,
                "source_model": SOURCE_MODELS[source_model],
                "planned": len(preview),
                "batch_id": state.get("batch_id"),
                "batch_status": remote.get("status", state.get("status")),
                "request_counts": remote.get("request_counts"),
                "valid_requests": collected.get("valid_requests"),
                "criterion_results": len(results),
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("plan", "batch-submit", "batch-poll", "status")
    )
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument(
        "--source-model",
        choices=[*SOURCE_MODELS, "all"],
        default="sol",
        help="model that generated the narratives, or all three (default: sol)",
    )
    parser.add_argument(
        "--interval", type=int, default=60, help="batch polling interval in seconds"
    )
    args = parser.parse_args()
    if args.round < 1:
        parser.error("--round must be positive")
    if args.interval < 1:
        parser.error("--interval must be positive")
    try:
        models = list(SOURCE_MODELS) if args.source_model == "all" else [args.source_model]
        if args.command in ("plan", "status"):
            for source_model in models:
                (plan if args.command == "plan" else status)(args.round, source_model)
        else:
            from batch import poll, submit, checked_plan

            if args.command == "batch-submit":
                for source_model in models:
                    checked_plan(round_directory(args.round, source_model))
                for source_model in models:
                    submit(args.round, source_model)
            else:
                with ThreadPoolExecutor(max_workers=len(models)) as pool:
                    jobs = [pool.submit(poll, args.round, args.interval, m) for m in models]
                    for job in jobs:
                        job.result()
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
