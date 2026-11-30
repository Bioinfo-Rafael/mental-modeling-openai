"""Submit, poll, and collect one OpenAI Responses Batch per judge round."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import run as base

TERMINAL = {"completed", "failed", "expired", "cancelled"}


def client():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is not set in this process")
    import openai

    return openai.OpenAI(
        api_key=key, base_url="https://api.openai.com/v1", max_retries=0
    )


def checked_plan(directory: Path) -> list[dict]:
    manifest = base.read_json(directory / "manifest.json")
    for path, expected in (
        (directory / "judge.yaml", manifest["config_sha256"]),
        (base.SOURCE / "report/translations_ja.json", manifest["translations_sha256"]),
        (base.SOURCE / "report/responses.json", manifest["responses_sha256"]),
    ):
        if base.digest(path) != expected:
            raise ValueError(f"input changed after plan: {path}")
    preview = directory / "preview.json"
    if "preview_sha256" in manifest and base.digest(preview) != manifest["preview_sha256"]:
        raise ValueError(f"request bodies changed after plan: {preview}")
    items = base.read_json(preview)
    if len(items) != manifest["requests"]:
        raise ValueError("preview count differs from manifest")
    return items


def request_id(item: dict) -> str:
    return f"{item['query_id']}:{item['aircraft_id']}"


def submit(round_no: int, source_model: str = "sol") -> None:
    directory = base.round_directory(round_no, source_model)
    items = checked_plan(directory)
    state_path = directory / "batch_state.json"
    if state_path.exists():
        state = base.read_json(state_path)
        if state.get("batch_id") and base.digest(directory / "batch_input.jsonl") == state.get("input_sha256"):
            print(json.dumps({"source_model": source_model, "already_submitted": state["batch_id"]}), flush=True)
            return
        raise ValueError(
            f"batch submission already started: {state_path}; inspect it before another submission"
        )
    config = base.read_json(directory / "manifest.json")
    if len(items) > 100:
        raise ValueError("batch exceeds the configured 100-call limit")
    api = client()
    # Reserve this model and round before writing or uploading its Batch input.
    with state_path.open("x", encoding="utf-8") as out:
        json.dump({"phase": "preparing", "round": round_no}, out)
    input_path = directory / "batch_input.jsonl"
    with input_path.open("w", encoding="utf-8") as out:
        for item in items:
            out.write(
                json.dumps(
                    {
                        "custom_id": request_id(item),
                        "method": "POST",
                        "url": "/v1/responses",
                        "body": item["body"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    base.write_json(
        state_path,
        {
            "phase": "uploading",
            "input_sha256": base.digest(input_path),
            "round": round_no,
            "planned": len(items),
            "model": config["model"],
        },
    )
    with input_path.open("rb") as file:
        uploaded = api.files.create(file=file, purpose="batch")
    base.write_json(
        state_path,
        {
            "phase": "creating",
            "input_sha256": base.digest(input_path),
            "round": round_no,
            "planned": len(items),
            "model": config["model"],
            "input_file_id": uploaded.id,
        },
    )
    batch = api.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={
            "experiment": "24_foresight_judge_ja",
            "round": str(round_no),
            "source_model": base.SOURCE_MODELS[source_model],
        },
    )
    base.write_json(
        state_path,
        {
            "phase": "submitted",
            "round": round_no,
            "planned": len(items),
            "model": config["model"],
            "input_sha256": base.digest(input_path),
            "input_file_id": uploaded.id,
            "batch_id": batch.id,
            "status": batch.status,
        },
    )
    print(
        json.dumps(
            {"batch_id": batch.id, "status": batch.status, "planned": len(items)},
            ensure_ascii=False,
        )
    )


def output_text(body: dict) -> str:
    parts = [
        part["text"]
        for item in body.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ]
    if not parts:
        raise ValueError("response has no output_text")
    return "".join(parts)


def collect(directory: Path, batch: object, api: object) -> dict:
    items = checked_plan(directory)
    by_id = {request_id(item): item for item in items}
    for field, filename in (
        ("output_file_id", "batch_output.jsonl"),
        ("error_file_id", "batch_errors.jsonl"),
    ):
        file_id = getattr(batch, field, None)
        path = directory / filename
        if file_id and not path.exists():
            path.write_text(api.files.content(file_id).text, encoding="utf-8")
    outputs = base.jsonl(directory / "batch_output.jsonl")
    errors = base.jsonl(directory / "batch_errors.jsonl")
    config = base.read_json(directory / "manifest.json")
    yaml_config = base.yaml.safe_load(
        (directory / "judge.yaml").read_text(encoding="utf-8")
    )
    seen = set()
    rows = []
    invalid = []
    for line in outputs:
        custom_id = line.get("custom_id")
        if custom_id not in by_id or custom_id in seen:
            invalid.append(
                {"custom_id": custom_id, "error": "unknown or duplicate custom_id"}
            )
            continue
        seen.add(custom_id)
        item = by_id[custom_id]
        response = line.get("response") or {}
        if response.get("status_code") != 200:
            invalid.append({"custom_id": custom_id, "error": response})
            continue
        try:
            verdict = json.loads(output_text(response["body"]))["criteria"]
            ids = [x["criterion_id"] for x in verdict]
            if len(ids) != len(item["criterion_ids"]) or set(ids) != set(
                item["criterion_ids"]
            ):
                raise ValueError("criterion IDs do not match request")
            for answer in verdict:
                criterion = next(
                    x
                    for x in yaml_config["criteria"]
                    if x["id"] == answer["criterion_id"]
                )
                allowed = [*yaml_config["scale"]["values"], "cannot_judge"]
                if criterion.get("conditional"):
                    allowed.append("not_applicable")
                if (
                    answer["judgement"] not in allowed
                    or not str(answer["rationale"]).strip()
                ):
                    raise ValueError(
                        f"invalid judgement/rationale for {answer['criterion_id']}"
                    )
                rows.append(
                    {
                        "request_id": custom_id,
                        "query_id": item["query_id"],
                        "sample_id": item["sample_id"],
                        "aircraft_id": item["aircraft_id"],
                        "interval": item["interval"],
                        "rubric_version": yaml_config["rubric_version"],
                        "config_sha256": config["config_sha256"],
                        "judge_model": config["model"],
                        **answer,
                    }
                )
        except (KeyError, ValueError, TypeError) as exc:
            rows = [x for x in rows if x["request_id"] != custom_id]
            invalid.append({"custom_id": custom_id, "error": str(exc)})
    results_path = directory / "results.jsonl"
    results_path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
        encoding="utf-8",
    )
    report = {
        "batch_id": batch.id,
        "status": batch.status,
        "planned": len(items),
        "response_lines": len(outputs),
        "error_lines": len(errors),
        "valid_requests": len(seen) - len(invalid),
        "criterion_results": len(rows),
        "missing_custom_ids": sorted(
            set(by_id) - seen - {x.get("custom_id") for x in errors}
        ),
        "invalid": invalid,
        "batch_errors": errors,
    }
    base.write_json(directory / "collection_status.json", report)
    return report


def poll(round_no: int, interval_s: int, source_model: str = "sol") -> None:
    directory = base.round_directory(round_no, source_model)
    state_path = directory / "batch_state.json"
    state = base.read_json(state_path)
    batch_id = state.get("batch_id")
    if not batch_id:
        raise ValueError(
            f"batch ID was not recorded: {state_path}; inspect remote batches manually"
        )
    if base.digest(directory / "batch_input.jsonl") != state["input_sha256"]:
        raise ValueError("batch input changed after upload")
    api = client().with_options(max_retries=3)
    while True:
        batch = api.batches.retrieve(batch_id)
        summary = {
            "source_model": source_model,
            "batch_id": batch.id,
            "status": batch.status,
            "request_counts": batch.request_counts.model_dump()
            if batch.request_counts
            else None,
        }
        base.write_json(directory / "batch_status.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if batch.status in TERMINAL:
            report = collect(directory, batch, api)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if (
                batch.status != "completed" or report["batch_errors"] or report["invalid"]
                or report["missing_custom_ids"] or report["valid_requests"] != report["planned"]
            ):
                raise ValueError(f"{source_model}: incomplete Batch; see {directory / 'collection_status.json'}")
            return
        time.sleep(interval_s)
