"""Prepare, submit and collect an OpenAI Responses Batch (as in Experiment 24)."""
from __future__ import annotations

import csv
from getpass import getpass
import hashlib
import json
import time
from collections import Counter
from importlib import import_module

import yaml

from .coordinates import read_tracks
from .inputs import CONFIG, HERE, TRANSLATIONS, ScreenDumper, atomic_text, make_request, points, translation, write_csv

# Reuse Experiment 18's file hashes, atomic JSON writes and per-run lock.
storage = import_module("experiments.18_desicion_LAG.decision_experiment.storage")
TERMINAL = {"completed", "cancelled", "failed", "expired"}


PAIRED = ("text_only", "aircraft_coordinates")


def plan(bundle, directory, condition="text_only", trajectory_root=None):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    revision = yaml.safe_load((CONFIG.parent / "four_items.yaml").read_text(encoding="utf-8"))
    criteria = revision["criteria"]
    cards = {c["id"]: c for c in config["criteria"]}
    config["criteria"] = [cards[cid] for cid in criteria]
    config["quote_fields"] = {cid: fields for cid, fields in criteria.items() if fields}
    rule_ids = {rid for card in config["criteria"] for rid in card["rulings"]}
    config["rulings"] = [rule for rule in config["rulings"] if rule["id"] in rule_ids]
    for rule in config["rulings"]:
        rid = rule["id"]
        if rid in revision["rulings"]:
            rule["rule"] = revision["rulings"][rid]
        if rid == "R7":
            rule["rule"] += "\n" + revision["rulings"]["R7_note"]
    if condition in ("text_only", "paired"):
        config["prompt"] = (CONFIG.parent / "text_only_prompt.txt").read_text(encoding="utf-8").strip()
        if condition == "paired":
            config["coordinates_prompt"] = (CONFIG.parent / "coordinates_prompt.txt").read_text(encoding="utf-8").strip()
    for key in ("prompt", "coordinates_prompt"):
        if key in config:
            config[key] += "\n" + revision["prompt"]
    snapshot = yaml.dump(config, Dumper=ScreenDumper, sort_keys=False, allow_unicode=True, width=120)
    with TRANSLATIONS.open(encoding="utf-8-sig", newline="") as source:
        exported = list(csv.DictReader(source))
    catalog, lines, source_rows = {}, [], []
    tracks = {}
    for ep, e in points(bundle):
        source_rows.append({k: str(v) for k, v in translation(ep, e).items()})
        if not criteria.keys() <= set(e["criteria"]) or criteria.keys() & set(e["future_criteria"]):
            raise ValueError(f"{e['key']}: expected four current criteria")
        e = {**e, "criteria": list(criteria), "future_criteria": []}
        for variant in PAIRED if condition == "paired" else (condition,):
            prompt_config = config
            if variant == "aircraft_coordinates":
                if trajectory_root is None:
                    raise ValueError("Paired planning requires --trajectory-root with the ten scenario directories")
                if ep["id"] not in tracks:
                    tracks[ep["id"]] = read_tracks(trajectory_root, ep)
                prompt_config = {**config, "prompt": config["coordinates_prompt"]}
            request, meta = make_request(prompt_config, ep, e, variant, tracks.get(ep["id"]))
            if condition == "paired":
                request["custom_id"] += ":" + variant
                meta["input_condition"] = variant
            catalog[request["custom_id"]] = meta
            lines.append(json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n")
    if exported != source_rows:
        raise ValueError("translations.csv differs from the screen. Check the bundle and rerun prepare.")
    content = "".join(lines)
    manifest = {
        "model": config["model"]["name"], "rubric_version": config["rubric_version"], "request_unit": "event",
        "input_condition": condition, "criterion_ids": list(criteria), "quote_fields": config["quote_fields"],
        "config_sha256": hashlib.sha256(snapshot.encode()).hexdigest(), "translations_sha256": storage.file_hash(TRANSLATIONS),
        "input_sha256": hashlib.sha256(content.encode()).hexdigest(), "events": len(exported), "requests": catalog,
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        saved = storage.read_json(manifest_path)
        saved.setdefault("input_condition", "screen")
        if saved != manifest:
            raise ValueError("This run has a different plan. Use a new --run-dir.")
        checked_plan(directory)
        return manifest
    atomic_text(directory / "batch_input.jsonl", content)
    atomic_text(directory / "judge.yaml", snapshot)
    storage.write_json(manifest_path, manifest)
    return manifest


def checked_plan(directory):
    manifest = storage.read_json(directory / "manifest.json")
    for name, key in (("batch_input.jsonl", "input_sha256"), ("judge.yaml", "config_sha256")):
        if storage.file_hash(directory / name) != manifest[key]:
            raise ValueError(f"{name} differs from the saved plan")
    inputs = storage.read_jsonl(directory / "batch_input.jsonl")
    catalog = manifest["requests"]
    if len(inputs) != len(catalog) or {r["custom_id"] for r in inputs} != set(catalog):
        raise ValueError("Manifest request IDs differ from the saved API input")
    per_event = manifest.get("request_unit") == "event"
    paired = manifest.get("input_condition") == "paired"
    if per_event and len(catalog) != manifest["events"] * (2 if paired else 1):
        raise ValueError("Expected exactly one request per event")
    for request in inputs:
        meta = catalog[request["custom_id"]]
        # Old runs used an event ID plus a phase suffix. Keep them readable for collection/comparison.
        event_id = meta["event_id"]
        ids = {event_id} if per_event else {event_id + ":recent", event_id + ":followup"}
        if paired:
            if meta["input_condition"] not in PAIRED:
                raise ValueError("Unknown paired input condition")
            ids = {event_id + ":" + meta["input_condition"]}
            if any(event_id + ":" + variant not in catalog for variant in PAIRED):
                raise ValueError(f"Incomplete pair for {event_id}")
        schema = request["body"]["text"]["format"]["schema"]["properties"]
        values = {k: spec["properties"]["judgement"]["enum"] for k, spec in schema.items()}
        if (request["custom_id"] not in ids or values != meta["choices"]
                or request["body"]["model"] != manifest["model"]):
            raise ValueError(f"Manifest does not describe request {request['custom_id']}")
    return manifest


def api_client():
    from openai import OpenAI
    key = getpass("OpenAI APIキー（入力は非表示）: ").strip()
    if not key:
        raise ValueError("APIキーを入力してください")
    return OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0)


def submit(directory, api):
    manifest = checked_plan(directory)
    state_path = directory / "batch_state.json"
    state = storage.read_json(state_path) if state_path.exists() else {}
    if state.get("batch_id"):
        return state
    if state.get("phase") == "creating":
        raise ValueError("Batch creation outcome is unknown. Use batch-poll --batch-id with the existing batch.")
    if not state.get("input_file_id"):
        with (directory / "batch_input.jsonl").open("rb") as f:
            uploaded = api.files.create(file=f, purpose="batch")
        state = {"input_file_id": uploaded.id, "input_sha256": manifest["input_sha256"]}
    state["phase"] = "creating"
    storage.write_json(state_path, state)
    batch = api.batches.create(input_file_id=state["input_file_id"], endpoint="/v1/responses",
                               completion_window="24h", metadata={"experiment": HERE.name})
    state.update(phase="submitted", batch_id=batch.id)
    storage.write_json(state_path, state)
    return state


def verdicts(line, meta, manifest):
    response = line["response"]
    if line.get("error") or not response or response["status_code"] != 200:
        raise ValueError(f"API error: {line.get('error') or response}")
    body = response["body"]
    if body.get("status") != "completed":
        raise ValueError(f"Response was {body.get('status')}: {body.get('incomplete_details')}")
    parts = [part for item in body["output"] if item.get("type") == "message" for part in item["content"]]
    if not parts or any(p["type"] != "output_text" for p in parts):
        raise ValueError("Missing verdict or refusal")
    answers = json.loads("".join(p["text"] for p in parts))
    if not isinstance(answers, dict) or set(answers) != set(meta["choices"]):
        raise ValueError("Returned criterion IDs differ from the request")
    rows = []
    for cid, allowed in meta["choices"].items():
        answer = answers[cid]
        fields = manifest.get("quote_fields", {}).get(cid, [])
        required = {"judgement", "rationale", "quotes"} if fields else {"judgement", "rationale"}
        if (not isinstance(answer, dict) or set(answer) != required
                or answer["judgement"] not in allowed or not isinstance(answer["rationale"], str)
                or not answer["rationale"].strip()):
            raise ValueError(f"Invalid score or rationale: {cid}")
        if fields:
            quotes = answer["quotes"]
            if (not isinstance(quotes, dict) or set(quotes) != set(fields)
                    or any(not isinstance(parts, list) or any(not isinstance(q, str) or not q.strip() for q in parts)
                           for parts in quotes.values())):
                raise ValueError(f"Invalid quotes: {cid}")
        judgement = answer["judgement"]
        rows.append({k: v for k, v in meta.items() if k != "choices"} | {
            "criterion_id": cid, "rubric_version": manifest["rubric_version"], "judge_model": manifest["model"],
            "input_condition": meta.get("input_condition", manifest.get("input_condition", "screen")),
            "judgement": judgement, "score": int(judgement) if judgement.isdigit() else "",
            **({"quotes": json.dumps(answer.get("quotes", {}), ensure_ascii=False)} if "quote_fields" in manifest else {}),
            "rationale": answer["rationale"], "response_id": body.get("id", ""),
        })
    return rows


def collect(directory, batch, api, manifest):
    catalog = manifest["requests"]
    records = []
    for field, name in (("output_file_id", "batch_output.jsonl"), ("error_file_id", "batch_errors.jsonl")):
        file_id = getattr(batch, field, None)
        if file_id:
            dest = directory / name
            if not dest.exists():
                atomic_text(dest, api.files.content(file_id).text)
            records.extend(storage.read_jsonl(dest))
    counts = Counter(row.get("custom_id") for row in records)
    errors = {str(k): "unknown or duplicate custom_id" for k, n in counts.items() if k not in catalog or n != 1}
    by_id = {line["custom_id"]: line for line in records if line.get("custom_id") in catalog}
    rows = []
    for key, meta in catalog.items():
        if key in errors:
            continue
        if key not in by_id:
            errors[key] = "missing response"
            continue
        try:
            rows.extend(verdicts(by_id[key], meta, manifest))
        except (KeyError, TypeError, ValueError) as exc:
            errors[key] = str(exc)
    complete = not errors and batch.status == "completed"
    if rows:
        write_csv(directory / ("judge_scores.csv" if complete else "judge_scores_partial.csv"), rows)
    report = {"batch_id": batch.id, "status": batch.status, "complete": complete,
              "expected_requests": len(catalog), "valid_scores": len(rows), "errors": errors}
    storage.write_json(directory / "collection_status.json", report)
    return report


def poll(directory, api, interval, batch_id=None):
    manifest = checked_plan(directory)
    state_path = directory / "batch_state.json"
    state = storage.read_json(state_path)
    if state["input_sha256"] != manifest["input_sha256"]:
        raise ValueError("Run does not match uploaded input")
    if batch_id and state.get("batch_id") not in (None, batch_id):
        raise ValueError("Another batch is already recorded")
    remote_id = batch_id or state.get("batch_id")
    if not remote_id:
        raise ValueError("Supply the existing --batch-id to recover an interrupted batch submission")
    while True:
        batch = api.batches.retrieve(remote_id)
        if batch.input_file_id != state["input_file_id"] or batch.endpoint != "/v1/responses":
            raise ValueError("Remote batch does not match the uploaded file or endpoint")
        if not state.get("batch_id"):
            state.update(phase="submitted", batch_id=batch.id)
            storage.write_json(state_path, state)
        print(f"{batch.id} {batch.status}", flush=True)
        if batch.status in TERMINAL:
            return collect(directory, batch, api, manifest)
        time.sleep(interval)
