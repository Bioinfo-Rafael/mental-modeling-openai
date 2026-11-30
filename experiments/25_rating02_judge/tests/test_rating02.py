"""Regressions that would silently change the human/Judge comparison."""
from importlib import import_module
import json
from types import SimpleNamespace

import pytest
import yaml

pkg = "experiments.25_rating02_judge."
inputs = import_module(pkg + "inputs")
batch = import_module(pkg + "batch_judge")
agreement = import_module(pkg + "agreement")


def example(key="test:E01:aircraft:A:1", condition="screen"):
    config = yaml.safe_load(inputs.CONFIG.read_text(encoding="utf-8"))
    episode = {"id": "E01", "step_seconds": 0.2, "series": {
        "steps": 3, "aircraft": {"A": {"altitude": [10, 20, 999]}},
        "launches": [], "distance": {},
    }}
    event = {"key": key, "label": "test", "target": "A", "step": 1,
             "time_s": 0.2, "kinds": ["start"], "instructions": [], "alarms": [], "question": None,
             "previous": None, "output": {"intent": "テスト本文", "evidence": ["テスト根拠"]}, "timeline": [],
             "recent_summary": {}, "window_start": 0, "future": {"cut": "episode_end", "last_step": 2},
             "followup_summary": {"sentinel": "future-only"}, "criteria": ["correctness.start_future", "elements.what_now"],
             "future_criteria": ["correctness.start_future"], "rater_id": "do-not-send", "rationale": "do-not-send"}
    return inputs.make_request(config, episode, event, condition)


def test_text_only_sends_verbatim_intent_and_keeps_all_criteria():
    request, _ = example(condition="text_only")
    screen, _ = example(condition="screen")
    assert request["body"]["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "テスト本文"}]}]
    assert request["body"]["text"]["format"] == screen["body"]["text"]["format"]
    assert "テスト根拠" not in json.dumps(request, ensure_ascii=False)
    assert "future-only" not in json.dumps(request)


def test_one_reply_requires_all_criteria_and_marks_followup_scope():
    request, meta = example()
    body = request["body"]
    assert request["custom_id"] == meta["event_id"]
    assert meta["choices"]["elements.what_now"] == ["1", "2", "3", "4", "5", "cannot_judge"]
    assert body["text"]["format"]["schema"]["required"] == ["elements.what_now", "correctness.start_future"]
    assert "do-not-send" not in json.dumps(request)
    assert body["model"] == "gpt-6.1-sol" and body["text"]["format"]["strict"]
    material = json.loads(body["input"][0]["content"][0]["text"])
    assert material["recent_record"]["aircraft"]["A"]["altitude"] == [10, 20]
    assert material["followup"]["record"]["aircraft"]["A"]["altitude"] == [999]
    assert material["followup"]["allowed_criterion_ids"] == ["correctness.start_future"]
    assert material["output"] == {"intent": "テスト本文", "evidence": ["テスト根拠"]}


def reply(key, answers):
    body = {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps(answers)}]}]}
    return {"custom_id": key, "response": {"status_code": 200, "body": body}}


def test_incomplete_collections_cannot_be_compared(tmp_path):
    requests = [example(), example("test:E02:aircraft:A:1")]
    manifest = {"requests": {r["custom_id"]: m for r, m in requests}, "model": "gpt-6.1-sol",
                "rubric_version": "pilot-5"}
    request, meta = requests[0]
    line = reply(request["custom_id"], {k: {"judgement": "5", "rationale": "テスト"} for k in meta["choices"]})
    remote = SimpleNamespace(id="b", status="completed", output_file_id="out", error_file_id=None)
    api = SimpleNamespace(files=SimpleNamespace(content=lambda _: SimpleNamespace(text=json.dumps(line))))
    report = batch.collect(tmp_path, remote, api, manifest)
    assert not report["complete"] and report["valid_scores"] == 2
    assert (tmp_path / "judge_scores_partial.csv").is_file()
    assert not (tmp_path / "judge_scores.csv").exists()
    with pytest.raises(ValueError, match="complete collection"):
        agreement.load_judge(tmp_path, manifest, {})


@pytest.mark.parametrize("value,reason", [("not_applicable", "test"), ("6", "test"), ("1", " ")])
def test_judge_enforces_screen_answers(value, reason):
    req, meta = example()
    line = reply(req["custom_id"], {cid: {"judgement": value, "rationale": reason} for cid in meta["choices"]})
    with pytest.raises(ValueError, match="Invalid score or rationale"):
        batch.verdicts(line, meta, {"rubric_version": "pilot-5", "model": "gpt-6.1-sol"})


def test_a_missing_criterion_invalidates_the_whole_event():
    req, meta = example()
    line = reply(req["custom_id"], {"elements.what_now": {"judgement": "5", "rationale": "テスト"}})
    with pytest.raises(ValueError, match="criterion IDs"):
        batch.verdicts(line, meta, {"rubric_version": "pilot-5", "model": "gpt-6.1-sol"})


def test_non_numeric_pairs_and_constant_kappa():
    result = agreement.metrics([("1", "1"), ("5", "4"), ("cannot_judge", "5"), ("1", "not_applicable")])
    assert (result["pairs"], result["numeric_pairs"], result["exact_rate"]) == (4, 2, .5)
    assert result["quadratic_weighted_kappa"] == pytest.approx(12 / 13)
    assert result["left_cannot_judge"] == result["right_not_applicable"] == 1
    assert agreement.metrics([("5", "5")] * 3)["quadratic_weighted_kappa"] == ""


@pytest.mark.parametrize("step,first,last", [(0, 0, 100), (125, 25, 225), (245, 145, 250)])
def test_coordinates_include_both_ends_and_respect_screen_followup(step, first, last):
    coordinates = import_module(pkg + "coordinates")
    ep = {"last_step": 250, "step_seconds": 0.2}
    event = {"step": step, "target": "A", "output": {"intent": "本文"},
             "future": {"last_step": min(step + 4, 250)}}
    track = [[0, 0, i] for i in range(251)]
    track[30] = None
    material = coordinates.material(ep, event, {"A": track})
    assert (material["first_step"], material["last_step"]) == (first, last)
    assert material["positions"]["A"] == track[first:last + 1]
    assert material["followup_last_step"] == min(last, step + 4)


def test_paired_results_join_each_condition_to_the_same_human_slot(tmp_path):
    key = ("event1", "criterion1")
    manifest = {"input_condition": "paired", "model": "test", "rubric_version": "1"}
    rows = [{"event_id": key[0], "criterion_id": key[1], "input_condition": condition,
             "judge_model": "test", "rubric_version": "1", "judgement": value, "rationale": "判定理由"}
            for condition, value in zip(batch.PAIRED, ("1", "2"), strict=True)]
    slots = {key: {"choices": ["1", "2"]}}
    (tmp_path / "collection_status.json").write_text('{"complete":true}')
    inputs.write_csv(tmp_path / "judge_scores.csv", rows[::-1])
    judges = agreement.load_judge(tmp_path, manifest, slots)
    assert judges["text_only"][key]["judgement"] == "1"
    assert judges["aircraft_coordinates"][key]["judgement"] == "2"
    inputs.write_csv(tmp_path / "judge_scores.csv", rows[:1])
    with pytest.raises(ValueError, match="cover"):
        agreement.load_judge(tmp_path, manifest, slots)
