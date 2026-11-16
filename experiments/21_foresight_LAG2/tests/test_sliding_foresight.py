from copy import deepcopy
from importlib import import_module
import json

import pytest

PREFIX = 'experiments.21_foresight_LAG2.foresight_experiment.'
common = import_module(PREFIX + 'common')
planning = import_module(PREFIX + 'planning')
dataset = import_module(PREFIX + 'dataset')
evaluation = import_module(PREFIX + 'evaluation')
viewer = import_module(PREFIX + 'viewer')
cli = import_module(PREFIX + 'cli')


@pytest.fixture(scope='module')
def plan():
    return planning.make_plan()


@pytest.fixture(scope='module')
def frame(plan):
    return common.lag.load_episode(common.lag.PROCESSED / f"{plan['config']['episode_id']}.csv")


def test_full_episode_grid_and_fixed_n(plan):
    assert plan['counts'] == dict(samples=21, excluded_windows=2, models=1, input_conditions=1,
                                  model_conditions=1, repeats=1, requests=21,
                                  complete_targets=19, partial_targets=2)
    assert {q['model'] for q in plan['queries']} == {'gpt-5.6-sol'}
    assert len({q['query_id'] for q in plan['queries']}) == 21
    assert {q['repeat_id'] for q in plan['queries']} == {1}
    for start, sample in zip(range(0, 301, 15), plan['samples'].values()):
        assert sample['start'] == start
        assert sample['offset'] == 1
        assert sample['target_interval'] == [start + 29, start + 59]
        assert sample['window']['time_points'] == 31
        assert sample['window']['elapsed_s'] == 6.0
        assert [b['step'] for b in sample['window']['blocks']] == list(range(start, start + 31))
        assert [b['relative_step'] for b in sample['window']['blocks']] == list(range(-30, 1))
        assert sample['observation_cutoff'] == start + 30
    assert [w['start'] for w in plan['excluded_windows']] == [315, 330]
    assert plan['samples']['window_0285_0315']['target_coverage']['missing_steps'] == list(range(341, 345))
    assert plan['samples']['window_0300_0330']['target_coverage']['missing_steps'] == list(range(341, 360))


def test_messages_have_exact_causal_records_and_original_prompt(plan):
    original = common.ROOT / 'experiments/20_foresight_LAG/prompts/foresight_short_v1'
    for role in ('system', 'user'):
        assert plan['prompt_spec']['templates'][role]['content'] == (original / f'{role}.txt').read_text()
    for sample in plan['samples'].values():
        user = sample['messages'][1]['content']
        raw = user.split('BEGIN OBSERVATION DATA\n\n')[1].split('\n\nEND OBSERVATION DATA')[0]
        blocks = [json.loads(line) for line in raw.splitlines()]
        assert blocks == sample['window']['blocks']
        assert max(b['step'] for b in blocks) == sample['observation_cutoff']
        assert f"Start step T: {sample['target_step']}" in user
        for forbidden in ('target_coverage', 'available_steps', 'missing_steps', 'annotation'):
            assert forbidden not in user


def test_future_changes_do_not_change_earlier_requests(frame, plan):
    changed = frame.copy()
    changed.loc[changed.step.gt(30), 'alt_m'] = 987654
    samples, _ = dataset.build_samples(changed, plan['config'])
    first = samples['window_0000_0030']
    assert planning.messages(first['window'], plan['prompt_spec']) == plan['samples']['window_0000_0030']['messages']


def test_internal_gap_excluded_without_shift_or_truncation(frame, plan):
    samples, excluded = dataset.build_samples(frame[frame.step.ne(20)], plan['config'])
    assert [s['start'] for s in samples.values()] == list(range(30, 301, 15))
    assert {w['start'] for w in excluded} == {0, 15, 315, 330}
    assert all(s['H'] == 31 for s in samples.values())
    with pytest.raises(ValueError, match='Duplicate'):
        import pandas as pd
        dataset.build_samples(pd.concat([frame, frame.iloc[:1]]), plan['config'])


def test_save_and_exports_are_offline_idempotent_and_safe(plan, tmp_path):
    planning.save_plan(plan, tmp_path)
    planning.save_plan(plan, tmp_path)
    assert not (tmp_path / 'api/requests.jsonl').exists()
    state = common.batch.load_state(plan, tmp_path)
    assert len(state['jobs']) == 1
    payload = [json.loads(line) for line in (tmp_path / 'api/batch/sol_000.input.jsonl').read_text().splitlines()]
    assert len(payload) == 21
    for q, row in zip(plan['queries'], payload):
        assert row['body'] == common.ex.request_for(plan, q)
        assert row['url'] == '/v1/chat/completions'
    rows, summary = evaluation.export(plan, tmp_path)
    assert summary['statuses'] == {'unsubmitted': 21}
    attack = '</script><script>alert(1)</script>'
    rows[0]['error'] = attack
    html = viewer.build_viewer(plan, rows, summary, tmp_path).read_text()
    assert attack not in html
    embedded = html.split('<script id="dataset" type="application/json">')[1].split('</script>')[0]
    assert json.loads(embedded)['rows'][0]['error'] == attack
    template = tmp_path / 'report/review_template.csv'
    import csv
    with template.open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 84
    template.write_text('human edits')
    evaluation.export(plan, tmp_path)
    assert template.read_text() == 'human edits'
    changed = deepcopy(plan)
    changed['config']['stride'] = 5
    changed['plan_id'] = common.ex.digest({k: v for k, v in changed.items() if k != 'plan_id'})
    with pytest.raises(FileExistsError):
        planning.save_plan(changed, tmp_path)


def test_batch_submit_collect_no_resend_and_invalid_answer(plan, tmp_path):
    FakeClient = import_module('experiments.17_commentary_LAG.tests.test_batch').FakeClient
    client = FakeClient()
    planning.save_plan(plan, tmp_path)
    common.batch.execute(plan, tmp_path, repository_root=common.ROOT, client_factory=lambda: client)
    assert len(client.created) == 1
    rows, summary = evaluation.export(plan, tmp_path)
    assert summary['statuses'] == {'pending': 21}
    client.finish()
    for file_id, text in list(client.outputs.items()):
        if not text:
            continue
        outputs = [json.loads(line) for line in text.splitlines()]
        for row in outputs:
            row['response']['body']['choices'][0].update(finish_reason='stop', message={'content': json.dumps(
                {a: 'Likely to turn away to survive.' for a in evaluation.AIRCRAFT})})
        outputs[0]['response']['body']['choices'][0]['finish_reason'] = 'length'
        client.outputs[file_id] = '\n'.join(map(json.dumps, outputs))
    common.batch.execute(plan, tmp_path, repository_root=common.ROOT, submit_new=False, client_factory=lambda: client)
    rows, summary = evaluation.export(plan, tmp_path)
    assert summary['statuses'] == {'format_error': 1, 'valid': 20}
    invalid = next(row for row in rows if row['status'] == 'format_error')
    assert invalid['narratives'] is None
    assert invalid['raw_response'] is not None
    saved = (tmp_path / 'api/responses.jsonl').read_bytes()
    common.batch.execute(plan, tmp_path, repository_root=common.ROOT, client_factory=lambda: client)
    assert len(client.created) == 1
    assert saved == (tmp_path / 'api/responses.jsonl').read_bytes()


def test_modified_sources_block_submission(plan, tmp_path):
    changed = deepcopy(plan)
    changed['source_sha256']['experiments/21_foresight_LAG2/run.py'] = 'wrong'
    changed['plan_id'] = common.ex.digest({k: v for k, v in changed.items() if k != 'plan_id'})
    common.ex.write_json(tmp_path / 'manifest.json', changed)
    with pytest.raises(ValueError, match='Source changed'):
        common.batch.validate_sources(changed, tmp_path, common.ROOT)


def test_cli_validation():
    with pytest.raises(ValueError):
        common.run_directory('../../escape')
    with pytest.raises(SystemExit):
        cli.run(['plan', '--wait'])
    with pytest.raises(SystemExit):
        cli.run(['collect', '--run', 'nonexistent-test-run'])
