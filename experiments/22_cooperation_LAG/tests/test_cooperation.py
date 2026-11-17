from importlib import import_module
import json

import pytest

PREFIX = 'experiments.22_cooperation_LAG.cooperation_experiment.'
planning = import_module(PREFIX + 'planning')
evaluation = import_module(PREFIX + 'evaluation')
common = import_module(PREFIX + 'common')


@pytest.fixture(scope='module')
def plan():
    return planning.make_plan()


def test_conditions_and_messages(plan):
    assert plan['counts'] == dict(events=6, excluded_events=1, samples=12, models=1,
                                  input_conditions=2, model_conditions=2, repeats=1, requests=12)
    assert {q['model'] for q in plan['queries']} == {'gpt-5.6-sol'}
    assert {s['offset'] for s in plan['samples'].values()} == {1, 30}
    assert len({q['query_id'] for q in plan['queries']}) == 12
    for sample in plan['samples'].values():
        t = sample['target_step']
        assert sample['target_interval'] == [t, t + 30]
        assert sample['window']['time_points'] == 31 + sample['offset']
        assert [b['step'] for b in sample['window']['blocks']] == list(range(t - 30, t + sample['offset'] + 1))
        user = sample['messages'][1]['content']
        raw = user.split('BEGIN OBSERVATION DATA\n\n')[1].split('\n\nEND OBSERVATION DATA')[0]
        assert [b['step'] for b in map(json.loads, raw.splitlines())] == list(range(t - 30, t + sample['offset'] + 1))
        assert 'annotation' not in user.lower()
    system = plan['prompt_spec']['templates']['system']['content']
    assert 'Team A' in system and 'Team B' in system
    assert 'role division' in system and 'both aircraft' in system


def test_parse_and_offline_plan(plan, tmp_path):
    raw = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({
        'Team A': 'A0100 and A0200 likely divide the approach and cover one another.',
        'Team B': 'B0100 and B0200 likely separate to avoid both attackers.'})}}]}
    assert evaluation.parse_teams(raw)['valid']
    raw['choices'][0]['message']['content'] = '{"Team A":"x","Team A":"y","Team B":"z"}'
    assert not evaluation.parse_teams(raw)['valid']
    planning.save_plan(plan, tmp_path)
    assert len(json.loads((tmp_path / 'api/batch/state.json').read_text())['jobs']) == 1
    assert len((tmp_path / 'api/batch/sol_000.input.jsonl').read_text().splitlines()) == 12
    rows, summary = evaluation.export(plan, tmp_path)
    assert summary['statuses'] == {'unsubmitted': 12}
    assert len(rows) == 12
    from importlib import import_module
    viewer = import_module(PREFIX + 'viewer')
    viewer.build_viewer(plan, rows, summary, tmp_path)
    assert (tmp_path / 'report/review.html').exists()
    assert sum(1 for _ in (tmp_path / 'report/review_template.csv').open()) == 25
    assert not (tmp_path / 'api/requests.jsonl').exists()


def test_path_guard():
    with pytest.raises(ValueError):
        common.run_directory('../../escape')
