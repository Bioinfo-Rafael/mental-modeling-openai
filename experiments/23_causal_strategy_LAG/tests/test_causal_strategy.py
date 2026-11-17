from importlib import import_module
import json

import pytest

PREFIX = 'experiments.23_causal_strategy_LAG.causal_strategy_experiment.'
planning = import_module(PREFIX + 'planning')
evaluation = import_module(PREFIX + 'evaluation')
common = import_module(PREFIX + 'common')


@pytest.fixture(scope='module')
def plan():
    return planning.make_plan()


def test_conditions_and_input_match_22(plan):
    assert plan['counts']['requests'] == 12
    assert plan['counts']['events'] == 6
    assert {q['model'] for q in plan['queries']} == {'gpt-5.6-sol'}
    assert {s['offset'] for s in plan['samples'].values()} == {1, 30}
    previous = common.ex.read_json(common.ROOT / 'experiments/22_cooperation_LAG/results/cooperation_v1/manifest.json')
    for sid, sample in plan['samples'].items():
        assert sample['window']['blocks'] == previous['samples'][sid]['window']['blocks']
        assert sample['target_interval'] == previous['samples'][sid]['target_interval']
        user = sample['messages'][1]['content']
        assert 'annotation' not in user.lower()
        assert f"Start step T: {sample['target_step']}" in user
    system = plan['prompt_spec']['templates']['system']['content']
    for phrase in ('three nonempty string fields', 'observed numerical comparisons',
                   'integrate position, heading, velocity', 'overall maneuver'):
        assert phrase in system
    assert plan['prompt_spec']['templates']['user']['content'] == (
        common.ROOT / 'experiments/20_foresight_LAG/prompts/targets_v1/user.txt').read_text()


def test_three_field_json_and_offline_export(plan, tmp_path):
    raw = {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({
        '状況と戦略': 'A0100 supports A0200.',
        'イベントを関連づけた説明': 'A0100 turns as A0200 advances.',
        '狙う対象についての定量的な説明': 'Distance decreases by 2 km.'})}}]}
    assert evaluation.parse_teams(raw)['valid']
    raw['choices'][0]['message']['content'] = '{"Team A":"x","Team B":"y"}'
    assert not evaluation.parse_teams(raw)['valid']
    planning.save_plan(plan, tmp_path)
    rows, summary = evaluation.export(plan, tmp_path)
    assert summary['statuses'] == {'unsubmitted': 12}
    assert len(rows) == 12
    assert len((tmp_path / 'api/batch/sol_000.input.jsonl').read_text().splitlines()) == 12
    assert sum(1 for _ in (tmp_path / 'report/review_template.csv').open()) == 13
    viewer = import_module(PREFIX + 'viewer')
    viewer.build_viewer(plan, rows, summary, tmp_path)
    assert (tmp_path / 'report/review.html').exists()
