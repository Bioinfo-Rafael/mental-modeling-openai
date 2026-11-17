"""Export Team A accounts and human review fields without truth scoring."""
from collections import Counter
import csv
import json

from .common import ex, batch

FIELDS = ('状況と戦略', 'イベントを関連づけた説明', '狙う対象についての定量的な説明')


def parse_teams(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    try:
        choice = raw['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('Response did not finish normally')
        value = json.loads(choice['message']['content'], object_pairs_hook=unique)
        if not isinstance(value, dict) or set(value) != set(FIELDS):
            raise ValueError('Expected exactly the three Team A fields')
        if any(not isinstance(v, str) or not v.strip() for v in value.values()):
            raise ValueError('Each field must be a nonempty string')
        return dict(valid=True, narratives=value, error=None)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return dict(valid=False, narratives=None, error=str(exc))


def export(plan, directory):
    ex.verify_plan(plan)
    batch.load_state(plan, directory)
    attempted, responded = batch.journals(plan, directory)
    rows = []
    for q in plan['queries']:
        sample = plan['samples'][q['sample_id']]
        record = responded.get(q['query_id'])
        raw = record.get('raw_response') if record else None
        parsed = parse_teams(raw) if raw is not None else None
        status = ('valid' if parsed['valid'] else 'format_error') if parsed else (
            'api_error' if record else ('pending' if q['query_id'] in attempted else 'unsubmitted'))
        narratives = parsed['narratives'] if parsed and parsed['valid'] else None
        rows.append(dict(**q, event=sample['event'], offset=sample['offset'],
                         condition_kind=sample['condition_kind'], target_interval=sample['target_interval'],
                         observation_range=[sample['start'], sample['observation_cutoff']],
                         other_events_in_target=sample['other_events_in_target'], status=status,
                         narratives=narratives, raw_response=raw,
                         error=(parsed['error'] if parsed else None) or (record or {}).get('error'),
                         usage=raw.get('usage') if raw else None,
                         words_by_field={k: len(v.split()) for k, v in narratives.items()} if narratives else None,
                         over_250_words={k: len(v.split()) > 250 for k, v in narratives.items()} if narratives else None,
                         missing_teammate_ids=[a for a in ('A0100', 'A0200')
                                               if a not in ' '.join(narratives.values())] if narratives else None))
    summary = dict(plan_id=plan['plan_id'], counts=plan['counts'], statuses=dict(Counter(r['status'] for r in rows)),
                   excluded_events=plan['excluded_events'],
                   interpretation='n=30 is a hindsight reference, not ground truth or a forecast.',
                   latency='Batch latency is not online response latency.')
    out = directory / 'report'
    out.mkdir(parents=True, exist_ok=True)
    ex.write_json(out / 'responses.json', rows)
    ex.write_json(out / 'summary.json', summary)
    with (out / 'team_a_strategy.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'event_id', 'target_step', 'offset', 'status',
                                                *FIELDS, 'error'])
        writer.writeheader()
        for row in rows:
            n = row['narratives'] or {}
            writer.writerow(dict(query_id=row['query_id'], event_id=row['event']['id'],
                                 target_step=row['target_interval'][0], offset=row['offset'],
                                 status=row['status'], **{k: n.get(k, '') for k in FIELDS},
                                 error=row['error']))
    template = out / 'review_template.csv'
    if not template.exists():
        with template.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=['query_id', 'event_id', 'offset',
                                                    'cross_event_link_supported',
                                                    'causal_claim_qualified',
                                                    'strategy_supported', 'roles_follow_strategy',
                                                    'roles_match_observed_motion',
                                                    'numeric_evidence_correct',
                                                    'target_limit_explained',
                                                    'unsupported_claims', 'reviewer', 'notes'])
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(query_id=row['query_id'], event_id=row['event']['id'],
                                     offset=row['offset']))
    return rows, summary
