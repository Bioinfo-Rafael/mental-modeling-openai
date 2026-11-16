"""Export forecasts and review metadata without assigning semantic correctness."""
from collections import Counter
import csv
import re
from .common import ex, batch, answers

AIRCRAFT = ('A0100', 'A0200', 'B0100', 'B0200')


def export(plan, directory):
    ex.verify_plan(plan)
    batch.load_state(plan, directory)
    attempted, responded = batch.journals(plan, directory)
    rows = []
    for q in plan['queries']:
        sample = plan['samples'][q['sample_id']]
        record = responded.get(q['query_id'])
        raw = record.get('raw_response') if record else None
        parsed = answers.parse_intentions(raw) if raw is not None else None
        status = ('valid' if parsed['valid'] else 'format_error') if parsed else (
            'api_error' if record else ('pending' if q['query_id'] in attempted else 'unsubmitted'))
        narratives = parsed['narratives'] if parsed and parsed['valid'] else None
        rows.append(dict(**q, offset=sample['offset'], condition_kind=sample['condition_kind'],
                         target_interval=sample['target_interval'], target_coverage=sample['target_coverage'],
                         observation_range=[sample['start'], sample['observation_cutoff']], status=status,
                         narratives=narratives, raw_response=raw,
                         error=(parsed['error'] if parsed else None) or (record or {}).get('error'),
                         usage=raw.get('usage') if raw else None,
                         length_metrics=answers.length_metrics(narratives, 55) if narratives else None,
                         sentence_counts_heuristic={a: len([s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s])
                                                    for a, text in narratives.items()} if narratives else None))
    summary = dict(plan_id=plan['plan_id'], counts=plan['counts'], statuses=dict(Counter(r['status'] for r in rows)),
                   excluded_windows=plan['excluded_windows'],
                   interpretation='n=1: first target transition observed; remaining 29 transitions forecast.',
                   latency='Batch latency is not online response latency.')
    out = directory / 'report'
    ex.write_json(out / 'responses.json', rows)
    ex.write_json(out / 'summary.json', summary)
    base_fields = ['query_id', 'sample_id', 'model', 'aircraft', 'observation_start', 'observation_end',
                   'target_start', 'target_end', 'target_complete', 'status']
    flat = []
    for row in rows:
        for aircraft in AIRCRAFT:
            flat.append(dict(query_id=row['query_id'], sample_id=row['sample_id'], model=row['model'],
                             aircraft=aircraft, observation_start=row['observation_range'][0],
                             observation_end=row['observation_range'][1], target_start=row['target_interval'][0],
                             target_end=row['target_interval'][1], target_complete=row['target_coverage']['complete'],
                             status=row['status'], narrative=(row['narratives'] or {}).get(aircraft, '')))
    with (out / 'forecasts.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=base_fields + ['narrative'])
        writer.writeheader()
        writer.writerows(flat)
    template = out / 'review_template.csv'
    if not template.exists():
        with template.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=base_fields + ['behavior_match', 'purpose_support',
                                    'unsupported_claims', 'forecast_only', 'reviewer', 'notes'])
            writer.writeheader()
            writer.writerows({k: v for k, v in row.items() if k != 'narrative'} for row in flat)
    return rows, summary
