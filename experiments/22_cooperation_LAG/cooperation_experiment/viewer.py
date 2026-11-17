"""Standalone review page with input, prompt, and response per condition."""
from html import escape
import json


def build_viewer(plan, rows, summary, directory):
    parts = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>Cooperation LAG</title>',
             '<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}'
             'table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:.5rem;vertical-align:top}'
             'pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:.4rem 0}section{margin:2rem 0}</style>',
             '<h1>22 cooperation LAG</h1>',
             f'<p>Plan ID: <code>{escape(plan["plan_id"])}</code> / Status: {escape(str(summary["statuses"]))}</p>']
    for row in rows:
        sample = plan['samples'][row['sample_id']]
        parts.append(f'<section><h2>{escape(row["event"]["id"])} / n={row["offset"]:+d} / {escape(row["status"])}</h2>')
        parts.append(f'<p>Target: {row["target_interval"]} / input: {row["observation_range"]}</p>')
        narratives = row['narratives'] or {}
        for team in ('Team A', 'Team B'):
            parts.append(f'<h3>{team}</h3><p>{escape(narratives.get(team, "—"))}</p>')
        if row['error']:
            parts.append(f'<p>Error: {escape(str(row["error"]))}</p>')
        prompt = '\n\n'.join(f"[{m['role'].upper()}]\n{m['content']}" for m in sample['messages'])
        parts.append(f'<details><summary>Input and prompt</summary><pre>{escape(prompt)}</pre></details>')
        parts.append(f'<details><summary>Raw API response</summary><pre>{escape(json.dumps(row["raw_response"], ensure_ascii=False, indent=2))}</pre></details></section>')
    parts.append('</html>')
    path = directory / 'report/review.html'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(parts), encoding='utf-8')
    return path
