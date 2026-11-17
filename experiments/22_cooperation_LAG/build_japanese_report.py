"""Export the reviewed Japanese translations beside their exact English source."""
import csv
import hashlib
from html import escape
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPORT = HERE / 'results/cooperation_v1/report'


def build(report=REPORT):
    source = report / 'responses.json'
    rows = json.loads(source.read_text())
    translations = json.loads((report / 'translations_ja.json').read_text())
    if translations['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('Responses changed; review translations before rebuilding')
    entries = translations['entries']
    lookup = {(e['query_id'], e['team']): e for e in entries}
    expected = {(r['query_id'], team) for r in rows for team in ('Team A', 'Team B')}
    if len(entries) != len(lookup) or set(lookup) != expected:
        raise ValueError('Missing, extra, or duplicate translations')
    flat = []
    cards = []
    for row in rows:
        if row['status'] != 'valid' or not row['narratives']:
            raise ValueError(f"Missing valid response: {row['sample_id']}")
        timestep, offset = row['target_interval'][0], row['offset']
        anchor = f't{timestep}_n{offset}'
        pair = []
        for team in ('Team A', 'Team B'):
            entry = lookup[(row['query_id'], team)]
            if (entry['english'] != row['narratives'][team] or not entry['japanese'].strip()
                    or entry['timestep'] != timestep or entry['offset'] != offset):
                raise ValueError(f'Translation/source mismatch: {anchor}/{team}')
            flat.append(entry)
            pair.append(f'<article><h3>{escape(team)}</h3><p lang="ja">{escape(entry["japanese"])}</p>'
                        f'<p class="english" lang="en">{escape(entry["english"])}</p></article>')
        cards.append(f'<section id="{anchor}"><h2>timestep {timestep} · n={offset}</h2>'
                     f'<p class="meta">入力 {row["observation_range"][0]}〜{row["observation_range"][1]} '
                     f'／対象 {row["target_interval"][0]}〜{row["target_interval"][1]}</p>'
                     + ''.join(pair) + '</section>')
    with (report / 'cooperation_ja.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['timestep', 'offset', 'team', 'japanese', 'english', 'query_id'])
        writer.writeheader()
        writer.writerows(flat)
    page = '''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>実験22 — 全回答の日本語訳</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#173743;font:16px/1.7 system-ui,sans-serif}
header,main{max-width:1100px;margin:auto;padding:24px}h1{font-size:28px}h2{font-size:21px;margin:0}h3{font-size:17px;margin:0}
section{background:white;border:1px solid #d0dee2;border-radius:9px;padding:24px;margin-bottom:24px;scroll-margin-top:15px}
article{border-top:1px solid #dbe4e8;padding:16px 0}p{margin:8px 0;overflow-wrap:anywhere}.english{color:#526b75;font-size:14px}
.meta{font-size:13px}a{color:#146d7c}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:5px 10px;border:1px solid #ccdce1;border-radius:5px}
@media print{nav{display:none}body{background:white}article{break-inside:avoid}section{border:0;padding:12px}}</style>
</head><body><header><h1>実験22 — 全回答の日本語訳</h1>'''
    page += f'<p>{len(rows)}条件 × 2チーム = {len(flat)}回答。各日本語訳の下に英語原文を併記しています。</p>'
    page += '<p>モデル回答の翻訳です。意図・標的・連携に関する推測と不確実性は原文に従い、内容の正しさは評価していません。</p>'
    page += '<p><a href="review.html">入力全文・API応答</a> · <a href="cooperation_ja.csv" download>日本語・英語CSV</a></p>'
    page += '<nav aria-label="条件">' + ''.join(
        f'<a href="#t{r["target_interval"][0]}_n{r["offset"]}">{r["target_interval"][0]} / n={r["offset"]}</a>'
        for r in rows) + '</nav></header><main>'
    page += ''.join(cards) + '</main></body></html>'
    path = report / 'review_ja.html'
    path.write_text(page)
    return len(flat), path


if __name__ == '__main__':
    count, path = build()
    print(f'Exported {count} translations: {path}')
