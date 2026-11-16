"""Build a bilingual report from reviewed translations; no API calls or source edits."""
import argparse
import csv
import hashlib
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

AIRCRAFT = ('A0100', 'A0200', 'B0100', 'B0200')
HTML_PATH = Path(__file__).resolve().parent / 'review_ja.html'


def build(directory):
    report = directory / 'report'
    source = report / 'responses.json'
    rows = json.loads(source.read_text())
    translations = json.loads((report / 'translations_ja.json').read_text())
    if translations['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError('Source responses changed; review translations before rebuilding')
    entries = translations['entries']
    lookup = {(e['query_id'], e['aircraft']): e for e in entries}
    expected = {(r['query_id'], a) for r in rows for a in AIRCRAFT}
    if len(lookup) != len(entries) or set(lookup) != expected:
        raise ValueError('Missing, extra or duplicate translations')
    flat, sections, links = [], [], []
    for row in rows:
        start, end = row['observation_range']
        target_start, target_end = row['target_interval']
        anchor = row['sample_id']
        links.append(f'<a href="#{escape(anchor)}">{start}〜{end}</a>')
        missing = row['target_coverage']['missing_steps']
        coverage = ('評価用の後続記録は全区間あり。' if not missing else
                    '評価用の記録が不足するstep: ' + ', '.join(map(str, missing)) + '。')
        cards = []
        for aircraft in AIRCRAFT:
            entry = lookup[(row['query_id'], aircraft)]
            if entry['english'] != row['narratives'][aircraft] or not entry['japanese'].strip():
                raise ValueError(f'Translation/source mismatch: {anchor}/{aircraft}')
            flat.append(dict(query_id=row['query_id'], sample_id=anchor, model=row['model'],
                             observation_start=start, observation_end=end,
                             target_start=target_start, target_end=target_end,
                             target_complete=row['target_coverage']['complete'], aircraft=aircraft,
                             japanese=entry['japanese'], english=entry['english']))
            cards.append(f'<article><h3>{aircraft}</h3><p lang="ja">{escape(entry["japanese"])}</p>'
                         f'<p class="english" lang="en">{escape(entry["english"])}</p></article>')
        sections.append(f'<section id="{escape(anchor)}"><h2>入力 {start}〜{end} → 対象 {target_start}〜{target_end}</h2>'
                        f'<p class="meta">{escape(row["model"])} · {escape(coverage)}</p>'
                        + ''.join(cards) + '<a class="back" href="#top">窓一覧へ戻る</a></section>')
    if not flat:
        raise ValueError('No responses to translate')
    with (report / 'forecasts_ja.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    page = '''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>実験21 — 全回答の日本語訳</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#173743;font:16px/1.8 system-ui,sans-serif}
header,main{max-width:1100px;margin:auto;padding:24px}h1{font-size:28px}h2{font-size:21px;margin:0}h3{font-size:17px;margin:0}
section{background:white;border:1px solid #d0dee2;border-radius:9px;padding:24px;margin-bottom:24px;scroll-margin-top:15px}
article{border-top:1px solid #dbe4e8;padding:16px 0}p{margin:8px 0;overflow-wrap:anywhere}.english{color:#526b75;font-size:14px}
.meta,.back{font-size:13px}a{color:#146d7c}nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:5px 10px;border:1px solid #ccdce1;border-radius:5px}
@media print{nav,.back{display:none}body{background:white}article{break-inside:avoid}section{border:0;padding:12px}}
</style></head><body><header id="top"><h1>実験21 — 全回答の日本語訳</h1>'''
    page += f'<p>{len(rows)}窓 × 4機 = {len(flat)}回答。各日本語訳の下に英語原文を併記しています。</p>'
    page += '<p>以下はモデル回答の翻訳です。目的・標的・ミサイル支援などに関する原文の推測を保持しており、内容の正しさは未評価です。</p>'
    csv_link = escape(quote(os.path.relpath(report / 'forecasts_ja.csv', HTML_PATH.parent)))
    review_link = escape(quote(os.path.relpath(report / 'review.html', HTML_PATH.parent)))
    page += f'<p><a href="{csv_link}" download>日本語・英語併記CSV</a> · <a href="{review_link}">入力全文・生応答を確認</a></p>'
    page += '<nav aria-label="入力窓">' + ''.join(links) + '</nav></header><main>'
    page += ''.join(sections) + '</main></body></html>'
    HTML_PATH.write_text(page, encoding='utf-8')
    return len(flat)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='sliding_n1_v1')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / 'results'
    directory = (root / args.run).resolve()
    if directory == root.resolve() or not directory.is_relative_to(root.resolve()):
        parser.error('Run must be a subdirectory of results/')
    print(f'Exported {build(directory)} translations: {HTML_PATH}')
