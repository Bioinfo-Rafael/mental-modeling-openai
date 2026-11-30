"""Build the local comparison viewer and pooled distribution figure."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook
import yaml

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path.home() / "Downloads/rating-02"
RUN = ROOT / "results/paired/round_001"
ASSETS = Path(__file__).parent
VALUES = ["1", "2", "3", "4", "5", "cannot_judge", "not_applicable"]
BLUE, ORANGE = "#006aa5", "#b34616"
conditions = ["text_only", "aircraft_coordinates"]
assert json.loads((RUN / "collection_status.json").read_text())["complete"]
cards = yaml.safe_load((RUN / "judge.yaml").read_text())["criteria"]
titles = {c["id"]: f"{i}　{c['title']}" for i, c in enumerate(cards, 1)}
wb = load_workbook(BUNDLE / "20261127提出分_人手評価.xlsx", read_only=True, data_only=True)
rows = iter(wb["全回答"].values)
header = next(rows)
humans = [dict(zip(header, row)) for row in rows]
wb.close()
superseded = {(r["rater_id"], r["supersedes"]) for r in humans if r["supersedes"]}
humans = [r for r in humans if (r["rater_id"], r["rating_id"]) not in superseded]
raters = sorted({r["rater_id"] for r in humans})
assert len(raters) == 3
names = raters + ["LLM 本文のみ", "LLM 航空機座標付き"]
events = {}
dist = Counter()


def add(row, index):
    event, cid = row["event_id"], row["criterion_id"]
    cells = events.setdefault(event, {}).setdefault(cid, [None] * 5)
    score = str(row["judgement"])
    assert cid in titles and cells[index] is None and score in VALUES
    cells[index] = score
    dist[cid, index, score] += 1


for r in humans:
    add(r, raters.index(r["rater_id"]))
with (RUN / "judge_scores.csv").open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        add(r, 3 + conditions.index(r["input_condition"]))
assert len(events) == 33 and sum(len(v) for v in events.values()) == 391
assert all(None not in group for slots in events.values() for group in slots.values())

plt.rcParams.update({"font.family": ["Hiragino Sans", "DejaVu Sans"], "pdf.fonttype": 42})
fig, axes = plt.subplots(len(cards), 5, figsize=(16, 22))
fig.subplots_adjust(left=.245, right=.987, top=.949, bottom=.022, wspace=.16, hspace=.53)
fig.text(.025,.985,"評価基準別の得点分布",size=22,weight="bold",va="top")
fig.text(.025,.967,"全10シナリオ・33評価点を集計　｜　棒の高さは各行の件数に対する割合（全パネル共通 0–100%）。棒上は回答件数。不可＝評価できない、外＝対象外。",size=11)
for j, name in enumerate(names):
    axes[0,j].set_title(("人手　" if j < 3 else "")+name,color=BLUE if j<3 else ORANGE,pad=12,fontsize=13)
for i, (cid,title) in enumerate(titles.items()):
    n = sum(dist[cid,0,v] for v in VALUES)
    box=axes[i,0].get_position()
    fig.text(.025,box.y0+box.height*.64,title,fontsize=12,weight="bold")
    fig.text(.025,box.y0+box.height*.30,f"{cid}   ·   n = {n}",fontsize=8,color="#465764")
    for j, ax in enumerate(axes[i]):
        counts=[dist[cid,j,v] for v in VALUES]
        assert sum(counts)==n
        ax.set(xlim=(-.6,6.6),ylim=(0,1.23),yticks=[],xticks=range(7),xticklabels=["1","2","3","4","5","不可","外"])
        ax.axvspan(4.55,6.55,color="#eff1f3",zorder=0)
        ax.axhline(.5,color="#dce3e8",linewidth=.6,zorder=0)
        bars=ax.bar(range(7),[x/n for x in counts],width=.7,color=BLUE if j<3 else ORANGE)
        ax.bar_label(bars,labels=[str(x) if x else "" for x in counts],fontsize=8,padding=1)
        ax.tick_params(length=0,labelsize=8)
        for spine in ("top","right","left"): ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#b6c3cb")
fig.savefig(BUNDLE/"基準別の得点分布.pdf")
plt.close(fig)

# Reuse the distributed player, including its playback/seek and same-step selection logic.
app = (BUNDLE/"assets/app.js").read_text()
def replace(old,new):
    global app
    if app.count(old)!=1: raise ValueError(f"Unexpected rating app version: {old[:65]}")
    app=app.replace(old,new)
replace('return ep.example ? "" : statusOf(event).mark + " ";','return "";')
replace('ep.example ? "評価例" : statusOf(event).text','event.label')
start=app.index('      if (ep.example) overall.textContent')
end=app.index('      ep.events.forEach',start)
app=app[:start]+'      overall.textContent = ep.events.length + " 評価点";\n'+app[end:]
replace('panel.appendChild(el("div", { class: "notice info rule", text: RULE }));','')
replace('pointPanel(ep, event, updateProgress, actions)','comparisonPanel(ep, event)')
replace('const back = el("a", { href: "#/", class: "button secondary", text: "← エピソード一覧" });','const back = null;')
start=app.index('    if (hash === "#/example"')
end=app.index('\n  }',start)
app=app[:start]+'''    const id = hash.slice(5);
    if (!bundle.episodes.some(e=>e.id===id)) { location.replace('#/ep/E01'); return; }
    document.querySelectorAll('.episode-links a').forEach(a=>a.setAttribute('aria-current',a.hash===hash?'page':'false'));
    return openEpisode(id,hash);'''+app[end:]
replace('document.title = "意図翻訳文の評価 – " + bundle.name;', 'document.title = "評価点別の採点比較";')
html=(BUNDLE/'index.html').read_text()
start=html.index('<header');end=html.index('<div id="banner">')
nav=''.join(f'<a href="#/ep/E{i:02}">E{i:02}</a>' for i in range(1,11))
html=html[:start]+f'<header class="topbar"><h1>評価点別の採点比較</h1><a href="基準別の得点分布.pdf" style="color:inherit">基準別の得点分布 ↗</a></header><nav class="episode-links">{nav}</nav>'+html[end:]
data=json.dumps(dict(names=names,events=events,criteria=titles),ensure_ascii=False).replace('<','\\u003c')
html=html.replace('</head>', '<style>'+ (ASSETS/'style.css').read_text()+'</style></head>')
html=html.replace('<script src="assets/app.js"></script>', '<script>const comparisons='+data+';\n'+(ASSETS/'point.js').read_text()+'\n'+app+'</script>')
(BUNDLE/'採点比較.html').write_text(html)
print(f"{len(cards)} criteria × 5 raters; {sum(dist.values())} scores")
