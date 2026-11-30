"""Plot actual model scores and between-model descriptive statistics per case."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import yaml
from run import round_directory, read_json

MODELS = ("sol", "terra", "luna")
COLORS = ("#2266AD", "#D57A16", "#7F4BA0")
MARKERS = ("o", "s", "^")
OFFSETS = (0.16, 0.0, -0.16)
NON_NUMERIC = {"cannot_judge": "CJ", "not_applicable": "NA"}


def load(round_no: int):
    scores = {}
    criteria = None
    for model in MODELS:
        directory = round_directory(round_no, model)
        current = yaml.safe_load((directory / "judge.yaml").read_text(encoding="utf-8"))["criteria"]
        if criteria is None:
            criteria = current
        elif current != criteria:
            raise ValueError("The models were evaluated with different criteria")
        records = [json.loads(line) for line in (directory / "results.jsonl").read_text(encoding="utf-8").splitlines() if line]
        mapping = {}
        for record in records:
            key = (record["interval"][0], record["aircraft_id"], record["criterion_id"])
            if key in mapping:
                raise ValueError(f"Duplicate result: {model} {key}")
            if record["judgement"] not in ("1", "2", "3", "4", "5", *NON_NUMERIC):
                raise ValueError(f"Unknown judgement: {record['judgement']}")
            mapping[key] = record["judgement"]
        scores[model] = mapping
    keys = set(scores["sol"])
    if any(set(scores[model]) != keys for model in MODELS):
        raise ValueError("The models do not contain matching cases and criteria")
    cases = sorted({(step, aircraft) for step, aircraft, _ in keys})
    expected = {(step, aircraft, c["id"]) for step, aircraft in cases for c in criteria}
    if keys != expected:
        raise ValueError("Some cases are missing a criterion")
    return criteria, scores, cases


def plot_destination(round_no: int):
    source = round_directory(round_no, "sol")
    group = source.parent.name.replace("sol_", "model_comparison_", 1)
    manifest = read_json(source / "manifest.json")
    version = yaml.safe_load((source / "judge.yaml").read_text(encoding="utf-8"))["rubric_version"]
    return source.parent.parent / group / source.name, manifest["model"], version


def figure_layout(criteria, title, subtitle, pooled=False):
    # Keep the header and footer readable as the number of criterion rows changes.
    compact = len(criteria) <= 6
    height = 6.3 if compact else 16.5
    figure, axis = plt.subplots(figsize=(13 if compact else 15, height))
    figure.subplots_adjust(left=0.025, right=0.985, top=1 - 1.92 / height,
                           bottom=(1.15 if pooled else 1.03) / height)
    axis.set_xlim(-3.8 if compact else -5.8, 10.35 if compact and pooled else 9.4)
    axis.set_ylim(0.25, len(criteria) + 0.8)
    axis.axis("off")
    figure.suptitle(title, x=0.035, y=1 - 0.29 / height, ha="left", fontsize=22)
    figure.text(0.035, 1 - 0.86 / height, subtitle, color="#444444", fontsize=11)
    legend = [Line2D([], [], color=c, marker=m, linestyle="None", markersize=8, label=name.title())
              for name, c, m in zip(MODELS, COLORS, MARKERS)]
    figure.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.03, 1 - 1.03 / height),
                  ncol=3, frameon=False)
    return figure, axis


def build(round_no: int):
    font_path = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "font.size": 10, "axes.unicode_minus": False})
    criteria, scores, cases = load(round_no)
    output, judge, version = plot_destination(round_no)
    output.mkdir(parents=True, exist_ok=True)
    statistics_rows = []
    for step, aircraft in cases:
        figure, axis = figure_layout(
            criteria, f"step {step} · {aircraft}",
            f"Experiment 24 / round {round_no:03d}    日本語訳・n=+30    採点者 {judge}    基準 {version}",
        )
        for x, heading in ((axis.get_xlim()[0] + 0.15, "採点基準"), (3, "モデルの点数"), (5.8, "mean"), (6.65, "std"), (7.35, "n"), (8.5, "数値外の判定")):
            axis.text(x, len(criteria) + 0.62, heading, ha="left" if x < 0 else "center", va="center", fontweight="bold", fontsize=10)
        for index, criterion in enumerate(criteria):
            y = len(criteria) - index
            if index % 2 == 0:
                axis.axhspan(y-0.49, y+0.49, color="#F2F5F8", zorder=0)
            axis.text(axis.get_xlim()[0] + 0.15, y, textwrap.fill(criterion["text"], width=34, break_long_words=True), ha="left", va="center", fontsize=9.5)
            axis.hlines(y, 1, 5, color="#A8B2BB", linewidth=1, zorder=1)
            for tick in range(1,6):
                axis.vlines(tick, y-0.07, y+0.07, color="#8795A3", linewidth=0.8)
                axis.text(tick, y-0.38, str(tick), ha="center", va="center", fontsize=8, color="#697581")
            values = []
            judgements = {}
            missing = []
            for model, color, marker, offset in zip(MODELS, COLORS, MARKERS, OFFSETS):
                raw = scores[model][(step, aircraft, criterion["id"])]
                judgements[model] = raw
                if raw.isdigit():
                    score = int(raw)
                    values.append(score)
                    axis.scatter(score, y+offset, s=55, marker=marker, color=color, edgecolors="white", linewidths=0.5, zorder=3)
                else:
                    missing.append(f"{model[0].upper()}: {NON_NUMERIC[raw]}")
            mean = statistics.mean(values) if values else None
            std = statistics.stdev(values) if len(values) >= 2 else None
            for x, text in ((5.8, f"{mean:.2f}" if mean is not None else "—"),
                            (6.65, f"{std:.2f}" if std is not None else "—"), (7.35, str(len(values)))):
                axis.text(x, y, text, ha="center", va="center", fontsize=10)
            if missing:
                axis.text(8.5, y, "\n".join(missing), ha="center", va="center", fontsize=8.5, color="#55606C")
            statistics_rows.append({"step": step, "aircraft_id": aircraft, "criterion_id": criterion["id"],
                                    "judgements": judgements, "mean": mean, "std": std, "n": len(values)})
        figure.text(0.035, 0.68 / figure.get_figheight(), "mean・std は同じ step・機体・基準に対するモデル間の数値判定から算出。std は標本標準偏差（ddof=1）。", fontsize=9.5)
        figure.text(0.035, 0.43 / figure.get_figheight(), "n は数値判定を返したモデル数。CJ = cannot_judge、NA = not_applicable。S/T/L = Sol/Terra/Luna。", fontsize=9.5)
        figure.text(0.035, 0.18 / figure.get_figheight(), "同じ点数のマーカーを識別するため、縦位置をモデルごとに少しずらしています。", fontsize=9, color="#666666")
        path = output / f"step_{step:03d}_{aircraft}.png"
        figure.savefig(path, dpi=160, facecolor="white")
        plt.close(figure)
        print(path)
    (output / "statistics.json").write_text(json.dumps({"round": round_no, "rubric_version": version, "judge_model": judge, "std_ddof": 1, "rows": statistics_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(cases)} figures and {len(statistics_rows)} statistics rows")


def build_pooled(round_no: int):
    """Pool numeric case scores within each model, then compare model means."""
    font_path = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font_path).get_name(),
                         "font.size": 10, "axes.unicode_minus": False})
    criteria, scores, cases = load(round_no)
    output, judge, version = plot_destination(round_no)
    output.mkdir(parents=True, exist_ok=True)
    steps = sorted({step for step, _ in cases})
    aircraft = sorted({aircraft for _, aircraft in cases})
    figure, axis = figure_layout(
        criteria, "機体・step をまとめたモデル別平均点",
        f"Experiment 24 / round {round_no:03d}    {len(steps)}区間 × {len(aircraft)}機体    日本語訳・n=+30    採点者 {judge}    基準 {version}",
        pooled=True,
    )
    compact = len(criteria) <= 6
    for x, heading in ((axis.get_xlim()[0] + 0.15, "採点基準"), (3, "モデル別平均点"), (5.8, "mean"), (6.65, "std"), (7.4, "モデル数"), (9.05 if compact else 8.6, "平均点（有効数 / 全件）" if compact else "有効件数")):
        axis.text(x, len(criteria) + 0.62, heading, ha="left" if x < 0 else "center", va="center", fontsize=10)
    rows = []
    for index, criterion in enumerate(criteria):
        y = len(criteria) - index
        if index % 2 == 0:
            axis.axhspan(y - 0.49, y + 0.49, color="#F2F5F8", zorder=0)
        axis.text(axis.get_xlim()[0] + 0.15, y, textwrap.fill(criterion["text"], width=34, break_long_words=True), ha="left", va="center", fontsize=9.5)
        axis.hlines(y, 1, 5, color="#A8B2BB", linewidth=1, zorder=1)
        for tick in range(1, 6):
            axis.vlines(tick, y - 0.07, y + 0.07, color="#8795A3", linewidth=0.8)
            axis.text(tick, y - 0.38, str(tick), ha="center", va="center", fontsize=8, color="#697581")
        models = {}
        means = []
        for model, color, marker, offset in zip(MODELS, COLORS, MARKERS, OFFSETS):
            raw = [scores[model][(step, aircraft, criterion["id"])] for step, aircraft in cases]
            values = [int(value) for value in raw if value.isdigit()]
            mean = statistics.mean(values) if values else None
            models[model] = {"mean": mean, "n": len(values),
                             "cannot_judge": raw.count("cannot_judge"),
                             "not_applicable": raw.count("not_applicable")}
            if mean is not None:
                means.append(mean)
                axis.scatter(mean, y + offset, s=55, marker=marker, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        mean = statistics.mean(means) if means else None
        std = statistics.stdev(means) if len(means) >= 2 else None
        for x, label in ((5.8, f"{mean:.2f}" if mean is not None else "—"),
                         (6.65, f"{std:.2f}" if std is not None else "—"), (7.4, str(len(means)))):
            axis.text(x, y, label, ha="center", va="center", fontsize=10)
        counts = "\n".join(f"{model[0].upper()}: {models[model]['n']}/{len(cases)}" for model in MODELS)
        if compact:
            labels = []
            for model, info in models.items():
                value = "—" if info["mean"] is None else f"{info['mean']:.2f}"
                labels.append(f"{model[0].upper()}  {value}（{info['n']} / {len(cases)}）")
            counts = "\n".join(labels)
        axis.text(9.05 if compact else 8.6, y, counts, ha="center", va="center", fontsize=8.5, color="#55606C")
        rows.append({"criterion_id": criterion["id"], "models": models,
                     "mean": mean, "std": std, "n_models": len(means)})
    figure.text(0.035, 0.86 / figure.get_figheight(), "各点：機体・step をまとめた各モデルの平均（数値判定を等重みで集計）。mean・std：そのモデル別平均点のモデル間平均・標準偏差。", fontsize=9)
    figure.text(0.035, 0.615 / figure.get_figheight(), "std は標本標準偏差（ddof=1）。cannot_judge・not_applicable は集計から除外。有効件数は S/T/L = Sol/Terra/Luna の順。", fontsize=9)
    figure.text(0.035, 0.37 / figure.get_figheight(), "有効な機体・step の組合せはモデル間で異なる場合があります。数値判定が0件のモデルは点を表示せず、モデル間集計からも除外。", fontsize=9)
    figure.text(0.035, 0.125 / figure.get_figheight(), "モデルを識別するため、点の縦位置を少しずらしています。step: " + ", ".join(map(str, steps)) + " / 機体: " + ", ".join(aircraft), fontsize=9, color="#666666")
    path = output / "pooled_steps_aircraft.png"
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    (output / "pooled_statistics.json").write_text(json.dumps({"round": round_no, "rubric_version": version, "judge_model": judge, "std_ddof": 1, "cases": cases, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


def distribution_rows(round_no: int):
    criteria, scores, cases = load(round_no)
    _, judge, version = plot_destination(round_no)
    sample_keys = set()
    for model in MODELS:
        directory = round_directory(round_no, model)
        plan = read_json(directory / "preview.json")
        status = read_json(directory / "collection_status.json")
        expected_cases = {(item["interval"][0], item["aircraft_id"]) for item in plan}
        if (set(cases) != expected_cases or status["status"] != "completed"
                or status["valid_requests"] != len(plan)
                or status["criterion_results"] != len(plan) * len(criteria)
                or status["invalid"] or status["missing_custom_ids"] or status["batch_errors"]):
            raise ValueError(f"round {round_no}, {model}: incomplete results")
        sample_keys.update((model, item["query_id"], item["aircraft_id"], item["translation_sha256"]) for item in plan)

    rows = []
    for criterion in criteria:
        key = criterion["id"]
        totals = Counter()
        by_model = {}
        for model in MODELS:
            counts = Counter(scores[model][(step, aircraft, key)] for step, aircraft in cases)
            by_model[model] = counts
            totals.update(counts)
        for model, counts in {"all": totals, **by_model}.items():
            numeric = [int(score) for score in counts.elements() if score.isdigit()]
            rows.append({
                "round": round_no, "rubric_version": version, "judge_model": judge,
                "criterion_id": key, "source_model": model,
                **{score: counts[score] for score in ("1", "2", "3", "4", "5", *NON_NUMERIC)},
                "total": counts.total(), "numeric_n": len(numeric),
                "n_2_or_3": counts["2"] + counts["3"], "n_4_or_5": counts["4"] + counts["5"],
                "sample_variance": statistics.variance(numeric) if len(numeric) >= 2 else None,
            })
    return sample_keys, rows


def plot_distributions(directory, previous, current, rows):
    """Draw both rounds on one scale; leave newly introduced criteria blank in the older round."""
    baseline = read_json(round_directory(previous) / "manifest.json")
    config = yaml.safe_load((round_directory(current) / "judge.yaml").read_text(encoding="utf-8"))
    old_config = yaml.safe_load((round_directory(previous) / "judge.yaml").read_text(encoding="utf-8"))
    judge = read_json(round_directory(current) / "manifest.json")["model"]
    criteria = config["criteria"]
    panels_high = (len(criteria) + 1) // 2
    lookup = {(r["round"], r["criterion_id"], r["source_model"]): r for r in rows}
    keys = ("1", "2", "3", "4", "5", "cannot_judge", "not_applicable")
    labels = ("1点", "2点", "3点", "4点", "5点", "判定不能", "該当なし")
    font = font_manager.FontProperties(fname="/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    with plt.rc_context({"font.family": font.get_name()}):
        figure, axes = plt.subplots(panels_high, 2, squeeze=False, figsize=(13.4, 1.9 + 3.25 * panels_high))
        figure.subplots_adjust(left=.045, right=.985, top=.83, bottom=.08, hspace=.36, wspace=.13)
        figure.text(.04, .947, "採点項目別の得点分布", fontsize=23)
        first = criteria[0]["id"]
        total = lookup[current, first, "all"]["total"]
        per_model = lookup[current, first, MODELS[0]]["total"]
        figure.text(.04, .888, f"各セルは回答数。色の濃さは各行に占める割合を表す。全体は{total}件、各モデルは{per_model}件。", fontsize=12)
        for axis, criterion in zip(axes.flat, criteria):
            cid = criterion["id"]
            axis.set_xlim(-2.1, 6.55)
            axis.set_ylim(8.15, -1.32)
            axis.axis("off")
            axis.set_title(criterion["text"], loc="left", fontsize=14, pad=8)
            for x, label in enumerate(labels):
                axis.text(x, -.95, label, va="center", ha="center", fontsize=10)
            for block, rev in enumerate((previous, current)):
                y0 = 4.5 * block
                if (rev, cid, "all") not in lookup:
                    axis.text(2.35, y0 + 1.35, f"第{rev}回は採点項目に含まれない", ha="center", va="center", color="#596671")
                    continue
                for i, model in enumerate(("all", *MODELS)):
                    y = y0 + i
                    record = lookup[rev, cid, model]
                    axis.text(-.65, y, f"第{rev}回  全体" if model == "all" else model,
                              ha="right", va="center", fontsize=10.5)
                    for x, key in enumerate(keys):
                        count = record[key]
                        fraction = count / record["total"]
                        palette = plt.cm.Blues if key.isdigit() else plt.cm.Greys
                        axis.add_patch(Rectangle((x-.48, y-.47), .96, .94, color=palette(.06 + .82*fraction), lw=0))
                        axis.text(x, y, str(count), ha="center", va="center", fontsize=11.5,
                                  color="white" if fraction >= .66 else "#203447" if count else "#8996a2")
        for axis in list(axes.flat)[len(criteria):]:
            axis.set_visible(False)
        figure.text(.04, .032, f"第{previous}回  {old_config['rubric_version']} ／ {baseline['model']}　　 第{current}回  {config['rubric_version']} ／ {judge}",
                    fontsize=10, color="#415265")
        path = directory / f"score_distributions_round_{previous:03d}_vs_{current:03d}.png"
        figure.savefig(path, dpi=180, facecolor="white")
        plt.close(figure)
        print(path)


def compare_distributions(previous: int, current: int):
    before_keys, before = distribution_rows(previous)
    after_keys, after = distribution_rows(current)
    if before_keys != after_keys:
        raise ValueError("The rounds contain different source answers")
    directory, _, _ = plot_destination(current)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"score_distribution_round_{previous:03d}_vs_{current:03d}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=after[0].keys())
        writer.writeheader()
        writer.writerows(before + after)
    print(path)
    plot_distributions(directory, previous, current, before + after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pooled", action="store_true", help="Create one figure pooling steps and aircraft")
    mode.add_argument("--distribution-vs", type=int, metavar="ROUND", help="Write a score-frequency CSV and figure for two completed rounds")
    arguments = parser.parse_args()
    if arguments.distribution_vs is not None:
        compare_distributions(arguments.distribution_vs, arguments.round)
    elif arguments.pooled:
        build_pooled(arguments.round)
    else:
        build(arguments.round)
