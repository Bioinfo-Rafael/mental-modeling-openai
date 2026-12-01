"""Run from any directory: python analyze.py runs/round_001_text"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from metrics import disagreement_components

ROOT = Path(__file__).resolve().parent
CRITERIA = ('elements.what_now', 'elements.why', 'elements.target', 'elements.wingman_role')
NUMERIC = set('12345')


def read_scores(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        names = header[2:]
        if header[:2] != ['event_id', 'criterion_id'] or not all(names) or not names or len(set(names)) != len(names):
            raise ValueError(f'Invalid header: {path}')
        rows = {}
        for event, criterion, *values in reader:
            key = event, criterion
            if not event or key in rows or criterion not in CRITERIA or len(values) != len(names):
                raise ValueError(f'Invalid or duplicate row: {key}')
            if any(v not in NUMERIC | {'cannot_judge', 'not_applicable'} for v in values):
                raise ValueError(f'Unknown judgement: {key}')
            rows[key] = values
    return names, rows


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(directory):
    humans, h = read_scores(ROOT / 'human.csv')
    models, llm = read_scores(directory / 'llm.csv')
    if h.keys() != llm.keys() or set(humans) & set(models):
        raise ValueError('Both inputs must cover identical keys and have distinct rater names')
    names = humans + models
    summaries, pairs, auxiliary, diagnostics, distributions = [], [], [], [], []
    for criterion in CRITERIA:
        values = [row + llm[key] for key, row in h.items() if key[1] == criterion]
        x = np.array([row for row in values if all(v in NUMERIC for v in row)],
                     dtype=int).reshape(-1, len(names))
        n = len(x)
        unanimous = int((x == x[:, :1]).all(axis=1).sum())
        matches = 0
        comparisons = 0
        for j, k in combinations(range(len(names)), 2):
            equal = int((x[:, j] == x[:, k]).sum())
            matches += equal
            comparisons += n
            pairs.append(dict(criterion=criterion, left=names[j], right=names[k], n=n,
                              equal=equal, unequal=n-equal, agreement=equal/n if n else np.nan,
                              disagreement=(n-equal)/n if n else np.nan))
        coefficients = {}
        for metric, (do, de, coefficient) in disagreement_components(x).items():
            diagnostics.append(dict(criterion=criterion, metric=metric, n=n,
                                    Do=do, De=de, coefficient=coefficient))
            coefficients[metric] = coefficient
        summaries.append(dict(criterion=criterion, **{key: coefficients[key] for key in
            ('conger', 'conger_linear', 'conger_quadratic', 'alpha_nominal', 'alpha_interval')}))
        for name, scores in zip(names, x.T):
            frequencies = np.bincount(scores, minlength=6)
            distributions.append(dict(criterion=criterion, rater=name, n=n,
                                      mean=scores.mean() if n else np.nan,
                                      variance=scores.var() if n else np.nan,
                                      **{f'score_{i}': frequencies[i] for i in range(1, 6)}))
        auxiliary.append(dict(criterion=criterion, total=len(values), included=n,
                              excluded=len(values)-n, unanimous=unanimous, split=n-unanimous,
                              unanimous_rate=unanimous/n if n else np.nan,
                              split_rate=(n-unanimous)/n if n else np.nan,
                              pair_agreement=matches/comparisons if comparisons else np.nan,
                              pair_disagreement=(comparisons-matches)/comparisons if comparisons else np.nan))
    write_rows(directory / 'summary.csv', summaries)
    write_rows(directory / 'disagreement.csv', diagnostics)
    write_rows(directory / 'rater_scores.csv', distributions)
    write_rows(directory / 'auxiliary.csv', auxiliary)
    write_rows(directory / 'pairs.csv', pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    run(parser.parse_args().directory)
