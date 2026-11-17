"""Freeze one prompt version, its two input conditions, and API payloads."""
import difflib
import hashlib
import json
import re

from .common import HERE, ROOT, ex, batch, lag, foresight_dataset


def prompt_spec(variant='causal_strategy_v1'):
    if not re.fullmatch(r'[a-z][a-z0-9_]*', variant):
        raise ValueError('Invalid prompt variant name')
    folder = HERE / 'prompts' / variant
    if not folder.is_dir():
        raise ValueError('Unknown prompt variant')
    comparison = ex.read_json(folder / 'changes/provenance.json')
    comparison.update(baseline_templates={}, diffs={})
    templates = {}
    for role in ('system', 'user'):
        current = (folder / f'{role}.txt').read_text()
        baseline = (folder / 'changes' / f'baseline_{role}.txt').read_text()
        if hashlib.sha256(baseline.encode()).hexdigest() != comparison['baseline_sha256'][role]:
            raise ValueError(f'Baseline {role} hash differs')
        if hashlib.sha256(current.encode()).hexdigest() != comparison['proposal_sha256'][role]:
            raise ValueError(f'Prompt {role} changed; create a new version')
        diff = ''.join(difflib.unified_diff(
            baseline.splitlines(True), current.splitlines(True),
            fromfile=f'{comparison["source_run"]}/{role}.txt',
            tofile=f'23_causal_strategy_LAG/{variant}/{role}.txt'))
        if diff != (folder / 'changes' / f'{role}.diff').read_text():
            raise ValueError(f'Stale {role} diff')
        comparison['baseline_templates'][role] = baseline
        comparison['diffs'][role] = diff
        templates[role] = dict(content=current, sha256=hashlib.sha256(current.encode()).hexdigest(),
                               path=str((folder / f'{role}.txt').relative_to(ROOT)))
    comparison['change_notes'] = (folder / 'changes/README.md').read_text()
    return dict(version=variant.replace('_', '-'), variant=variant,
                templates=templates, comparison=comparison, output_format='team_a_three_sections_json',
                length=dict(max_words_per_field=250))


def messages(window, spec):
    data = '\n'.join(json.dumps(block, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                     for block in window['blocks'])
    fields = {k: v for k, v in window.items() if k != 'blocks'}
    return [dict(role='system', content=spec['templates']['system']['content']),
            dict(role='user', content=spec['templates']['user']['content'].format(**fields, window_data=data))]


def make_plan(variant='causal_strategy_v1'):
    config = ex.read_json(HERE / 'configs' / f'{variant}.json')
    if (config['history_before'], config['horizon'], config['offsets'], config['repeats']) != (30, 30, [1, 30], 1):
        raise ValueError('Required conditions are history=30, horizon=30, offsets=[1,30], repeats=1')
    if config['models'] != ['gpt-5.6-sol'] or config['request_options'] != {'reasoning_effort': 'medium'}:
        raise ValueError('Only gpt-5.6-sol with medium reasoning is supported')
    if config['boundary_policy'] != 'exclude_event_from_all_conditions' or config['prompt_version'] != variant:
        raise ValueError('Unsupported boundary policy or prompt version')
    spec = prompt_spec(variant)
    annotations_path = ROOT / 'experiments/20_foresight_LAG/data/annotations_v1.json'
    annotations = ex.read_json(annotations_path)
    if annotations['episode_id'] != config['episode_id']:
        raise ValueError('Annotation episode differs')
    csv = lag.PROCESSED / f"{config['episode_id']}.csv"
    samples, excluded = foresight_dataset.build_samples(lag.load_episode(csv), annotations, config)
    plan = dict(schema_version='1.0', experiment='23_causal_strategy_LAG', config=config,
                prompt_version=spec['version'], prompt_variant=variant, prompt_spec=spec,
                request_options=config['request_options'], samples=samples, queries=[],
                annotations=annotations, excluded_events=excluded,
                reference_kind='hindsight_model_output_not_ground_truth')
    for sid, sample in samples.items():
        sample['messages'] = messages(sample['window'], spec)
        model = config['models'][0]
        q = dict(sample_id=sid, model=model, requested_model=model, model_alias='sol',
                 repeat_id=1, condition_id=f"{model}/n{sample['offset']:+d}")
        q['request_sha256'] = ex.digest(ex.request_for(plan, q))
        q['query_id'] = ex.digest(q)
        plan['queries'].append(q)
    paths = list((HERE / 'causal_strategy_experiment').glob('*.py')) + [HERE / 'run.py']
    paths += [HERE / 'configs' / f'{variant}.json']
    paths += [p for p in (HERE / 'prompts' / variant).rglob('*') if p.is_file()]
    paths += [annotations_path, csv, csv.parent / 'manifest.json']
    paths += [ROOT / 'experiments/13_LAG/lag_data' / name for name in ('dataset.py', 'definitions.py', '__init__.py')]
    paths += [ROOT / 'experiments/18_desicion_LAG/decision_experiment/dataset.py']
    paths += [ROOT / 'experiments/20_foresight_LAG/foresight_experiment/dataset.py']
    paths += [ROOT / 'experiments/17_commentary_LAG/commentary_experiment' / name
              for name in ('execution.py', 'batch.py', 'evaluation.py', 'prompts.py', 'config.py', '__init__.py')]
    plan['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(set(paths))}
    plan['counts'] = dict(events=len(samples) // 2, excluded_events=len(excluded), samples=len(samples),
                          models=1, input_conditions=2, model_conditions=2, repeats=1,
                          requests=len(plan['queries']))
    plan['plan_id'] = ex.digest(plan)
    ex.verify_plan(plan)
    return plan


def save_plan(plan, directory):
    ex.save_plan(plan, directory)
    ex.write_json(directory / 'annotations.json', plan['annotations'])
    ex.write_json(directory / 'excluded_events.json', plan['excluded_events'])
    for sid, sample in plan['samples'].items():
        ex.write_json(directory / 'windows' / f'{sid}.json', sample['window'])
    for relative in plan['source_sha256']:
        if relative.endswith('.py'):
            dest = directory / 'code' / relative
            content = (ROOT / relative).read_bytes()
            if dest.exists() and dest.read_bytes() != content:
                raise ValueError(f'Code snapshot differs: {relative}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    batch.prepare(plan, directory)
