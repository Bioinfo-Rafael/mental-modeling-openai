"""Freeze requests, exact prompts, data hashes and implementation before Batch submission."""
import difflib
import hashlib
import json
from .common import HERE, ROOT, ex, batch, lag
from .dataset import build_samples


def prompt_spec():
    folder = HERE / 'prompts/sliding_n1_v1'
    comparison = ex.read_json(folder / 'changes/provenance.json')
    comparison.update(baseline_templates={}, diffs={})
    templates = {}
    for role in ('system', 'user'):
        current = (folder / f'{role}.txt').read_text()
        baseline = (folder / f'changes/baseline_{role}.txt').read_text()
        for key, content in [('baseline_sha256', baseline), ('proposal_sha256', current)]:
            if hashlib.sha256(content.encode()).hexdigest() != comparison[key][role]:
                raise ValueError(f'{role} hash differs; version the prompt and provenance')
        diff = ''.join(difflib.unified_diff(
            baseline.splitlines(True), current.splitlines(True),
            fromfile=f'20_foresight_LAG/{role}.txt', tofile=f'sliding_n1_v1/{role}.txt'))
        if diff != (folder / f'changes/{role}.diff').read_text():
            raise ValueError(f'Stale {role} diff')
        templates[role] = dict(content=current, sha256=hashlib.sha256(current.encode()).hexdigest(),
                               path=str((folder / f'{role}.txt').relative_to(ROOT)))
        comparison['baseline_templates'][role] = baseline
        comparison['diffs'][role] = diff
    comparison['change_notes'] = (folder / 'changes/README.md').read_text()
    return dict(version='sliding-n1-v1', variant='sliding_n1_v1', templates=templates,
                output_format='aircraft_intentions_json', comparison=comparison,
                description='31時点の観測窓を15stepずつ移動。n=1、solのみ。',
                length=dict(max_words=55, target_sentences=[1, 1], max_sentences=1))


def messages(window, spec):
    data = '\n'.join(json.dumps(block, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                     for block in window['blocks'])
    fields = {k: v for k, v in window.items() if k != 'blocks'}
    return [dict(role='system', content=spec['templates']['system']['content']),
            dict(role='user', content=spec['templates']['user']['content'].format(**fields, window_data=data))]


def make_plan():
    config = ex.read_json(HERE / 'configs/sliding_n1_v1.json')
    if tuple(config[k] for k in ('history', 'stride', 'start_step', 'offset', 'horizon', 'repeats')) != (31, 15, 0, 1, 30, 1):
        raise ValueError('v1 requires H=31, stride=15, start=0, n=1, horizon=30, repeats=1')
    if config['models'] != ['gpt-5.6-sol'] or config['request_options'] != {'reasoning_effort': 'medium'}:
        raise ValueError('v1 requires the experiment 20 sol model with medium reasoning')
    if config['boundary_policy'] != 'complete_input_keep_partial_target' or config['prompt_version'] != 'sliding_n1_v1':
        raise ValueError('Unsupported boundary policy or prompt version')
    spec = prompt_spec()
    csv = lag.PROCESSED / f"{config['episode_id']}.csv"
    samples, excluded = build_samples(lag.load_episode(csv), config)
    plan = dict(schema_version='1.0', experiment='21_foresight_LAG2', config=config,
                prompt_version=spec['version'], prompt_variant=spec['variant'], prompt_spec=spec,
                request_options=config['request_options'], samples=samples, queries=[],
                excluded_windows=excluded, reference_url=None,
                reference_kind='recorded_future_for_manual_review')
    for sid, sample in samples.items():
        sample['messages'] = messages(sample['window'], spec)
        q = dict(sample_id=sid, model=config['models'][0], requested_model=config['models'][0],
                 model_alias='sol', repeat_id=1, condition_id='gpt-5.6-sol/n+1/H31/stride15')
        q['request_sha256'] = ex.digest(ex.request_for(plan, q))
        q['query_id'] = ex.digest(q)
        plan['queries'].append(q)
    paths = [p for p in HERE.rglob('*') if p.is_file() and
             not set(p.relative_to(HERE).parts) & {'results', 'tests', '__pycache__', '.pytest_cache'}]
    paths += [csv, csv.parent / 'manifest.json']
    paths += [ROOT / 'experiments/13_LAG/lag_data' / name for name in ('dataset.py', 'definitions.py', '__init__.py')]
    paths += [ROOT / 'experiments/18_desicion_LAG/decision_experiment/dataset.py']
    paths += [ROOT / 'experiments/17_commentary_LAG/commentary_experiment' / name
              for name in ('execution.py', 'batch.py', 'evaluation.py', 'prompts.py', 'config.py', '__init__.py')]
    plan['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(set(paths))}
    plan['counts'] = dict(samples=len(samples), excluded_windows=len(excluded), models=1,
                          input_conditions=1, model_conditions=1, repeats=1, requests=len(plan['queries']),
                          complete_targets=sum(s['target_coverage']['complete'] for s in samples.values()),
                          partial_targets=sum(not s['target_coverage']['complete'] for s in samples.values()))
    plan['plan_id'] = ex.digest(plan)
    ex.verify_plan(plan)
    return plan


def save_plan(plan, directory):
    ex.save_plan(plan, directory)
    ex.write_json(directory / 'excluded_windows.json', plan['excluded_windows'])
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
