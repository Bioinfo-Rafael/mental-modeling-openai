"""Causal, fixed-stride observations; future coverage is evaluation metadata only."""
from copy import deepcopy
from .common import records


def build_samples(frame, config):
    if frame.duplicated(['step', 'object_id']).any():
        raise ValueError('Duplicate step/object key')
    blocks = records.build_blocks(frame)
    if not blocks:
        raise ValueError('No complete action time points')
    samples, excluded = {}, []
    last = max(blocks)
    # Do not append a shifted terminal window: every start is on the 15-step grid.
    for start in range(config['start_step'], last + 1, config['stride']):
        cutoff = start + config['history'] - 1
        missing = [s for s in range(start, cutoff + 1) if s not in blocks]
        if missing:
            excluded.append(dict(start=start, cutoff=cutoff, reason='incomplete_input_window',
                                 missing_steps=missing))
            continue
        t = cutoff - config['offset']
        end = t + config['horizon']
        window = deepcopy(records.window(blocks, cutoff, config['history']))
        window.update(target_start_step=t, target_end_step=end,
                      target_start_time_s=round(t * .2, 1), target_end_time_s=round(end * .2, 1))
        for block in window['blocks']:
            block['relative_step'] = block['step'] - cutoff
        missing_target = [s for s in range(t, end + 1) if s not in blocks]
        sid = f'window_{start:04d}_{cutoff:04d}'
        samples[sid] = dict(
            episode_id=config['episode_id'], target_id='all', task='foresight',
            observation_scope='all_aircraft_missiles', H=config['history'],
            sample_number=len(samples), start=start, target_step=t, offset=config['offset'],
            condition_kind='forecast', target_interval=[t, end], observation_cutoff=cutoff,
            target_coverage=dict(complete=not missing_target, missing_steps=missing_target,
                                 available_steps=[s for s in range(t, end + 1) if s in blocks]),
            window=window)
    if not samples:
        raise ValueError('No complete observation windows')
    return samples, excluded
