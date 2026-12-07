"""Shared percentile ties, fixed FPL labels, and compatible DPO requests."""
from itertools import combinations, product
import math
from pathlib import Path
import json
import numpy as np
from .storage import fingerprint, atomic_json


def fit_thresholds(rows, config, percentile_gap=10):
    if not math.isfinite(percentile_gap) or percentile_gap < 0:
        raise ValueError('percentile_gap must be finite and nonnegative')
    unique = {}
    for row in rows:
        key = row['mission'], row['episode_id']
        if key in unique:
            raise ValueError('Duplicate calibration episode')
        unique[key] = row
    thresholds = {}
    for mission, mc in config['mission_configs'].items():
        thresholds[mission] = {}
        for axis, spec in mc['axes'].items():
            values = [r['raw_metrics'].get(spec['metric']) for r in unique.values()
                      if r['mission'] == mission and r['success']]
            values = [v for v in values if v is not None and math.isfinite(v)]
            if not values:
                raise ValueError(f'No calibration values for {mission}/{axis}')
            lo, hi = np.percentile(values, [16, 84])
            thresholds[mission][axis] = {'p16': float(lo), 'p84': float(hi),
                'threshold': float((hi-lo)/68*percentile_gap), 'count': len(values),
                'zero_spread': bool(hi == lo)}
    return {'schema_version': 1, 'percentile_gap': percentile_gap,
            'mission_config_hash': fingerprint(config['mission_configs']),
            'source_hash': fingerprint(rows), 'thresholds': thresholds}


def resolve_thresholds(dataset, rows, config, path=None, percentile_gap=10):
    if path:
        result = json.loads(Path(path).read_text())
    elif not dataset.remote:
        target = Path(dataset.root) / 'calibration/tie_thresholds.json'
        if target.exists():
            result = json.loads(target.read_text())
        else:
            result = fit_thresholds(rows, config, percentile_gap)
            atomic_json(target, result)
    else:
        # Remote workflows use an explicit frozen local sidecar when available.
        result = fit_thresholds(rows, config, percentile_gap)
    if result['mission_config_hash'] != fingerprint(config['mission_configs']):
        raise ValueError('Tie thresholds do not match mission config')
    if result['percentile_gap'] != percentile_gap:
        raise ValueError('Tie threshold setting changed; provide matching frozen thresholds')
    for mission, mc in config['mission_configs'].items():
        for axis in mc['axes']:
            value = result['thresholds'][mission][axis]['threshold']
            if not math.isfinite(value) or value < 0:
                raise ValueError('Tie thresholds must be finite and nonnegative')
    return result


def metric_pairs(rows, config, thresholds, counts):
    groups = {}
    for row in rows:
        groups.setdefault((row['mission'], row['start_id']), []).append(row)
    for (mission, start), group in sorted(groups.items()):
        if len({r['episode_id'] for r in group}) != len(group):
            raise ValueError('Duplicate episode')
        for a, b in combinations(sorted(group, key=lambda r: r['episode_id']), 2):
            counts['trajectory_pairs'] += 1
            keys = ('initial_state_hash', 'scene_hash', 'settled_state_hash')
            if not all(r['success'] and r.get('initial_state_verified') for r in (a,b)) or any(not a.get(k) or a[k] != b.get(k) for k in keys):
                counts['invalid_start_or_failure'] += 1
                continue
            labels, gaps = {}, {}
            for axis, spec in config['mission_configs'][mission]['axes'].items():
                x, y = (r['raw_metrics'].get(spec['metric']) for r in (a,b))
                if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
                    counts['missing_axis'] += 1
                    continue
                delta = spec['orientation'] * (x-y)
                tolerance = thresholds['thresholds'][mission][axis]['threshold']
                labels[axis] = .5 if abs(delta) <= tolerance else int(delta > 0)
                gaps[axis] = abs(delta)
            if labels:
                yield mission, start, a, b, labels, gaps


def requests(labels):
    """Never drop an axis subset: derive winning directions; expand tied axes."""
    for n in range(1, len(labels)+1):
        for axes in combinations(labels, n):
            strict = [a for a in axes if labels[a] != .5]
            targets = (1, 0) if strict else (.5,)
            for target in targets:
                choices = [('higher','lower') if labels[a] == .5 else
                           ('higher' if labels[a] == target else 'lower',) for a in axes]
                for directions in product(*choices):
                    prefs = [{'axis': a, 'direction': d} for a,d in zip(axes,directions)]
                    oriented = {a: labels[a] if d == 'higher' else 1-labels[a]
                                for a,d in zip(axes,directions)}
                    yield prefs, target, oriented


def synonyms(spec, direction):
    # Frozen older missions used increase/decrease; new exports always higher/lower.
    old = {'higher':'increase', 'lower':'decrease'}[direction]
    return spec['synonyms'].get(direction) or spec['synonyms'][old]
