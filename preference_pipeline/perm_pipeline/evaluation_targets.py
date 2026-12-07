"""Resolve FPL conditioning targets without loading a policy or changing normalization."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .configuration import finite_float, integer_setting


def validate_target_settings(config):
    mode = config.get('target_mode', 'fixed')
    if mode not in ('fixed', 'percentile'):
        raise ValueError('target_mode must be fixed or percentile')
    if mode == 'fixed':
        if finite_float(config.get('target', .9), 'target') == 0:
            raise ValueError('target must be positive')
        return {}
    if config.get('target_split', 'train') not in ('train', 'all'):
        raise ValueError('target_split must be train or all')
    levels = config.get('target_percentiles')
    if not isinstance(levels, dict) or not levels:
        raise ValueError('target_percentiles requires per-axis lower/higher percentiles')
    result = {}
    for axis, pair in levels.items():
        if not isinstance(axis, str) or not axis or not isinstance(pair, dict) or set(pair) != {'lower', 'higher'}:
            raise ValueError('Each target_percentiles axis needs lower and higher')
        values = {d: finite_float(v, f'{axis}.{d} percentile') for d, v in pair.items()}
        if not values['lower'] < values['higher'] <= 100:
            raise ValueError('Percentiles must satisfy 0 <= lower < higher <= 100')
        result[axis] = values
    return result


def resolve_numeric_targets(config, info):
    """Use saved learned-reward z values; never standardize the selected split again."""
    levels = validate_target_settings(config)
    axes = info['axes']
    if config.get('target_mode', 'fixed') == 'fixed':
        target = float(config.get('target', .9))
        return {a: {'lower': -target, 'higher': target} for a in axes}, None
    if set(levels) != set(axes):
        raise ValueError('target_percentiles axes must match the FPL checkpoint')
    source = config.get('target_scores_file')
    if source:
        # The submission and the evaluation container use the same repository-relative layout.
        source = Path(__file__).resolve().parents[2] / Path(source).expanduser()
    else:
        source = Path(info['database_dir']).expanduser()/'meta/fpl_scores.json'
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if config.get('target_scores_sha256') and digest != config['target_scores_sha256']:
        raise ValueError('Target score metadata checksum mismatch')
    scores = json.loads(data)
    if scores['axes'] != axes or any(scores[key] != info[key] for key in ('z_mean', 'z_std')):
        raise ValueError('Target score axes/normalization differ from the FPL checkpoint')
    split = config.get('target_split', 'train')
    episodes = [e for e in scores['episodes'] if split == 'all' or e['split'] == split]
    values = np.asarray([e['scores_z'] for e in episodes], dtype=float)
    if values.shape != (len(episodes), len(axes)) or not len(episodes) or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite per-episode z scores')
    decimals = integer_setting(info['decimal_places'], 'decimal_places', minimum=0)
    raw, rounded = {}, {}
    for i, axis in enumerate(axes):
        raw[axis] = {d: float(np.percentile(values[:, i], levels[axis][d])) for d in ('lower', 'higher')}
        rounded[axis] = {d: float(f'{v:.{decimals}f}') for d, v in raw[axis].items()}
        if rounded[axis]['lower'] >= rounded[axis]['higher']:
            raise ValueError(f'{axis} targets collapse after checkpoint prompt rounding')
    return rounded, dict(mode='percentile', scores_file=str(source), scores_sha256=digest,
        split=split, episodes=len(episodes), percentiles=levels, unrounded_targets=raw,
        targets=rounded, decimal_places=decimals, z_mean=scores['z_mean'], z_std=scores['z_std'])
