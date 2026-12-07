"""Mission-independent grid expansion and metric-derived directional requests."""
from itertools import product, combinations
import math
from .storage import fingerprint


def expand(mission, mode='full'):
    axes = mission['axes']
    if not axes:
        raise ValueError('At least one axis is required')
    baseline = {a: c['baseline'] for a, c in axes.items()}
    for a, c in axes.items():
        if not a.replace('_', '').isalnum():
            raise ValueError('Axis names must be safe directory names')
        if not isinstance(c['levels'], list) or len(c['levels']) < 2 or any(v is not None and not isinstance(v, dict) for v in c['levels']):
            raise ValueError('Each axis needs at least two parameter mappings (or null for upstream defaults)')
        if c['metric'] not in ('speed', 'acceleration', 'height') or c['orientation'] not in (-1, 1):
            raise ValueError(f'Invalid axis {a}')
        if not 0 <= c['baseline'] < len(c['levels']):
            raise ValueError(f'Invalid baseline {a}')
        for d, old in (('higher','increase'), ('lower','decrease')):
            choices = c['synonyms'].get(d) or c['synonyms'].get(old)
            if not isinstance(choices, list) or not choices or not all(isinstance(v, str) and v.strip() for v in choices):
                raise ValueError(f'Missing synonyms for {a}/{d}')
    if mode == 'full':
        levels = [dict(zip(axes, v)) for v in product(*(range(len(c['levels'])) for c in axes.values()))]
    elif mode == 'individual':
        levels = [baseline] + [{**baseline, a: i} for a,c in axes.items() for i in range(len(c['levels'])) if i != baseline[a]]
    else:
        raise ValueError('grid_mode must be full or individual')
    baseline_settings = [{'metric': c['metric'], 'params': c['levels'][baseline[a]]} for a,c in axes.items() if c['levels'][baseline[a]] is not None]
    conditions = {'reference': {'levels': baseline, 'settings': baseline_settings}}
    for v in levels:
        if v == baseline:
            continue
        key = '_'.join(f'{a}{v[a]}' for a in axes)
        settings = [{'metric': c['metric'], 'params': c['levels'][v[a]]} for a,c in axes.items() if c['levels'][v[a]] is not None]
        conditions[key] = {'levels': v, 'settings': settings}
    mission['conditions'] = conditions
    mission['enabled_preferences'] = list(conditions)[1:]
    mission['preferences'] = {}
    return mission


def row_levels(row):
    """Read indexed preferences, including both historical generation formats."""
    if 'preference_dict' in row:
        levels = row['preference_dict']
        if (not isinstance(levels, dict) or not levels
                or any(not isinstance(a, str) or not a for a in levels)
                or any(type(v) is not int or v < 0 for v in levels.values())):
            raise ValueError('preference_dict must map axis names to nonnegative integer indices')
        return levels
    if 'levels' in row:
        return row['levels']
    axes, values = row.get('axis'), row.get('preference')
    if (not isinstance(axes, list) or not isinstance(values, list)
            or len(axes) != len(values) or not axes
            or not all(isinstance(a, str) for a in axes)
            or len(set(axes)) != len(axes)
            or any(type(v) is not int or v < 0 for v in values)):
        raise ValueError('Expected aligned unique axis names and nonnegative integer preference indices')
    return dict(zip(axes, values))


def generation_fields(mission, condition, start_id):
    levels = mission['conditions'][condition]['levels']
    return {'schema_version': 5, 'preference_dict': dict(levels),
            'canonical_prompt': mission['task'],
            'reference_episode': (f"{mission['mission']}/{start_id}/reference"
                                  if condition != 'reference' else None)}


def row_condition(row):
    """The condition remains an internal episode/path identifier, not a column."""
    return row.get('condition') or row['episode_id'].rsplit('/', 1)[-1]


def request_key(mission, preferences, task=None):
    return fingerprint([mission, task, sorted(preferences, key=lambda x: x['axis'])])[:24]


def comparisons(rows, config, stats):
    groups = {}
    for r in rows:
        groups.setdefault((r['mission'], r['start_id']), []).append(r)
    for (mission, start), group in groups.items():
        if len({r['episode_id'] for r in group}) != len(group):
            raise ValueError('Duplicate episode')
        axes = config['mission_configs'][mission]['axes']
        for a,b in combinations(group, 2):
            stats['trajectory_pairs'] += 1
            if not all(r['success'] and r.get('initial_state_verified') for r in (a,b)) or any(not a.get(k) or a[k] != b.get(k) for k in ('initial_state_hash','scene_hash','settled_state_hash')):
                stats['invalid_start_or_failure'] += 1
                continue
            directions = []
            for axis,c in axes.items():
                x,y = a['raw_metrics'].get(c['metric']), b['raw_metrics'].get(c['metric'])
                if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
                    stats['missing_axis'] += 1
                elif x == y:
                    stats['tied_axis'] += 1
                else:
                    direction = 'increase' if c['orientation']*(x-y)>0 else 'decrease'
                    ai, bi = row_levels(a)[axis], row_levels(b)[axis]
                    if ai != bi and ((ai > bi) != (direction == 'increase')):
                        stats['level_order_reversals'] += 1
                        stats[f'level_order_reversals/{axis}'] += 1
                    directions.append({'axis':axis, 'direction':direction})
            for n in range(1,len(directions)+1):
                for subset in combinations(directions,n):
                    for reverse in (False,True):
                        prefs = [dict(x, direction=('decrease' if x['direction']=='increase' else 'increase')) if reverse else dict(x) for x in subset]
                        yield mission,start,prefs,(b if reverse else a),(a if reverse else b)


def allow_fixed_speeds(module, settings):
    """Extend upstream's discrete sampler only inside the isolated rollout process."""
    for setting in settings:
        if setting['metric'] != 'speed':
            continue
        params = setting['params']
        low, high = params['min_speed'], params['max_speed']
        if low != high or not math.isfinite(low) or low <= 0:
            raise ValueError('Grid speed levels must specify a finite positive fixed multiplier')
        if low not in module.ALLOWED_SPEED_SCALES:
            module.ALLOWED_SPEED_SCALES = [*module.ALLOWED_SPEED_SCALES, low]


def configure_worker(module, settings):
    """Small process-local overrides; reuse upstream sampling and ramp algorithms."""
    from functools import partial
    allow_fixed_speeds(module, settings)
    for setting in settings:
        if setting['metric'] == 'acceleration':
            limit = setting['params']['max_acc']
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError('Grid acceleration limit must be finite and positive')
            # Upstream's ramp mode ignores max_acc and calls its function with a
            # bound default. Supply that existing function's explicit parameter.
            module.ACC_USE_RAMP = True
            module.ramp_limit_actions = partial(module.ramp_limit_actions, accel_m=limit)
