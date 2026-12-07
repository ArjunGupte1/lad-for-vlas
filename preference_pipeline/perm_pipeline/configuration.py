"""Resolved, frozen experiment configuration. No simulator imports."""
import hashlib
import json
import math
from pathlib import Path
import yaml
from .storage import fingerprint


def load_yaml(path):
    path = Path(path)
    # Runtime configs are JSON. YAML 1.1 reads JSON's `1e-06` as a string.
    text = path.read_text()
    result = json.loads(text) if path.suffix.lower() == '.json' else yaml.safe_load(text)
    if not isinstance(result, dict):
        raise ValueError(f'Expected a mapping in {path}')
    return result


def finite_float(value, name, minimum=0.):
    """Normalize numeric settings (including YAML scientific-notation strings)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be a finite number >= {minimum}') from None
    if isinstance(value, bool) or not math.isfinite(number) or number < minimum:
        raise ValueError(f'{name} must be a finite number >= {minimum}')
    return number


def integer_setting(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def generation_config(path, **overrides):
    path = Path(path).resolve()
    cfg = load_yaml(path)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    missions = {}
    for relative in cfg['missions']:
        mission = load_yaml(path.parent / relative)
        name = mission['mission']
        if name in missions or not name.replace('_', '').replace('-', '').isalnum():
            raise ValueError(f'Invalid/duplicate mission: {name}')
        if 'axes' in mission:
            from .grid import expand
            expand(mission, cfg.get('grid_mode', 'full'))
        for condition in ([] if 'axes' in mission else mission['enabled_preferences']):
            pref = mission['preferences'][condition]
            if '/' in condition or condition in ('.', '..', 'reference'):
                raise ValueError('Preference names must be safe directory names')
            if pref['metric'] not in ('speed', 'acceleration', 'height') or pref['direction'] not in (-1, 1):
                raise ValueError(f'Unsupported metric or direction: {condition}')
            if not isinstance(pref['params'], dict):
                raise ValueError('Preference params must be a mapping')
        if len(set(mission['enabled_preferences'])) != len(mission['enabled_preferences']):
            raise ValueError('Duplicate enabled preferences')
        missions[name] = mission
    cfg['mission_configs'] = missions
    for key in ('num_starts', 'workers', 'max_attempts_per_preference', 'max_reference_attempts'):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    cfg['seed'] = int(cfg['seed'])
    cfg['schema_version'] = 3 if any('axes' in m for m in missions.values()) else 2
    return cfg


def stable_seed(*parts):
    return int(fingerprint(parts)[:8], 16) % (2**31 - 1)


def split_for(initial_id, seed, fractions):
    u = int(hashlib.sha256(f'{seed}:{initial_id}'.encode()).hexdigest()[:16], 16) / 2**64
    return 'train' if u < fractions[0] else ('validation' if u < sum(fractions[:2]) else 'test')
