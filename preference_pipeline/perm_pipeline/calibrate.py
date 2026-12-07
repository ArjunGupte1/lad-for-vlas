"""Freeze per-mission/condition median anchors from a successful-trajectory manifest."""
import argparse
import math
import statistics
from .storage import Dataset, atomic_json, fingerprint, output_path


def calibrate(root, manifest='generation/trajectories.jsonl'):
    dataset = Dataset(root)
    cfg, rows = dataset.json('config.json'), dataset.rows(manifest)
    if any('axes' in m for m in cfg['mission_configs'].values()):
        from .grid_calibration import calibrate_grid
        return {**calibrate_grid(cfg, rows), 'source_manifest': manifest}
    anchors = {}
    for mission, mc in cfg['mission_configs'].items():
        anchors[mission] = {}
        for condition in mc['enabled_preferences']:
            pref = mc['preferences'][condition]
            groups = {}
            for role in ('reference', condition):
                by_start = {}
                for row in rows:
                    value = row.get('raw_metrics', {}).get(pref['metric'])
                    if row['mission'] == mission and row['condition'] == role and row['success'] and value is not None and math.isfinite(value):
                        if row['start_id'] in by_start:
                            raise ValueError('Multiple accepted trajectories for the same start/condition')
                        by_start[row['start_id']] = value
                groups[role] = by_start
            refs, prefs = groups['reference'], groups[condition]
            ref = statistics.median(refs.values()) if refs else None
            target = statistics.median(prefs.values()) if prefs else None
            gap = None if ref is None or target is None else pref['direction'] * (target - ref)
            anchors[mission][condition] = {
                'reference_median': ref, 'preference_median': target,
                'reference_count': len(refs), 'preference_count': len(prefs),
                'overlapping_starts': len(set(refs) & set(prefs)),
                'raw_bucket_boundaries': [
                    {'satisfaction': percent, 'raw': ref + (target - ref) * percent / 100}
                    for percent in (0, 40, 70, 95, 100)
                ] if ref is not None and target is not None else [],
                'valid': gap is not None and gap > 1e-9,
                'reason': 'ok' if gap is not None and gap > 1e-9 else 'missing, equal, or reversed anchors',
            }
    return {'schema_version': 2, 'mission_config_hash': fingerprint(cfg['mission_configs']),
            'metric_protocol': 'upstream-v1-whole-episode-speed',
            'source_manifest': manifest, 'source_manifest_hash': fingerprint(rows),
            'anchors': anchors, 'buckets': [[95, 1.0], [70, .75], [40, .25], [0, 0.0]],
            'note': 'Medians across successful starts; not necessarily matched subsets. Freeze before policy evaluation.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--manifest', default='generation/trajectories.jsonl')
    p.add_argument('--output', help='Default: <run>/calibration/anchors.json')
    a = p.parse_args()
    result = calibrate(a.root, a.manifest)
    atomic_json(output_path(a.root, a.output, 'calibration/anchors.json'), result)


if __name__ == '__main__':
    main()
