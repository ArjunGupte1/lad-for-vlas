"""Compute raw preference value and frozen-anchor satisfaction for a new rollout HDF5."""
import argparse
import json
from pathlib import Path
from .storage import Dataset, atomic_json, fingerprint, output_path
from .trajectory_metrics import raw_metrics, score


def evaluate(path, config, calibration, mission, condition, group=None):
    if fingerprint(config['mission_configs']) != calibration['mission_config_hash']:
        raise ValueError('Calibration does not match mission/preference configuration')
    result = raw_metrics(path, group)
    if result['metric_protocol'] != calibration['metric_protocol']:
        raise ValueError('Metric protocol mismatch')
    if 'axes' in config['mission_configs'][mission]:
        from .grid_calibration import evaluate_grid
        return evaluate_grid(result, config, calibration, mission, condition)
    pref = config['mission_configs'][mission]['preferences'][condition]
    anchors = calibration['anchors'][mission][condition]
    result.update(mission=mission, condition=condition, preference=pref['preference'], axis=pref['axis'])
    result['preference_value'] = result['raw_metrics'][pref['metric']]
    result.update(score(result['preference_value'], pref, anchors))
    result['success_gated_satisfaction'] = result['bucket'] if result['success'] else 0.0
    result['anchors'] = anchors
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, help='Dataset root containing frozen config.json')
    p.add_argument('--calibration', help='Default: <run>/calibration/anchors.json')
    p.add_argument('--hdf5', required=True)
    p.add_argument('--group')
    p.add_argument('--mission', required=True)
    p.add_argument('--preference', required=True, help='Grid: speed:higher,acceleration:lower,height:higher; legacy: faster')
    p.add_argument('--output', help='Default: <run>/evaluation/<mission>_<preference>.json')
    a = p.parse_args()
    dataset = Dataset(a.root)
    calibration = json.loads(Path(a.calibration).read_text()) if a.calibration else dataset.json('calibration/anchors.json')
    result = evaluate(a.hdf5, dataset.json('config.json'), calibration,
                      a.mission, a.preference, a.group)
    atomic_json(output_path(a.root, a.output, f'evaluation/{a.mission}_{a.preference}.json'), result)


if __name__ == '__main__':
    main()
