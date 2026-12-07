"""Raw trajectory metrics and upstream scoring; no calibration inferred at eval time."""
import importlib
import numpy as np
import h5py
from .upstream import _namespace, source_root


def metric_class(name):
    namespace = _namespace(source_root()) + '.Preference.low_level.'
    module, cls = {'speed': ('speed', 'SpeedRangePreference'),
                   'acceleration': ('speed', 'AccRangePreference'),
                   'height': ('trajectory', 'HeightOffsetPreference')}[name]
    return getattr(importlib.import_module(namespace + module), cls)


def raw_metrics(path, group=None):
    from .states import positions_from_states
    with h5py.File(path, 'r') as f:
        if group is None:
            keys = list(f['data'])
            if len(keys) != 1:
                raise ValueError('Specify --group for an HDF5 containing multiple episodes')
            group = '/data/' + keys[0]
        g = f[group]
        states, dones = g['states'][:], g['dones'][:]
        if len(states) != len(dones) or len(g['actions']) != len(dones):
            raise ValueError('States/actions/task-success flags are not aligned')
        if not len(dones) or not np.isin(dones, [0, 1]).all():
            raise ValueError('Expected nonempty binary task-success flags')
        xml = g.attrs['model_file']
        if isinstance(xml, bytes):
            xml = xml.decode()
        positions = positions_from_states(xml, states)
        base_z = positions_from_states(xml, states[:1], 'robot0_base')[0, 2]
    values = {}
    for name in ('speed', 'acceleration', 'height'):
        metric = metric_class(name)()
        metric.reset(None)
        if name == 'height':
            metric._base_z = float(base_z)
        for pos, done in zip(positions, dones):
            metric.trace.record_arrays(pos)
            if done:
                metric.mark_success()
        value = metric.final_raw()
        values[name] = float(value) if value is not None and np.isfinite(value) else None
    return {'raw_metrics': values, 'success': bool(np.any(dones)), 'num_steps': len(dones),
            'group': group, 'metric_protocol': 'upstream-v1-whole-episode-speed'}


def score(raw, preference, anchors):
    metric = metric_class(preference['metric'])(**preference['params'])
    metric.naive_anchor, metric.pref_anchor = anchors['reference_median'], anchors['preference_median']
    if raw is None or not np.isfinite(raw) or not anchors['valid']:
        return {'satisfaction': None, 'bucket': None}
    return {'satisfaction': metric.satisfaction(raw), 'bucket': metric.mapped_satisfaction(raw)}
