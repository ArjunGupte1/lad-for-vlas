"""State-level standard errors and paired comparisons for recorded evaluations."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import t, ttest_rel

METRICS = ('task_percent', 'discrete_mean', 'discrete_min', 'discrete_max',
           'continuous_mean', 'continuous_min', 'continuous_max')


def estimate(values):
    """Return mean, sample SE, +/-1 SE bounds, and an untruncated 95% t interval."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Statistics require at least two finite state averages')
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    half_width = float(t.ppf(.975, len(values) - 1) * se)
    return dict(n=len(values), mean=mean, se=se, se_low=mean-se, se_high=mean+se,
                ci95_low=mean-half_width, ci95_high=mean+half_width)


def state_averages(rows):
    """Average requests within each mission/start, gating every metric by success."""
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        if row['eval_id'] in seen:
            raise ValueError('Duplicate evaluation case')
        seen.add(row['eval_id'])
        grouped[row['mission'], row['start_id']].append(row)
    result = {}
    for key, cases in sorted(grouped.items()):
        values = defaultdict(list)
        for row in cases:
            values['task_percent'].append(100. * bool(row['success']))
            for prefix, field, scale in [('discrete', 'bucket', 100.),
                                         ('continuous', 'satisfaction', 1.)]:
                axes = [axis[field] for axis in row['axis_satisfaction'].values()]
                if row['success'] and (not axes or any(v is None or not np.isfinite(v) for v in axes)):
                    raise ValueError('Successful case has missing axis scores')
                for name, reducer in [('mean', np.mean), ('min', np.min), ('max', np.max)]:
                    score = float(reducer(axes) * scale) if row['success'] else 0.
                    values[prefix + '_' + name].append(score)
        result[key] = {'episodes': len(cases),
                       **{name: float(np.mean(values[name])) for name in METRICS}}
    return result


def paired_test(a, b):
    """Two-sided paired t-test; inputs must already be aligned by physical start."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError('Paired samples must have equal shape')
    difference = a - b
    stats = estimate(difference)
    if stats['se'] == 0:
        identical = bool(np.all(difference == 0))
        return {**stats, 'df': len(a)-1, 't': 0. if identical else None,
                'p': 1. if identical else None,
                'status': 'identical' if identical else 'zero_variance_difference'}
    test = ttest_rel(a, b, alternative='two-sided', nan_policy='raise')
    return {**stats, 'df': int(test.df), 't': float(test.statistic),
            'p': float(test.pvalue), 'status': 'ok'}


def holm_adjust(pvalues):
    """Holm-adjust one comparison family; undefined tests remain unreported."""
    values = np.array([1. if p is None else p for p in pvalues])
    order = np.argsort(values)
    adjusted = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    result = np.empty(len(values))
    result[order] = adjusted
    return [None if p is None else float(value) for p, value in zip(pvalues, result)]


def analyze_group(rows_by_mode, group, compare=True):
    """Return state rows, uncertainty, and all paired policy comparisons for a group."""
    case_sets = [{(r['mission'], r['start_id'], r['eval_id']) for r in rows}
                 for rows in rows_by_mode.values()]
    if not case_sets or any(cases != case_sets[0] for cases in case_sets):
        raise ValueError('Policies must contain the same evaluation cases for pairing')
    states = {mode: state_averages(rows) for mode, rows in rows_by_mode.items()}
    keys = sorted(next(iter(states.values())))
    summaries, state_rows, comparisons = [], [], []
    for mode, values in states.items():
        for mission, start in keys:
            state_rows.append(dict(mode=mode, group=group, mission=mission, start_id=start,
                                   **values[mission, start]))
        for metric in METRICS:
            summaries.append(dict(mode=mode, group=group, metric=metric,
                                  **estimate([values[k][metric] for k in keys])))
    for metric in METRICS if compare else ():
        family = []
        for a, b in combinations(states, 2):
            family.append(dict(group=group, metric=metric, mode_a=a, mode_b=b,
                               **paired_test([states[a][k][metric] for k in keys],
                                             [states[b][k][metric] for k in keys])))
        for row, adjusted in zip(family, holm_adjust([row['p'] for row in family])):
            row.update(p_holm=adjusted, significant=adjusted is not None and adjusted < .05,
                       correction_family='policy pairs within group and metric', family_size=len(family))
        comparisons.extend(family)
    return summaries, state_rows, comparisons
