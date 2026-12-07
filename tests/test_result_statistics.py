"""Check the independent unit, paired alignment, and uncertainty calculations."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from result_statistics import analyze_group, estimate, holm_adjust, paired_test, state_averages


def case(start, index, success=True, bucket=.5):
    return dict(eval_id=f'{start}_{index}', mission='pudding', start_id=start, success=success,
                axis_satisfaction={'speed': {'bucket': bucket, 'satisfaction': 80.}})


def test_standard_error_uses_sample_variance():
    result = estimate([0., 50., 100.])
    assert result['mean'] == 50.
    assert result['se'] == pytest.approx(50. / np.sqrt(3))
    assert result['se_low'] == pytest.approx(50-result['se'])
    assert result['ci95_high'] > result['se_high']


def test_average_within_starts_and_gate_failures_before_uncertainty():
    rows = [case('a', 0), case('a', 1, False), case('b', 0)]
    states = state_averages(rows)
    assert states['pudding', 'a']['discrete_mean'] == 25.
    assert states['pudding', 'a']['continuous_mean'] == 40.
    estimates, _, _ = analyze_group({'model': rows}, 'single')
    stat = next(r for r in estimates if r['metric'] == 'discrete_mean')
    assert stat['n'] == 2
    assert stat['mean'] == 37.5  # Equal state weights, not 100/3 per episode.
    assert stat['se'] == 12.5


def test_pairs_match_by_start_even_if_rows_are_reordered():
    a = [case('a', 0, bucket=1.), case('b', 0), case('c', 0, bucket=.25)]
    b = [case('c', 0, bucket=0.), case('b', 0, bucket=.25), case('a', 0, bucket=.5)]
    _, _, tests = analyze_group({'a': a, 'b': b}, 'single')
    result = next(r for r in tests if r['metric'] == 'discrete_mean')
    expected = ttest_rel([100, 50, 25], [50, 25, 0])
    assert result['t'] == pytest.approx(expected.statistic)
    assert result['p'] == pytest.approx(expected.pvalue)
    assert result['n'] == 3
    with pytest.raises(ValueError, match='same evaluation cases'):
        analyze_group({'a': a, 'b': b[:-1]}, 'single')


def test_holm_and_zero_variance_cases():
    assert holm_adjust([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert paired_test([100, 100], [100, 100])['p'] == 1.
    undefined = paired_test([100, 100], [0, 0])
    assert undefined['p'] is None
    assert undefined['status'] == 'zero_variance_difference'
    assert holm_adjust([None, .01])[0] is None
