"""Submission checks: recorded evidence, shared anchors, CPU reproducibility."""
from pathlib import Path
import importlib.util
import csv
import json
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from reproduce_results import verify_artifacts, evaluate, MODES


def test_report_reproduces_all_four_profiles(tmp_path):
    verify_artifacts()
    table, training, cfg=evaluate(tmp_path)
    expected={'pi05-libero-english':(260,28.733974358974358,50.38682125896835),
              'fpl-english':(259,14.214743589743591,50.7746251440266),
              'distilled-english':(245,41.15384615384615,68.46010189841796),
              'fpl-numeric-p05p95':(253,58.30128205128206,82.94492270568935)}
    assert set(MODES)==set(expected)
    for row in table:
        if row['group']=='overall':
            a,b,c=expected[row['mode']]
            assert row['successes']==a
            assert row['discrete_mean']==pytest.approx(b)
            assert row['continuous_mean']==pytest.approx(c)
    calibration=json.loads((tmp_path/'calibration.json').read_text())
    endpoints={}
    for request in calibration['requests'].values():
        for axis,spec in request['axes'].items():
            key=axis,spec['direction']
            values=spec['reference_anchor'],spec['target_anchor']
            assert endpoints.setdefault(key,values)==values
    for axis in ['speed','acceleration','height']:
        assert endpoints[axis,'higher']==endpoints[axis,'lower'][::-1]
    states = list(csv.DictReader((tmp_path/'state_metrics.csv').open()))
    assert len(states) == 4 * 4 * 10
    expected_cases = {'overall': 26, 'single': 6, 'multi_nonconflicting': 10, 'multi_conflicting': 10}
    assert all(int(row['episodes']) == expected_cases[row['group']] for row in states)
    paired = json.loads((tmp_path/'paired_tests.json').read_text())['comparisons']
    assert len(paired) == 4 * 7 * 6
    assert all(row['n'] == 10 and row['df'] == 9 and row['family_size'] == 6 for row in paired)


def test_trimmed_english_bc_preserves_command_design():
    path=ROOT/'vla_dpo/distillation/overnight/design.py'
    spec=importlib.util.spec_from_file_location('command_design',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    commands={tuple(c) for i in range(4) for c in module.conditions(i)}
    assert len(commands)==14
    assert all(any(c) for c in commands)
