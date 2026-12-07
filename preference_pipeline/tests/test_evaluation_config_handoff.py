"""Use the launcher's real JSON write -> CLI config read path, without weights."""
from pathlib import Path
import pytest

from perm_pipeline.configuration import load_yaml
from perm_pipeline.evaluation_inference import resolve_profile
from perm_pipeline.evaluation_rollout import resolve_settings
from perm_pipeline.storage import atomic_json


def test_json_preserves_numeric_types_and_literal_keys(tmp_path):
    original = {'settled_state_atol': 1e-6, 'large': 1e20, 'on': 'off', 'true': 'false',
                'nested': [1e-8, False, None, '1e-6']}
    path = tmp_path/'runtime.json'; atomic_json(path, original)
    result = load_yaml(path)
    assert result == original
    assert type(result['settled_state_atol']) is float
    assert result['nested'][-1] == '1e-6'


def test_all_actual_profiles_roundtrip_runtime_configs(tmp_path):
    config = load_yaml(Path(__file__).parents[1]/'configs/evaluation_inference.yaml')
    for profile in config['profiles']:
        model, rollout = resolve_profile(config, profile, '/workspace')
        atomic_json(tmp_path/'policy.json', model)
        atomic_json(tmp_path/'rollout.json', rollout)
        assert load_yaml(tmp_path/'policy.json') == model
        loaded = load_yaml(tmp_path/'rollout.json')
        server = dict(first_action_index=1, execute_steps=8)
        assert resolve_settings(loaded, server) == resolve_settings(rollout, server)
        assert type(loaded['settled_state_atol']) is float


@pytest.mark.parametrize('literal', ['1e-6', '1.0e-6', '0.000001', '"1e-6"'])
def test_yaml_scientific_notation_is_normalized(tmp_path, literal):
    path = tmp_path/'config.yaml'; path.write_text('settled_state_atol: '+literal+'\n')
    result = resolve_settings(load_yaml(path))
    assert result['settled_state_atol'] == 1e-6
    assert type(result['settled_state_atol']) is float


@pytest.mark.parametrize('value', [None, True, [], 'bad', 'nan', 'inf', '-1e-6'])
def test_invalid_tolerance_fails_during_profile_resolution(value):
    cfg = dict(profiles={'fpl': dict(kind='fpl', checkpoint='/fake')}, rollout={'settled_state_atol': value})
    with pytest.raises(ValueError, match='settled_state_atol'):
        resolve_profile(cfg, 'fpl', '/workspace')


@pytest.mark.parametrize('key,value', [('workers', 1.5), ('max_steps', True), ('execute_steps', 2.5),
                                     ('first_action_index', -1), ('max_reset_attempts', False)])
def test_integer_limits_fail_before_startup(key, value):
    cfg = dict(profiles={'fpl': dict(kind='fpl')}, rollout={key: value})
    with pytest.raises(ValueError, match=key):
        resolve_profile(cfg, 'fpl', '/workspace')


@pytest.mark.parametrize('server', [{'max_batch': 1.5}, {'batch_wait_ms': 'nan'}, {'target': 'bad'}])
def test_model_limits_fail_before_startup(server):
    cfg = dict(profiles={'fpl': dict(kind='fpl')}, server=server)
    with pytest.raises(ValueError):
        resolve_profile(cfg, 'fpl', '/workspace')
