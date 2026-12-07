"""Small numerical drift is distinct from wrong scenes/states and corrupt input."""
import numpy as np
import pytest

from perm_pipeline.evaluation_reset import ResetMismatch, check_initial_state, check_settled_state
from perm_pipeline.rollout_worker import state_hash


def test_numeric_settled_reference_accepts_roundoff_rejects_real_change():
    expected = np.array([.25, .7, .2, 0.])
    actual = expected.copy(); actual[-1] += 1e-7
    result = check_settled_state(actual, state_hash(expected), expected)
    assert result['status'] == 'within_tolerance'
    assert result['max_abs_error'] == pytest.approx(1e-7)
    with pytest.raises(ResetMismatch, match='strict'):
        check_settled_state(actual, state_hash(expected), expected, strict=True)
    actual[1] += .01
    with pytest.raises(ResetMismatch, match='tolerance'):
        check_settled_state(actual, state_hash(expected), expected)


def test_legacy_hash_is_diagnostic_not_proof_of_small_drift():
    expected = np.array([.25, .7, .2, 0.])
    actual = expected.copy(); actual[-1] += 1e-7
    report = check_settled_state(actual, state_hash(expected))
    assert report['status'] == 'legacy_hash_mismatch'
    assert report['max_abs_error'] is None and not report['reference_available']
    assert check_settled_state(expected, state_hash(expected))['status'] == 'hash_match'
    with pytest.raises(ResetMismatch):
        check_settled_state(actual, state_hash(expected), strict=True)


@pytest.mark.parametrize('actual', [np.array([0., .02, .3]), np.array([0., np.nan, .3]), np.zeros(4)])
def test_initial_state_remains_strict(actual):
    with pytest.raises(ResetMismatch):
        check_initial_state(actual, np.array([0., .2, .3]))


def test_corrupt_reference_fails_without_retry_and_invalid_runtime_fails():
    expected = np.array([.25, .7, .2])
    with pytest.raises(ValueError, match='Saved settled state checksum') as error:
        check_settled_state(expected, 'wrong-checksum', expected)
    assert not isinstance(error.value, ResetMismatch)
    with pytest.raises(ResetMismatch):
        check_settled_state(np.array([.25, np.nan, .2]), state_hash(expected))
    check_initial_state(expected + 1e-9, expected)


def test_invalid_reset_configuration():
    from perm_pipeline.evaluation_rollout import resolve_settings
    server = dict(first_action_index=0, execute_steps=1)
    for config in ({'max_reset_attempts': 0}, {'max_reset_attempts': 1.2},
                   {'settled_state_atol': float('nan')}, {'settled_state_atol': -1},
                   {'strict_settled_state': 'false'}):
        with pytest.raises(ValueError):
            resolve_settings(config, server)


@pytest.mark.parametrize('saved_vector,drift,status', [
    (True, 1e-7, 'within_tolerance'), (False, 1e-7, 'legacy_hash_mismatch'), (True, .01, 'settled_mismatch')])
def test_episode_preserves_reset_diagnostics_and_only_runs_after_validation(tmp_path, monkeypatch, saved_vector, drift, status):
    import json
    import sys
    from types import SimpleNamespace
    from perm_pipeline import evaluation_rollout as mod, trajectory_metrics
    from perm_pipeline.evaluation_protocol import pack
    from perm_pipeline.rollout_worker import scene_hash
    from perm_pipeline.storage import read_rows
    root = tmp_path/'input'; root.mkdir()
    out = tmp_path/'output'
    initial = np.array([0., .7, .2])
    expected = np.array([.25, .7, .2])
    actual = expected.copy(); actual[-1] += drift
    np.savez(root/'initial.npz', state=initial, **({'settled_state': expected} if saved_vector else {}))
    xml = '<mujoco/>'; (root/'scene.xml').write_text(xml)
    case = dict(eval_id='case', mission='pudding', layout_seed=12, initial_state_path='initial.npz',
                scene_path='scene.xml', scene_hash=scene_hash(xml), initial_state_hash=state_hash(initial),
                settled_state_hash=state_hash(expected))
    obs = {k: np.zeros((2, 2, 3), dtype=np.uint8) for k in ('agentview_image', 'robot0_eye_in_hand_image')}
    obs.update({k: np.zeros(7) for k in ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'robot0_joint_pos')})
    current = [initial.copy()]
    steps = []
    def step(action):
        steps.append(action)
        current[0] = actual.copy()
        return obs, 1., True, {}
    env = SimpleNamespace(sim=SimpleNamespace(get_state=lambda: current[0], model=SimpleNamespace(get_xml=lambda: xml)),
        seed=lambda s: None, reset=lambda: None, set_init_state=lambda s: obs, step=step,
        check_success=lambda: True, close=lambda: None)
    monkeypatch.setattr(mod, 'make_env', lambda *a: env)
    monkeypatch.setattr(mod, 'local_xml', lambda xml: xml)
    class Connection:
        def close(self): pass
    monkeypatch.setattr(mod, 'Client', lambda *a, **kw: Connection())
    messages = []
    def exchange(conn, request):
        messages.append(request['kind'])
        return {} if request['kind'] == 'reset' else {'actions': pack(np.zeros((1, 7)))}
    monkeypatch.setattr(mod, 'exchange', exchange)
    monkeypatch.setenv('PERM_EVAL_AUTH', 'fake')
    class Recorder:
        def set_model_xml(self, xml): pass
        def append(self, *args): pass
        def write(self, path):
            from pathlib import Path
            Path(path).write_bytes(b'fake HDF5')
    monkeypatch.setitem(sys.modules, 'PolicyEval.hdf5_writer', SimpleNamespace(RolloutRecorder=Recorder))
    monkeypatch.setattr(trajectory_metrics, 'raw_metrics', lambda path: {'success': True})
    config = dict(mission_configs={'pudding': {}}, settings={'settle_steps': 1})
    settings = dict(max_steps=1, first_action_index=0, execute_steps=1, _reset_attempt=2)
    if status == 'settled_mismatch':
        with pytest.raises(ResetMismatch):
            mod.run_case(root, out, config, settings, case)
        assert messages == []  # Never ask the policy to act from a rejected state.
        assert not (out/'trajectories/case/result.json').exists()
    else:
        result = mod.run_case(root, out, config, settings, case)
        assert result['reset_verification']['status'] == status
        assert messages == ['reset', 'infer']
    folder = out/'trajectories/case'
    with np.load(folder/'reset_state.npz') as saved:
        np.testing.assert_array_equal(saved['state'], actual)
    report = json.loads((folder/'reset.json').read_text())
    assert report['status'] == status and report['attempt'] == 2
    assert read_rows(folder/'reset_attempts.jsonl') == [report]
