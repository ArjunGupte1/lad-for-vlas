"""Concurrency, profile selection and resumable recording without models or MuJoCo."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from perm_pipeline.configuration import load_yaml
from perm_pipeline.evaluation_batching import BatchPredictor
from perm_pipeline.evaluation_inference import resolve_profile
from perm_pipeline.evaluation_policy import Policy, inference_seed, camera_images
from perm_pipeline.evaluation_rollout import resolve_settings


def test_four_profiles_and_native_action_timing():
    config = load_yaml(Path(__file__).parents[1]/'configs/evaluation_inference.yaml')
    assert set(config['profiles']) == {'fpl-english', 'fpl-numeric', 'distilled-english', 'pi05-libero-english'}
    for name in config['profiles']:
        policy, rollout = resolve_profile(config, name, '/source', 'revision', workers=4, max_batch=4)
        assert rollout['workers'] == policy['max_batch'] == 4
        assert bool(policy['expected_sha256'])
        native = policy['kind'] == 'fpl'
        settings = resolve_settings(rollout, dict(first_action_index=1 if native else 0, execute_steps=8 if native else 5))
        assert (settings['first_action_index'], settings['execute_steps']) == ((1, 8) if native else (0, 5))
        assert policy['conditioning'] == ('numeric' if name == 'fpl-numeric' else 'english')
    assert config['modal']['gpu'] == 'H100'
    with pytest.raises(ValueError):
        resolve_profile(config, 'fpl-english', '/source', workers=-1)


def test_conditioning_is_pure_and_separate_from_intended_labels():
    model = Policy.__new__(Policy)
    model.kind = 'fpl'; model.target = .9; model.conditioning = 'english'
    a = dict(eval_id='a', start_id='s', task='Pick pudding.', Nprompt='Hurry with the pudding.',
             preferences=[dict(axis='speed', direction='higher')])
    b = dict(a, eval_id='b', Nprompt='Take your time.', preferences=[dict(axis='speed', direction='lower')])
    assert model.reset(a)['prompt'] == a['Nprompt']
    assert model.reset(b)['prompt'] == b['Nprompt']
    assert not hasattr(model, 'case') and not hasattr(model, 'prompt')
    model.conditioning = 'numeric'
    model.info = dict(axes=['speed', 'acceleration', 'height'], decimal_places=1)
    model.build_prompt = lambda task, axes, values, decimals: task + str(dict(zip(axes, values)))
    assert model.reset(a)['targets'] == dict(speed=.9, acceleration=0., height=0.)
    assert model.reset(b)['targets']['speed'] == -.9
    assert inference_seed(a, 3) == inference_seed(b, 3)
    assert inference_seed(a, 3) != inference_seed(a, 4)
    assert inference_seed(a, 3) != inference_seed(dict(a, layout_seed=123), 3)


def test_cameras_flip_exactly_once():
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    a, b = camera_images(dict(agentview_image=image, robot0_eye_in_hand_image=image))
    np.testing.assert_array_equal(a, image[::-1, ::-1])
    np.testing.assert_array_equal(a, b)


def test_native_batch_uses_each_prompt_and_schedule_independent_noise(monkeypatch):
    import sys
    from types import SimpleNamespace
    torch = pytest.importorskip('torch')
    keys = ('observation.language.tokens', 'observation.language.attention_mask')
    monkeypatch.setitem(sys.modules, 'src.fpl_model.eval_policy', SimpleNamespace(INFERENCE_KEYS=keys))
    policy = Policy.__new__(Policy)
    policy.torch, policy.kind, policy.device = torch, 'fpl', 'cpu'
    policy.conditioning, policy.seed, policy.info = 'english', 0, {'image_size': 2}
    policy.inference_item = lambda *a: {}
    observed = []
    def pre(batch):
        observed.append(batch['task'])
        return {keys[0]: torch.tensor([[float(t)] for t in batch['task']]),
                keys[1]: torch.tensor([[True, False]] * len(batch['task']))}
    def predict(batch, noise):
        return noise[..., :7] + batch[keys[0]][:, :, None]
    policy.pre, policy.post = pre, lambda x: x
    policy.policy = SimpleNamespace(policy=SimpleNamespace(config=SimpleNamespace(chunk_size=16, max_action_dim=32),
                                                         predict_action_chunk=predict))
    obs = dict(agentview_image=np.zeros((2, 2, 3), np.uint8), robot0_eye_in_hand_image=np.zeros((2, 2, 3), np.uint8),
               robot0_joint_pos=np.zeros(7), robot0_gripper_qpos=np.zeros(2))
    requests = [dict(case=dict(eval_id=str(i), start_id='shared', Nprompt=str(i)), obs=obs, chunk_index=0) for i in (1, 2)]
    together = policy.predict_batch(requests)
    separately = np.stack([policy.predict_batch([r])[0] for r in requests])
    np.testing.assert_array_equal(together, separately)
    np.testing.assert_allclose(together[1] - together[0], 1., atol=5e-7)
    assert observed[0] == ['1', '2']


def test_concurrent_batch_routing_and_error_propagation():
    batches = []
    def predict(rows):
        batches.append(rows)
        if any(r == 'fail' for r in rows):
            raise ValueError('bad batch')
        return [f'actions:{r}' for r in rows]
    server = BatchPredictor(predict, max_batch=4, wait_ms=100)
    try:
        barrier = threading.Barrier(4)
        def client(i):
            barrier.wait()
            return server.submit(f'case{i}')
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(client, range(4))) == [f'actions:case{i}' for i in range(4)]
        assert len(batches[0]) == 4
        with pytest.raises(ValueError, match='bad batch'):
            server.submit('fail')
        assert server.submit('next') == 'actions:next'
    finally:
        server.close()
    assert server.stats()['requests'] == 6


def test_rollout_manifest_resume_and_ephemeral_port(tmp_path, monkeypatch):
    from perm_pipeline import evaluation_rollout as mod
    from perm_pipeline.storage import read_rows
    root = tmp_path/'eval'; root.mkdir()
    (root/'config.json').write_text('{}')
    cases = [dict(eval_id=f'case{i}') for i in range(3)]
    (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
    metadata = dict(first_action_index=1, execute_steps=8, kind='mock')
    class Connection:
        def send(self, request): self.request = request
        def poll(self, timeout): return True
        def recv(self): return metadata if self.request['kind'] == 'metadata' else {'batches': 3}
        def close(self): pass
    monkeypatch.setattr(mod, 'Client', lambda *a, **k: Connection())
    monkeypatch.setenv('PERM_EVAL_AUTH', 'fake')
    calls = []
    def simulate(root, out, config, settings, case):
        calls.append(case['eval_id'])
        path = Path(out)/'trajectories'/case['eval_id']/'trajectory.hdf5'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'fake HDF5')
        return dict(case, success=case['eval_id'] != 'case1', trajectory={'path': str(path.relative_to(out))})
    monkeypatch.setattr(mod, 'run_case', simulate)
    monkeypatch.setattr(mod, 'run_cases', lambda root,out,config,settings,cases,save:
                        [save(simulate(root,out,config,settings,c)) for c in cases])
    out = tmp_path/'out'
    mod.rollout(root, out, dict(workers=1, port=6100))
    assert len(read_rows(out/'raw.jsonl')) == 3  # Task failures retained.
    mod.rollout(root, out, dict(workers=1, port=6200))
    assert len(calls) == 3  # Ephemeral port must not invalidate resume.
    with pytest.raises(ValueError, match='configuration changed'):
        mod.rollout(root, out, dict(workers=1, max_steps=123))
    (root/'config.json').write_text('{"settings":{"settle_steps":20}}')
    with pytest.raises(ValueError, match='configuration changed'):
        mod.rollout(root, out, dict(workers=1, port=6200))


def test_cached_episode_recovery_without_model_or_simulator(tmp_path):
    from perm_pipeline.evaluation_rollout import run_case
    case = dict(eval_id='case', Nprompt='Do this.')
    folder = tmp_path/'trajectories/case'; folder.mkdir(parents=True)
    hdf = folder/'trajectory.hdf5'; hdf.write_bytes(b'fake HDF5')
    result = dict(case, success=False, trajectory={'path': str(hdf.relative_to(tmp_path))})
    (folder/'result.json').write_text(json.dumps(result))
    assert run_case('unused', tmp_path, {}, {}, case) == result
    hdf.unlink()
    with pytest.raises(ValueError, match='lacks its HDF5'):
        run_case('unused', tmp_path, {}, {}, case)


class FakePolicy:
    metadata = dict(kind='fake', first_action_index=0, execute_steps=2)

    def reset(self, case):
        return dict(prompt=case['Nprompt'])

    def predict_batch(self, requests):
        return np.stack([np.full((2, 7), r['case']['value'] + r['chunk_index']) for r in requests])


def test_real_ipc_concurrent_clients_keep_their_own_prompts(monkeypatch):
    import multiprocessing
    import socket
    import time
    from multiprocessing.connection import Client
    from perm_pipeline.evaluation_policy import serve
    from perm_pipeline.evaluation_protocol import unpack
    from perm_pipeline.evaluation_rollout import exchange
    monkeypatch.setenv('PERM_EVAL_AUTH', 'synthetic-local-test')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    server = multiprocessing.get_context('spawn').Process(target=serve, args=(FakePolicy(), port, 4, 30))
    server.start()
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                with Client(('127.0.0.1', port), authkey=b'synthetic-local-test') as conn:
                    assert exchange(conn, {'kind': 'metadata'})['kind'] == 'fake'
                break
            except ConnectionRefusedError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.05)
        barrier = threading.Barrier(4)
        def episode(value):
            with Client(('127.0.0.1', port), authkey=b'synthetic-local-test') as conn:
                case = dict(value=value, Nprompt=f'prompt {value}')
                assert exchange(conn, dict(kind='reset', case=case))['prompt'] == case['Nprompt']
                barrier.wait()
                for index in range(3):
                    reply = exchange(conn, dict(kind='infer', obs={}, chunk_index=index))
                    np.testing.assert_array_equal(unpack(reply['actions']), np.full((2, 7), value + index))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(episode, range(4)))
        with Client(('127.0.0.1', port), authkey=b'synthetic-local-test') as conn:
            stats = exchange(conn, {'kind': 'stats'})
            assert stats['requests'] == 12 and stats['mean_batch_size'] > 1
    finally:
        server.terminate(); server.join(timeout=10)


def _pool_episode(root, output, config, settings, case):
    import os
    path = Path(output)/'trajectories'/case['eval_id']/'trajectory.hdf5'
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'synthetic')
    return dict(case, success=True, pid=os.getpid(), trajectory={'path': str(path.relative_to(output))})


@pytest.mark.parametrize('workers', [1, 3])
def test_spawned_simulator_scheduler_single_writer(tmp_path, monkeypatch, workers):
    from perm_pipeline import evaluation_rollout as mod
    from perm_pipeline.storage import read_rows
    root = tmp_path/'eval'; root.mkdir()
    (root/'config.json').write_text('{}')
    cases = [dict(eval_id=f'case{i}') for i in range(6)]
    (root/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
    class Connection:
        def send(self, request): self.request = request
        def poll(self, timeout): return True
        def recv(self): return dict(first_action_index=1, execute_steps=8) if self.request['kind']=='metadata' else {}
        def close(self): pass
    monkeypatch.setattr(mod, 'Client', lambda *a, **k: Connection())
    monkeypatch.setattr(mod, 'run_case', _pool_episode)
    monkeypatch.setenv('PERM_EVAL_AUTH', 'fake')
    out = tmp_path/'out'
    mod.rollout(root, out, dict(workers=workers))
    rows = read_rows(out/'raw.jsonl')
    assert {r['eval_id'] for r in rows} == {r['eval_id'] for r in cases}
    assert len({r['pid'] for r in rows}) == len(cases)  # One fresh process per episode, even workers=1.
    mod.rollout(root, out, dict(workers=workers))
    assert len(read_rows(out/'raw.jsonl')) == len(cases)


def _reset_retry_episode(root, output, config, settings, case):
    import os
    from perm_pipeline.evaluation_reset import ResetMismatch
    from perm_pipeline.storage import append_jsonl
    attempt = settings['_reset_attempt']
    append_jsonl(Path(output)/'attempts.jsonl', dict(pid=os.getpid(), attempt=attempt, case=case['eval_id']))
    if case.get('corrupt'):
        raise ValueError('Saved initial state checksum mismatch')
    if attempt <= case.get('fail_attempts', 0):
        raise ResetMismatch('Synthetic reset mismatch', {'status': 'initial_mismatch'})
    return dict(case, attempt=attempt)


def test_reset_retries_fresh_process_then_aborts_without_skipping(tmp_path, monkeypatch):
    from perm_pipeline import evaluation_rollout as mod
    from perm_pipeline.storage import read_rows
    monkeypatch.setattr(mod, 'run_case', _reset_retry_episode)
    settings = resolve_settings(dict(workers=1), dict(first_action_index=0, execute_steps=1))
    saved = []
    mod.run_cases(tmp_path, tmp_path, {}, settings, [dict(eval_id='retry', fail_attempts=1)], saved.append)
    assert saved[0]['attempt'] == 2
    attempts = read_rows(tmp_path/'attempts.jsonl')
    assert len({r['pid'] for r in attempts}) == 2
    with pytest.raises(RuntimeError, match='after 2 attempts; aborting evaluation'):
        mod.run_cases(tmp_path, tmp_path, {}, settings,
                      [dict(eval_id='broken', fail_attempts=5), dict(eval_id='never_run')], saved.append)
    attempts = read_rows(tmp_path/'attempts.jsonl')
    assert sum(r['case'] == 'broken' for r in attempts) == 2
    assert not any(r['case'] == 'never_run' for r in attempts)
    assert len(saved) == 1
    with pytest.raises(ValueError, match='checksum'):
        mod.run_cases(tmp_path, tmp_path, {}, settings, [dict(eval_id='corrupt', corrupt=True)], saved.append)
    assert sum(r['case'] == 'corrupt' for r in read_rows(tmp_path/'attempts.jsonl')) == 1


def test_parallel_model_error_is_observed_before_slow_model_finishes():
    import time
    from perm_pipeline.evaluation_inference import wait_for_profiles
    from types import SimpleNamespace
    release = threading.Event()
    def broken():
        raise RuntimeError('reset attempts exhausted')
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match='exhausted'):
            wait_for_profiles([SimpleNamespace(get=lambda: release.wait(10)), SimpleNamespace(get=broken)])
        assert time.monotonic() - started < 5
        assert not release.is_set()
    finally:
        release.set()
