"""Run a frozen eval set once against a policy process; retain successes and failures."""
import argparse
from collections import Counter
from multiprocessing.connection import Client
import os
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from tqdm.auto import tqdm
from .configuration import load_yaml, finite_float, integer_setting
from .evaluation_protocol import pack, unpack
from .evaluation_reset import ResetMismatch, check_initial_state, check_settled_state
from .storage import Dataset, append_jsonl, atomic_json, fingerprint, read_rows, writer_lock
from .upstream import source_root


def make_env(mission, settings, work, seed):
    root = source_root()
    renderer = settings.get('renderer', 'auto')
    if renderer == 'auto':
        renderer = 'glfw' if sys.platform == 'darwin' else 'egl'
    os.environ['MUJOCO_GL'] = renderer
    if renderer in ('egl', 'osmesa'):
        os.environ['PYOPENGL_PLATFORM'] = renderer
    config = Path(work)/'.runtime/libero_config'; config.mkdir(parents=True, exist_ok=True)
    os.environ['LIBERO_CONFIG_PATH'] = str(config)
    base = root/'LIBERO/libero/libero'
    (config/'config.yaml').write_text(yaml.safe_dump(dict(benchmark_root=str(base), assets=str(base/'assets'),
        bddl_files=str(base/'bddl_files'), init_states=str(base/'init_files'), datasets=str(work))))
    sys.path.insert(0, str(root/'LIBERO'))
    os.chdir(root/'LIBERO')
    from libero.libero.envs import OffScreenRenderEnv
    directory = root/mission['base']['directory']
    info = yaml.safe_load((directory/'mission_info.yaml').read_text())
    random.seed(seed); np.random.seed(seed)
    env = OffScreenRenderEnv(bddl_file_name=str(directory/info['bddl_file']),
        camera_heights=settings.get('camera_size',256), camera_widths=settings.get('camera_size',256),
        camera_names=['agentview','robot0_eye_in_hand'], hard_reset=False, ignore_done=True)
    env.seed(seed); env.reset()
    return env


def local_xml(xml):
    """Relocate known mesh/texture roots when evaluation moves to another machine."""
    import robosuite
    tree = ET.fromstring(xml)
    roots = {'/LIBERO/libero/libero/assets/': source_root()/'LIBERO/libero/libero/assets',
             '/robosuite/': Path(robosuite.__file__).parent}
    for node in tree.iter():
        value = node.get('file')
        if not value:
            continue
        for marker, root in roots.items():
            if marker in value:
                node.set('file', str(root/value.split(marker,1)[1])); break
        else:
            if Path(value).is_absolute() and not Path(value).exists():
                raise ValueError(f'Cannot relocate scene asset: {value}')
    return ET.tostring(tree, encoding='unicode')


def restore_start(env, state, seed, settle_steps):
    random.seed(seed); np.random.seed(seed); env.seed(seed); env.reset()
    obs = env.set_init_state(state)
    check_initial_state(env.sim.get_state().flatten(), state)
    for _ in range(settle_steps):
        obs, _, _, _ = env.step([0.]*6 + [-1.])
    return obs


def exchange(connection, request, timeout=300):
    connection.send(request)
    if not connection.poll(timeout):
        raise TimeoutError('Policy server did not respond')
    response = connection.recv()
    if 'error' in response:
        raise RuntimeError(response['error'])
    return response


_STOP = None


def worker_init(stop, output):
    global _STOP
    _STOP = stop
    # Each process owns its renderer, global RNG, LIBERO configuration and log.
    folder = Path(output)/'.runtime/workers'; folder.mkdir(parents=True, exist_ok=True)
    log = open(folder/f'{os.getpid()}.log', 'a', buffering=1)
    os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)


def run_case(root, output, config, settings, case):
    """One isolated simulator episode. Only the coordinator appends raw.jsonl."""
    if _STOP is not None and _STOP.is_set():
        raise RuntimeError('Evaluation cancelled after another worker failed')
    out = Path(output)
    dataset = Dataset(root)
    folder = out/'trajectories'/case['eval_id']; folder.mkdir(parents=True, exist_ok=True)
    cached = folder/'result.json'
    if cached.exists():
        result = Dataset(folder).json('result.json')
        if any(result.get(k) != v for k, v in case.items()) or not (out/result['trajectory']['path']).is_file():
            raise ValueError('Cached episode differs from the eval case or lacks its HDF5')
        return result
    connection = Client(('127.0.0.1', settings.get('port', 6100)), authkey=os.environ['PERM_EVAL_AUTH'].encode())
    env = None
    previous_dir = Path.cwd()
    try:
        mc = config['mission_configs'][case['mission']]
        environment = dict(config['settings'])
        if settings.get('renderer'):
            environment['renderer'] = settings['renderer']
        env = make_env(mc, environment, folder, case['layout_seed'])
        from .rollout_worker import state_hash, scene_hash
        xml = dataset.file(case['scene_path']).read_text()
        if scene_hash(xml) != case['scene_hash']:
            raise ValueError('Saved scene checksum mismatch')
        xml = local_xml(xml)
        if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
            env.reset_from_xml_string(xml)
        with np.load(dataset.file(case['initial_state_path']), allow_pickle=False) as saved:
            initial = saved['state']
            expected_settled = saved['settled_state'] if 'settled_state' in saved else None
        if state_hash(initial) != case['initial_state_hash']:
            raise ValueError('Saved initial state checksum mismatch')
        obs = restore_start(env, initial, case['layout_seed'], config['settings'].get('settle_steps', 5))
        if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
            raise ResetMismatch('Scene changed during reset', dict(status='scene_mismatch'))
        settled = env.sim.get_state().flatten().copy()
        # Keep the actual pre-action state even when a numerical check fails.
        np.savez(folder/'reset_state.npz', state=settled)
        reset = check_settled_state(settled, case['settled_state_hash'], expected_settled,
            atol=settings.get('settled_state_atol', 1e-6), strict=settings.get('strict_settled_state', False))
        reset.update(initial_state_verified=True, attempt=settings.get('_reset_attempt', 1),
                     state_path=str((folder/'reset_state.npz').relative_to(out)))
        atomic_json(folder/'reset.json', reset)
        append_jsonl(folder/'reset_attempts.jsonl', reset)
        from PolicyEval.hdf5_writer import RolloutRecorder
        recorder = RolloutRecorder(); recorder.set_model_xml(env.sim.model.get_xml())
        conditioning = exchange(connection, {'kind': 'reset', 'case': case})
        steps, success, chunk_index = 0, False, 0
        while steps < settings['max_steps'] and not success:
            if _STOP is not None and _STOP.is_set():
                raise RuntimeError('Evaluation cancelled after another worker failed')
            packet = {k: pack(obs[k]) for k in ('agentview_image', 'robot0_eye_in_hand_image',
                      'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'robot0_joint_pos')}
            response = exchange(connection, {'kind': 'infer', 'obs': packet, 'chunk_index': chunk_index})
            chunk = unpack(response['actions']); first = settings['first_action_index']
            if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) < first + settings['execute_steps'] or not np.isfinite(chunk).all():
                raise ValueError('Expected a finite [N,7] action chunk covering the execution window')
            for action in chunk[first:first + settings['execute_steps']]:
                obs, reward, _, _ = env.step(action.tolist())
                success = bool(env.check_success())
                recorded = dict(obs)
                # Upstream recorder flips vertically; training cameras flip both axes.
                for camera in ('agentview_image', 'robot0_eye_in_hand_image'):
                    recorded[camera] = np.ascontiguousarray(obs[camera][:, ::-1])
                recorder.append(recorded, action, reward, success, env.sim.get_state().flatten())
                steps += 1
                if success or steps >= settings['max_steps']:
                    break
            chunk_index += 1
        path = folder/'trajectory.hdf5'; tmp = folder/'trajectory.tmp.hdf5'
        recorder.write(str(tmp)); tmp.replace(path)
        from .trajectory_metrics import raw_metrics
        result = {**case, **raw_metrics(path), 'policy_conditioning': conditioning, 'reset_verification': reset,
                  'trajectory': {'path': str(path.relative_to(out)), 'group': '/data/demo_0'}}
        if settings.get('video', False):
            import imageio.v2 as imageio
            imageio.mimsave(folder/'video.mp4', recorder.obs['agentview_rgb'], fps=20)
        atomic_json(cached, result)
        return result
    except ResetMismatch as exc:
        report = dict(exc.report, error=str(exc), attempt=settings.get('_reset_attempt', 1))
        atomic_json(folder/'reset.json', report)
        append_jsonl(folder/'reset_attempts.jsonl', report)
        raise
    finally:
        if env is not None:
            env.close()
        connection.close()
        os.chdir(previous_dir)


def resolve_settings(settings, server=None):
    result = dict(max_steps=600, workers=1, execute_steps=None, first_action_index=None,
                  max_reset_attempts=2, settled_state_atol=1e-6, strict_settled_state=False,
                  reset_protocol='fresh-process-v1')
    result.update(settings)
    for key in ('first_action_index', 'execute_steps'):
        if result[key] is None and server is not None:
            result[key] = server[key]
    for key in ('max_steps', 'workers', 'max_reset_attempts'):
        integer_setting(result[key], key)
    for key, minimum in (('execute_steps', 1), ('first_action_index', 0)):
        if result[key] is not None:
            integer_setting(result[key], key, minimum)
    result['settled_state_atol'] = finite_float(result['settled_state_atol'], 'settled_state_atol')
    if type(result['strict_settled_state']) is not bool:
        raise ValueError('strict_settled_state must be boolean')
    return result


def run_cases(root, out, config, settings, pending, save):
    """Bound concurrency, replace the process after EVERY episode, retry resets only."""
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    import multiprocessing
    if sys.version_info < (3, 11):
        raise RuntimeError('Fresh-process evaluation requires Python 3.11+ (Modal uses 3.12)')
    ctx = multiprocessing.get_context('spawn')
    stop = ctx.Event()
    with ProcessPoolExecutor(max_workers=settings['workers'], mp_context=ctx, max_tasks_per_child=1,
            initializer=worker_init, initargs=(stop, str(out))) as pool:
        jobs, remaining = {}, iter(pending)

        def submit(case, attempt=1):
            options = dict(settings, _reset_attempt=attempt)
            jobs[pool.submit(run_case, root, out, config, options, case)] = (case, attempt)

        for _ in range(min(settings['workers'], len(pending))):
            submit(next(remaining))
        try:
            while jobs:
                completed, _ = wait(jobs, return_when=FIRST_COMPLETED)
                for future in completed:
                    case, attempt = jobs.pop(future)
                    try:
                        result = future.result()
                    except ResetMismatch as exc:
                        if attempt >= settings['max_reset_attempts']:
                            raise RuntimeError(f"Reset failed for {case['eval_id']} after {attempt} attempts; "
                                               f"aborting evaluation. See {out}/trajectories/{case['eval_id']}/reset.json") from exc
                        submit(case, attempt + 1)
                        continue
                    save(result)
                    following = next(remaining, None)
                    if following is not None:
                        submit(following)
        except BaseException:
            stop.set()
            for future in jobs:
                future.cancel()
            raise


def rollout(root, output, settings, limit=None):
    from .storage import safe_relative
    root, out = Path(root).resolve(), Path(output).resolve()
    dataset = Dataset(root); config = dataset.json('config.json'); cases = dataset.rows('manifest.jsonl')
    if not cases or len({r['eval_id'] for r in cases}) != len(cases):
        raise ValueError('Expected a nonempty eval set with unique IDs')
    for case in cases:
        if '/' in safe_relative(case['eval_id']) or case['eval_id'] in ('.', ''):
            raise ValueError('eval_id must be a single directory name')
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    selected = cases if limit is None else cases[:limit]
    connection = Client(('127.0.0.1', settings.get('port', 6100)), authkey=os.environ['PERM_EVAL_AUTH'].encode())
    try:
        server = exchange(connection, {'kind': 'metadata'})
        settings = resolve_settings(settings, server)
        receipt = dict(eval_hash=fingerprint(cases), eval_config_hash=fingerprint(config),
                       settings={k: v for k, v in settings.items() if k != 'port'}, server=server,
                       eval_ids=[r['eval_id'] for r in selected])
        with writer_lock(out):
            if (out/'config.json').exists() and Dataset(out).json('config.json') != receipt:
                raise ValueError('Policy/eval configuration changed; use a new rollout directory')
            atomic_json(out/'config.json', receipt)
            previous = read_rows(out/'raw.jsonl', repair=True)
            done = {r['eval_id'] for r in previous}
            if len(done) != len(previous) or not done.issubset(receipt['eval_ids']):
                raise ValueError('Existing rollout manifest has duplicate or unknown cases')
            for row in previous:
                if not (out/row['trajectory']['path']).is_file():
                    raise ValueError(f"Completed rollout lacks its HDF5: {row['eval_id']}")
            pending = [r for r in selected if r['eval_id'] not in done]
            reset_counts = Counter(r.get('reset_verification', {}).get('status', 'unrecorded') for r in previous)
            with tqdm(total=len(selected), initial=len(done), desc='Policy evaluation', unit='case') as progress:
                def save(result):
                    append_jsonl(out/'raw.jsonl', result)
                    reset_counts[result.get('reset_verification', {}).get('status', 'unrecorded')] += 1
                    if reset_counts['legacy_hash_mismatch']:
                        progress.set_postfix(legacy_reset_mismatches=reset_counts['legacy_hash_mismatch'], refresh=False)
                    progress.update()
                if pending:
                    run_cases(root, out, config, settings, pending, save)
            if pending or not (out/'inference_stats.json').exists():
                atomic_json(out/'inference_stats.json', dict(exchange(connection, {'kind': 'stats'}),
                    completed_this_invocation=len(pending), total_saved_cases=len(selected), reset_checks=dict(reset_counts)))
    finally:
        connection.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--config', default='configs/evaluation_policy.yaml')
    p.add_argument('--workers', type=int); p.add_argument('--limit', type=int, help='First N cases; use a separate smoke output')
    p.add_argument('--video', action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args(); settings = load_yaml(a.config)
    for key in ('workers', 'video'):
        if getattr(a, key) is not None:
            settings[key] = getattr(a, key)
    rollout(a.root, a.output, settings, a.limit)


if __name__ == '__main__':
    main()
