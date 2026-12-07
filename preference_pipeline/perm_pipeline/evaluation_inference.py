"""Launch the model and simulator in their respective environments on one host."""
import argparse
from multiprocessing.connection import Client
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

from .configuration import load_yaml, finite_float, integer_setting
from .storage import atomic_json, writer_lock


def wait_for_profiles(calls):
    """Observe whichever remote model finishes first, including failures."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    pool = ThreadPoolExecutor(max_workers=len(calls))
    try:
        for result in as_completed([pool.submit(call.get) for call in calls]):
            result.result()
    finally:
        # Let the caller cancel remote jobs immediately if one failed.
        pool.shutdown(wait=False, cancel_futures=True)


def resolve_profile(config, profile, code_root, code_revision=None, workers=None, max_batch=None, video=None):
    if profile not in config['profiles']:
        raise ValueError(f'Unknown policy profile: {profile}')
    model = dict(config.get('server', {}), **config['profiles'][profile])
    model.update(profile=profile, code_root=str(Path(code_root).resolve()), device='cuda')
    if code_revision:
        model['code_revision'] = code_revision
    rollout = dict(config.get('rollout', {}))
    if workers is not None:
        rollout['workers'] = workers
    if max_batch is not None:
        model['max_batch'] = max_batch
    if video is not None:
        rollout['video'] = video
    from .evaluation_rollout import resolve_settings
    rollout = resolve_settings(rollout)  # Validate before allocating a port/loading weights.
    model['max_batch'] = integer_setting(model.get('max_batch', 8), 'max_batch')
    model['batch_wait_ms'] = finite_float(model.get('batch_wait_ms', 20), 'batch_wait_ms')
    model['target'] = finite_float(model.get('target', .9), 'target')
    if model['target'] == 0:
        raise ValueError('target must be positive')
    from .evaluation_targets import validate_target_settings
    if model.get('target_mode', 'fixed') != 'fixed' and (model.get('kind') != 'fpl' or model.get('conditioning', 'numeric') != 'numeric'):
        raise ValueError('Percentile targets require FPL numeric conditioning')
    validate_target_settings(model)
    return model, rollout


def wait_ready(process, port, key, timeout, log):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Policy loader exited {process.returncode}; see {log}')
        try:
            with Client(('127.0.0.1', port), authkey=key.encode()) as connection:
                connection.send({'kind': 'metadata'})
                if connection.poll(10):
                    response = connection.recv()
                    if 'error' in response:
                        raise RuntimeError(response['error'])
                    return
        except (ConnectionRefusedError, ConnectionResetError, EOFError):
            pass
        time.sleep(.5)
    raise TimeoutError(f'Policy did not become ready within {timeout}s; see {log}')


def run(config, profile, root, output, model_python, sim_python, code_root, code_revision=None,
        workers=None, max_batch=None, video=None, limit=None):
    """Launch the policy server and run simulator rollouts against it for one evaluation profile."""
    root, out = Path(root).resolve(), Path(output).resolve()
    for name in ('config.json', 'manifest.jsonl'):
        if not (root/name).is_file():
            raise FileNotFoundError(f'Missing evaluation input: {root/name}')
    if out == root or root in out.parents:
        raise ValueError('Keep inference outputs separate from the frozen eval input')
    model, rollout = resolve_profile(config, profile, code_root, code_revision, workers, max_batch, video)
    # Private ephemeral loopback port. The random key is passed only in the environment.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    model['port'] = rollout['port'] = port
    pipe = Path(__file__).resolve().parents[1]
    env = {**os.environ, 'PERM_EVAL_AUTH': secrets.token_hex(32),
           'PYTHONPATH': str(pipe) + os.pathsep + os.environ.get('PYTHONPATH', ''),
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'LP_NUM_THREADS': '1',
           'TOKENIZERS_PARALLELISM': 'false', 'PYTHONHASHSEED': '0'}
    with writer_lock(out, '.launcher.lock'):
        runtime = out/'.runtime'; runtime.mkdir(exist_ok=True)
        atomic_json(runtime/'policy.json', model)
        atomic_json(runtime/'rollout.json', rollout)
        log = runtime/'policy.log'
        with log.open('a') as stream:
            process = subprocess.Popen([model_python, '-u', '-m', 'perm_pipeline', 'eval-policy',
                '--config', str(runtime/'policy.json')], env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                print(f'Loading {profile}; model log: {log}', flush=True)
                wait_ready(process, port, env['PERM_EVAL_AUTH'], 1200, log)
                command = [sim_python, '-m', 'perm_pipeline', 'eval-rollout', '--root', str(root),
                           '--config', str(runtime/'rollout.json'), '--output', str(out)]
                if limit is not None:
                    command += ['--limit', str(limit)]
                subprocess.run(command, env=env, check=True)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
    return str(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/evaluation_inference.yaml')
    p.add_argument('--profile', required=True); p.add_argument('--root', required=True)
    p.add_argument('--output', required=True); p.add_argument('--code-root', required=True)
    p.add_argument('--code-revision'); p.add_argument('--model-python', required=True)
    p.add_argument('--sim-python', required=True); p.add_argument('--workers', type=int)
    p.add_argument('--max-batch', type=int); p.add_argument('--limit', type=int)
    p.add_argument('--video', action=argparse.BooleanOptionalAction, default=None)
    args = vars(p.parse_args()); config = load_yaml(args.pop('config'))
    run(config, **args)


if __name__ == '__main__':
    main()
