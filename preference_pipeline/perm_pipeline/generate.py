"""Generate matched starts; one coordinator durably publishes successful trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time
import threading
from tqdm.auto import tqdm

from .configuration import generation_config, stable_seed
from .storage import append_jsonl, atomic_json, read_rows, writer_lock, Publisher
from .upstream import source_root, source_info
from .upload import BackgroundPublisher
from .grid import generation_fields, row_condition


def run_start(root, cfg, mission, start_index, existing, attempts, messages, stop=None, temporary=False):
    name = mission['mission']
    start_id = f'start_{start_index:06d}'
    start = root / 'trajectories' / name / start_id
    start.mkdir(parents=True, exist_ok=True)
    for condition in ['reference'] + mission['enabled_preferences']:
        if stop is not None and stop.is_set():
            return
        episode_id = f'{name}/{start_id}/{condition}'
        if episode_id in existing:
            continue
        limit = cfg['max_reference_attempts'] if condition == 'reference' else cfg['max_attempts_per_preference']
        prior = [e['attempt'] for e in attempts if e['episode_id'] == episode_id]
        for attempt in range(max(prior, default=0) + 1, limit + 1):
            if stop is not None and stop.is_set():
                return
            work = root / '.runtime' / 'work' / name / start_id / f'{condition}_{attempt}'
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            layout_seed = stable_seed(cfg['seed'], name, start_index, 'layout')
            planner_seed = stable_seed(cfg['seed'], name, start_index, condition, attempt)
            job = {'upstream': str(source_root()), 'work': str(work), 'start_dir': str(start),
                   'mission': mission, 'config': cfg, 'layout_seed': layout_seed,
                   'planner_seed': planner_seed, 'condition': condition,
                   'cache_dir': str(root / '.runtime' / 'cache' / name / start_id)}
            atomic_json(work / 'job.json', job)
            env = dict(os.environ)
            env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
            env['LIBERO_PERM_ROOT'] = str(source_root())
            env.setdefault('OMP_NUM_THREADS', '1')
            command = [cfg.get('simulator_python') or sys.executable, '-u', '-m', 'perm_pipeline.rollout_worker',
                       '--job', str(work / 'job.json')]
            started = time.perf_counter()
            try:
                with (work / 'run.log').open('w') as log:
                    proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=cfg.get('attempt_timeout_seconds', 600))
                result = json.loads((work / 'result.json').read_text()) if (work / 'result.json').exists() else {
                    'success': False, 'error': f'worker_exit_{proc.returncode}'}
            except subprocess.TimeoutExpired:
                result = {'success': False, 'error': 'timeout'}
            event = {'episode_id': episode_id, 'mission': name, 'start_id': start_id, 'condition': condition,
                     'attempt': attempt, 'attempt_id': f'{episode_id}/{attempt}',
                     'status': 'success' if result['success'] else ('error' if result.get('error') else 'task_failure'),
                     'seconds': time.perf_counter() - started, 'error': result.get('error'),
                     'message': result.get('message')}
            row = None
            if result['success']:
                pref = mission['preferences'].get(condition)
                dest = start / condition
                if dest.exists():
                    raise RuntimeError(f'Unindexed successful output already exists: {dest}')
                # Discard upstream scratch plots/empty videos; retain only the successful data.
                ready = root / '.runtime' / 'pending' / name / start_id / f'{condition}.ready'
                if ready.exists():
                    shutil.rmtree(ready)
                ready.mkdir(parents=True)
                for filename in ('trajectory.hdf5', 'video.mp4'):
                    if (work / filename).exists():
                        shutil.move(str(work / filename), ready / filename)
                row = {'schema_version': 2, 'episode_id': episode_id, 'mission': name, 'start_id': start_id,
                       'attempt': attempt,
                       'layout_seed': layout_seed, 'planner_seed': planner_seed, 'success': True,
                       'raw_metrics': result['raw_metrics'],
                       'metric_protocol': result['metric_protocol'], 'num_steps': result['num_steps'],
                       'initial_state_verified': result['initial_state_verified'],
                       'initial_state_hash': result['initial_state_hash'], 'scene_hash': result['scene_hash'],
                       'settled_state_hash': result['settled_state_hash'],
                       'initial_state_path': str((start / 'initial_state.npz').relative_to(root)),
                       'scene_path': str((start / 'scene.xml').relative_to(root)),
                       'trajectory': {'path': str((dest / 'trajectory.hdf5').relative_to(root)), 'group': result['group']}}
                if 'axes' in mission:
                    row.update(generation_fields(mission, condition, start_id))
                else:
                    row.update(condition=condition, preference=pref['preference'] if pref else None,
                               axis=pref['axis'] if pref else None,
                               preference_value=result['raw_metrics'][pref['metric']] if pref else None,
                               canonical_prompt=mission['task'] + (f" Preference: {pref['preference']}." if pref else ''),
                               reference_episode=f'{name}/{start_id}/reference' if pref else None)
                atomic_json(ready / 'record.json', {'row': row, 'event': event})
                ready.replace(dest)
            atomic_json(root / '.runtime' / 'pending' / name / start_id / f'{condition}_{attempt}.json', event)
            shutil.rmtree(work)
            ack = threading.Event() if cfg.get('hf', {}).get('repo_id') else None
            messages.put((event, row, ack))
            if ack is not None:
                while not ack.wait(.2):
                    if stop.is_set():
                        return
                if stop.is_set():
                    return
            if result.get('error'):
                raise RuntimeError(f"Generation error for {episode_id}: {result['error']}: {result.get('message', '')}")
            if row:
                break

    if temporary:
        shutil.rmtree(root / '.runtime' / 'cache' / name / start_id, ignore_errors=True)


def statistics(cfg, rows, events):
    by_condition, coverage = {}, []
    for mission, mc in cfg['mission_configs'].items():
        conditions = ['reference'] + mc['enabled_preferences']
        for condition in conditions:
            subset = [e for e in events if e['mission'] == mission and e['condition'] == condition]
            successes = sum(r['mission'] == mission and row_condition(r) == condition for r in rows)
            by_condition[f'{mission}/{condition}'] = {
                'requested_starts': cfg['num_starts'], 'saved_successes': successes,
                'attempts': len(subset), 'task_failures': sum(e['status'] == 'task_failure' for e in subset),
                'errors': sum(e['status'] == 'error' for e in subset),
                'missing_starts': cfg['num_starts'] - successes}
        for i in range(cfg['num_starts']):
            sid = f'start_{i:06d}'
            present = {row_condition(r) for r in rows if r['mission'] == mission and r['start_id'] == sid}
            coverage.append({'mission': mission, 'start_id': sid, 'saved': sorted(present),
                             'missing': [c for c in conditions if c not in present]})
    return {'saved_trajectories': len(rows), 'complete_starts': sum(not s['missing'] for s in coverage),
            'partial_starts': sum(bool(s['saved']) and bool(s['missing']) for s in coverage),
            'by_condition': by_condition, 'coverage': coverage}


def generate(cfg):
    root = Path(cfg['output']).resolve(); root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root):
        source = source_info()
        frozen = {**cfg, 'upstream_commit': source['commit'], 'layout_version': 2}
        config_path = root / 'config.json'
        if config_path.exists():
            old = json.loads(config_path.read_text())
            # Runtime controls may change on resume; scientific settings must not.
            ignored = {'workers', 'output', 'simulator_python', 'hf', 'attempt_timeout_seconds'}
            if {k: v for k, v in old.items() if k not in ignored} != {k: v for k, v in frozen.items() if k not in ignored}:
                raise ValueError('Run configuration changed: choose a new output directory')
        else:
            atomic_json(config_path, frozen)
        manifest = root / 'generation/trajectories.jsonl'; journal = root / 'generation/attempts.jsonl'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        rows, events = read_rows(manifest, repair=True), read_rows(journal, repair=True)
        if not manifest.exists():
            manifest.touch()
        if not journal.exists():
            journal.touch()
        indexed, logged = {r['episode_id'] for r in rows}, {e['attempt_id'] for e in events}
        publisher = Publisher(root, cfg.get('hf'))
        temporary = publisher.enabled and not publisher.config.get('keep_local', False)
        def publish(paths):
            publisher.publish(paths, prune=temporary, required=temporary)
        stop = threading.Event()
        # Recover artifacts finalized before the writer appended the manifest.
        for path in sorted(root.glob('trajectories/*/*/*/record.json')):
            if path.parent.name.startswith('.'):
                continue  # an interrupted pre-finalization directory is not committed
            record = json.loads(path.read_text())
            row, event = record['row'], record['event']
            if row['episode_id'] not in indexed:
                append_jsonl(manifest, row); rows.append(row); indexed.add(row['episode_id'])
            if event['attempt_id'] not in logged:
                append_jsonl(journal, event); events.append(event); logged.add(event['attempt_id'])
        for path in root.glob('.runtime/pending/*/*/*.json'):
            event = json.loads(path.read_text())
            if event['attempt_id'] not in logged:
                append_jsonl(journal, event); events.append(event); logged.add(event['attempt_id'])
            path.unlink()
        # Retry queued uploads and include recovered artifacts before new work.
        existing_files = [str(p.relative_to(root)) for r in rows for p in (root / r['trajectory']['path']).parent.iterdir() if p.is_file()]
        existing_files += list({r[k] for r in rows for k in ('initial_state_path', 'scene_path')})
        publish(['config.json', 'generation/trajectories.jsonl', 'generation/attempts.jsonl'] + existing_files)
        messages = queue.Queue()
        total_conditions = cfg['num_starts'] * sum(1 + len(m['enabled_preferences']) for m in cfg['mission_configs'].values())
        resolved = set(indexed)
        for event in events:
            cap = cfg['max_reference_attempts'] if event['condition'] == 'reference' else cfg['max_attempts_per_preference']
            if event['attempt'] >= cap:
                resolved.add(event['episode_id'])
        with BackgroundPublisher(publisher, prune=temporary, max_pending=publisher.config.get('max_pending_uploads', 10), batch_size=publisher.config.get('upload_batch_size', 10)) as uploads, tqdm(total=total_conditions, initial=len(resolved), desc='Generation', unit='condition') as progress, ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            futures = [pool.submit(run_start, root, cfg, mission, i, indexed.copy(), events.copy(), messages, stop, temporary)
                       for mission in cfg['mission_configs'].values() for i in range(cfg['num_starts'])]
            try:
                while not all(f.done() for f in futures) or not messages.empty():
                    uploads.check()
                    try:
                        event, row, ack = messages.get(timeout=.5)
                    except queue.Empty:
                        progress.refresh()
                        continue
                    if event['attempt_id'] not in logged:
                        append_jsonl(journal, event); events.append(event); logged.add(event['attempt_id'])
                    pending_receipt = root / '.runtime' / 'pending' / event['mission'] / event['start_id'] / f"{event['condition']}_{event['attempt']}.json"
                    pending_receipt.unlink(missing_ok=True)
                    paths = ['config.json', 'generation/trajectories.jsonl', 'generation/attempts.jsonl', 'generation/stats.json']
                    if row and row['episode_id'] not in indexed:
                        append_jsonl(manifest, row); rows.append(row); indexed.add(row['episode_id'])
                        paths += [str(p.relative_to(root)) for p in (root / row['trajectory']['path']).parent.iterdir() if p.is_file()]
                        paths += [row['initial_state_path'], row['scene_path']]
                    atomic_json(root / 'generation/stats.json', statistics(cfg, rows, events))
                    uploads.submit(paths, trajectory=row is not None)
                    cap = cfg['max_reference_attempts'] if event['condition'] == 'reference' else cfg['max_attempts_per_preference']
                    if (row or event['attempt'] >= cap) and event['episode_id'] not in resolved:
                        resolved.add(event['episode_id']); progress.update(1)
                    progress.set_postfix(saved=len(rows), attempts=len(events), uploads=uploads.pending)
                    if ack is not None:
                        ack.set()
                for future in futures:
                    future.result()
            finally:
                stop.set()
        stats = statistics(cfg, rows, events)
        atomic_json(root / 'generation/stats.json', stats)
        publish(['config.json', 'generation/trajectories.jsonl', 'generation/attempts.jsonl', 'generation/stats.json'])
        return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/generation.yaml')
    p.add_argument('--output'); p.add_argument('--seed', type=int)
    p.add_argument('--num-starts', type=int); p.add_argument('--workers', type=int)
    p.add_argument('--simulator-python')
    p.add_argument('--grid-mode', choices=['full', 'individual'])
    p.add_argument('--video', action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args(); options = vars(a); path = options.pop('config')
    if Path('.env').exists():
        from dotenv import load_dotenv
        load_dotenv('.env', override=False)
    generate(generation_config(path, **options))


if __name__ == '__main__':
    main()
