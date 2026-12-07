import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from perm_pipeline.storage import atomic_json, append_jsonl, read_rows, Publisher
from perm_pipeline.convert_dpo import convert
from perm_pipeline.calibrate import calibrate
from perm_pipeline.rewrite import rewrite
from perm_pipeline.generate import generate


def cfg():
    return {'seed': 329, 'num_starts': 1, 'workers': 2, 'max_attempts_per_preference': 2,
            'max_reference_attempts': 2, 'video': False, 'hf': {},
            'mission_configs': {'pudding': {'mission': 'pudding', 'task': 'Put pudding in basket.',
                'enabled_preferences': ['faster', 'smoother'], 'preferences': {
                    'faster': {'axis': 'speed', 'metric': 'speed', 'direction': -1,
                               'preference': 'Move faster', 'params': {'min_speed': 2, 'max_speed': 2}},
                    'smoother': {'axis': 'acceleration', 'metric': 'acceleration', 'direction': -1,
                                 'preference': 'Avoid sudden acceleration', 'params': {'max_acc': .03}}}}}}


def row(condition, speed=100, acceleration=.01, start='start_000000'):
    return {'episode_id': f'pudding/{start}/{condition}', 'mission': 'pudding', 'condition': condition,
            'preference': 'Move faster' if condition == 'faster' else None,
            'start_id': start, 'success': True, 'initial_state_verified': True,
            'initial_state_hash': 'init', 'settled_state_hash': 'settled', 'scene_hash': 'scene',
            'raw_metrics': {'speed': speed, 'acceleration': acceleration},
            'trajectory': {'path': condition + '.hdf5', 'group': '/data/demo_0'},
            'rewritten_prompt': 'Quickly put pudding in the basket.',
            'canonical_prompt': 'Put pudding in basket. Preference: Move faster.'}


def test_dpo_flips_ties_missing_and_mismatched_starts():
    rows = [row('reference', 100), row('faster', 120), row('smoother', acceleration=.005)]
    pairs, stats = convert(rows, cfg())
    assert len(pairs) == 2
    fast = next(p for p in pairs if p['condition'] == 'faster')
    assert fast['reference_better'] and fast['chosen_episode'].endswith('/reference')
    assert stats['total']['flipped_reference_better'] == 1
    assert len({p['split'] for p in pairs}) == 1
    rows[1]['raw_metrics']['speed'] = 100
    assert convert(rows, cfg())[1]['total']['tie'] == 1
    rows[1]['settled_state_hash'] = 'different'
    assert convert(rows, cfg())[1]['total']['unmatched_initial_state'] == 1
    assert convert(rows[1:], cfg())[1]['total']['missing_reference'] == 2


def test_calibration_keeps_conditions_separate_and_rejects_reversed(tmp_path):
    atomic_json(tmp_path / 'config.json', cfg())
    for r in [row('reference', 100), row('faster', 120), row('smoother', acceleration=.005)]:
        append_jsonl(tmp_path / 'generation/trajectories.jsonl', r)
    result = calibrate(tmp_path)['anchors']['pudding']
    assert not result['faster']['valid']
    assert result['smoother']['valid']
    assert result['smoother']['reference_median'] == .01
    assert result['smoother']['overlapping_starts'] == 1


def test_jsonl_torn_tail_and_lock(tmp_path):
    from perm_pipeline.storage import writer_lock
    p = tmp_path / 'rows.jsonl'
    append_jsonl(p, {'n': 1})
    with p.open('ab') as f:
        f.write(b'{"n":')
    with pytest.raises(ValueError):
        read_rows(p)
    assert read_rows(p, repair=True) == [{'n': 1}]
    append_jsonl(p, {'n': 2})
    assert len(read_rows(p)) == 2
    with writer_lock(tmp_path):
        with pytest.raises(RuntimeError):
            with writer_lock(tmp_path):
                pass


def test_fake_rewrite_is_additive_resumable_and_uses_synonyms(tmp_path):
    atomic_json(tmp_path / 'config.json', cfg())
    source = tmp_path / 'generation/trajectories.jsonl'
    append_jsonl(source, row('reference')); append_jsonl(source, row('faster'))
    before = source.read_bytes()
    conf = {'system_prompt': 'Rewrite.', 'concurrency': 4, 'use_synonyms': True,
            'synonyms': {'faster': ['Hurry']}}
    out = tmp_path / 'rewritten.jsonl'
    rewrite(tmp_path, 'generation/trajectories.jsonl', out, conf, fake=True)
    saved = out.read_bytes()
    rewrite(tmp_path, 'generation/trajectories.jsonl', out, conf, fake=True)
    assert source.read_bytes() == before and out.read_bytes() == saved
    rewritten = next(r for r in read_rows(out) if r['condition'] == 'faster')
    assert rewritten['preference'] == 'Move faster'
    assert rewritten['rewrite']['input_preference'] == 'Hurry'
    assert rewritten['rewrite']['provider'] == 'fake'
    with pytest.raises(ValueError, match='NEW'):
        rewrite(tmp_path, 'generation/trajectories.jsonl', source, conf, fake=True)


def test_partial_generation_discards_failed_data_and_resumes(tmp_path, monkeypatch):
    import perm_pipeline.generate as module
    conf = cfg(); conf['output'] = str(tmp_path); conf['num_starts'] = 2
    calls = []
    def fake_run(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        work, start = Path(job['work']), Path(job['start_dir'])
        calls.append(job['condition'])
        # Failed binary data must not survive, even when upstream wrote it.
        (work / 'trajectory.hdf5').write_bytes(b'test trajectory')
        (start / 'initial_state.npz').write_bytes(b'test start')
        (start / 'scene.xml').write_text('<mujoco/>')
        success = job['condition'] != 'smoother'
        result = {'success': success, 'num_steps': 10, 'raw_metrics': {'speed': 10, 'acceleration': .01},
                  'metric_protocol': 'upstream-v1-whole-episode-speed', 'group': '/data/demo_0',
                  'initial_state_verified': True, 'initial_state_hash': 'init', 'scene_hash': 'scene',
                  'settled_state_hash': 'settled'}
        atomic_json(work / 'result.json', result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    stats = generate(conf)
    assert stats['saved_trajectories'] == 4 and stats['partial_starts'] == 2
    assert stats['by_condition']['pudding/smoother']['task_failures'] == 4
    assert len(list(tmp_path.rglob('trajectory.hdf5'))) == 4
    count = len(calls)
    generate(conf)
    assert len(calls) == count
    # Artifact receipt repairs a lost final manifest append, without resimulation.
    (tmp_path / 'generation/trajectories.jsonl').write_text('')
    generate(conf)
    assert len(read_rows(tmp_path / 'generation/trajectories.jsonl')) == 4 and len(calls) == count


def test_hf_publisher_failure_is_retryable_and_uploads_manifest(tmp_path, monkeypatch):
    import huggingface_hub
    attempts = []
    class FakeApi:
        def __init__(self, **kwargs): pass
        def create_repo(self, *args, **kwargs): pass
        def create_commit(self, *args, **kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise ConnectionError('offline')
            return SimpleNamespace(oid='revision123')
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeApi)
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('reference'))
    publisher = Publisher(tmp_path, {'repo_id': 'user/test', 'prefix': 'run'})
    publisher.publish(['generation/trajectories.jsonl'])
    assert publisher.state['pending'] == ['generation/trajectories.jsonl']
    Publisher(tmp_path, publisher.config).publish()
    state = json.loads((tmp_path / '.runtime/upload_status.json').read_text())
    assert state['pending'] == [] and state['revision'] == 'revision123'
    assert attempts[-1]['operations'][0].path_in_repo == 'run/generation/trajectories.jsonl'



def test_all_pairs_uses_metrics_and_retains_expected_winner_prompt():
    rows = [row('reference', 80, .02), row('faster', 100, .01),
            row('smoother', 90, .005)]
    rows[1]['rewritten_prompt'] = 'Quickly put pudding in the basket.'
    rows[2]['rewritten_prompt'] = 'Smoothly put pudding in the basket.'
    pairs, stats = convert(rows, cfg(), all_pairs=True)
    assert len(pairs) == 4
    assert len({p['pair_id'] for p in pairs}) == 4
    fast = [p for p in pairs if p['condition'] == 'faster']
    assert {p['chosen_episode'] for p in fast} == {rows[0]['episode_id'], rows[2]['episode_id']}
    assert all(p['prompt'] == rows[1]['rewritten_prompt'] for p in fast)
    assert all(p['expected_winner_episode'] == rows[1]['episode_id'] for p in fast)
    assert all(p['flipped_expected_winner'] for p in fast)
    assert stats['total']['flipped_expected_winner'] == 2
    assert stats['total']['flipped_reference_better'] == 1
    assert stats['total']['flipped_other_preference_better'] == 1
    assert stats['by_preference']['pudding/faster']['flipped_expected_winner'] == 2
    assert all(p['label_source'] == 'raw_metric' for p in pairs)
    rows[2]['raw_metrics']['speed'] = 100
    assert convert(rows, cfg(), all_pairs=True)[1]['total']['tie'] == 1
    rows[2]['raw_metrics']['acceleration'] = None
    assert convert(rows, cfg(), all_pairs=True)[1]['total']['missing_metric'] == 2
    rows[2]['settled_state_hash'] = 'different'
    assert len(convert(rows, cfg(), all_pairs=True)[0]) == 1


def test_layout_defaults_and_sidecars_do_not_overwrite_run_config(tmp_path):
    from perm_pipeline.storage import output_path, sidecar, Dataset
    assert output_path(tmp_path, None, 'dpo/pairs.jsonl') == tmp_path / 'dpo/pairs.jsonl'
    assert sidecar(tmp_path / 'language/rewritten.jsonl', 'config', 'rewritten') == tmp_path / 'language/config.json'
    assert sidecar(tmp_path / 'rewritten.jsonl', 'config', 'rewritten') == tmp_path / 'rewritten.config.json'
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('reference'))
    assert len(Dataset(tmp_path).rows()) == 1
    with pytest.raises(ValueError, match='explicit local'):
        output_path('hf://datasets/user/data', None, 'dpo/pairs.jsonl')


def test_missing_api_key_creates_no_language_output(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    atomic_json(tmp_path / 'config.json', cfg())
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('faster'))
    original = (tmp_path / 'generation/trajectories.jsonl').read_bytes()
    with pytest.raises(ValueError, match='OPENAI_API_KEY'):
        rewrite(tmp_path, 'generation/trajectories.jsonl', None,
                {'provider': 'openai', 'model': 'unused-test-model', 'system_prompt': 'Rewrite.'})
    assert not (tmp_path / 'language').exists()
    assert (tmp_path / 'generation/trajectories.jsonl').read_bytes() == original


def test_reference_rewrite_copies_task_without_api(tmp_path, monkeypatch):
    import sys
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('REWRITE_MODEL', raising=False)
    monkeypatch.setitem(sys.modules, 'openai', None)  # importing a client would fail
    atomic_json(tmp_path / 'config.json', cfg())
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('reference'))
    rewrite(tmp_path, 'generation/trajectories.jsonl', None, {'system_prompt': 'Rewrite.'})
    result, = read_rows(tmp_path / 'language/rewritten.jsonl')
    assert result['rewritten_prompt'] == cfg()['mission_configs']['pudding']['task']
    assert result['rewrite']['provider'] == 'passthrough'
    assert result['rewrite']['response_id'] is None
    assert not result['rewrite']['semantic_review_required']


def test_dpo_prompt_defaults_and_explicit_canonical():
    rows = [row('reference', 100), row('faster', 80)]
    assert convert(rows, cfg())[0][0]['prompt'] == rows[1]['rewritten_prompt']
    assert convert(rows, cfg(), canonical=True)[0][0]['prompt'] == rows[1]['canonical_prompt']
    del rows[1]['rewritten_prompt']
    with pytest.raises(ValueError, match='Missing rewritten_prompt'):
        convert(rows, cfg())
    assert convert(rows, cfg(), canonical=True)[0][0]['prompt'] == rows[1]['canonical_prompt']


def test_hf_cleanup_requires_commit_and_resumes(tmp_path, monkeypatch):
    import huggingface_hub
    rel = 'trajectories/pudding/start_000000/faster/trajectory.hdf5'
    artifact = tmp_path / rel
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b'trajectory')
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('faster'))
    attempts = []
    class FakeApi:
        def __init__(self, **kwargs): pass
        def create_repo(self, *args, **kwargs): pass
        def create_commit(self, *args, **kwargs):
            assert artifact.exists()  # deletion must follow confirmed commit
            attempts.append(1)
            if len(attempts) == 1:
                raise ConnectionError('offline')
            return SimpleNamespace(oid='confirmed')
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeApi)
    conf = {'repo_id': 'user/test', 'prefix': 'run'}
    with pytest.raises(RuntimeError, match='upload failed'):
        Publisher(tmp_path, conf).publish([rel, 'generation/trajectories.jsonl'], prune=True, required=True)
    assert artifact.exists()
    Publisher(tmp_path, conf).publish(required=True)
    assert not artifact.exists()
    assert (tmp_path / 'generation/trajectories.jsonl').exists()
    with pytest.raises(ValueError, match='destination changed'):
        Publisher(tmp_path, {**conf, 'prefix': 'other'}).publish()
    # Durable commit receipt also recovers interrupted cleanup.
    artifact.write_bytes(b'already uploaded')
    state = tmp_path / '.runtime/upload_status.json'
    receipt = json.loads(state.read_text()); receipt['cleanup'] = [rel]
    atomic_json(state, receipt)
    Publisher(tmp_path, conf).publish()
    assert not artifact.exists()


def test_hf_generation_cleanup_and_resume(tmp_path, monkeypatch):
    import huggingface_hub
    import perm_pipeline.generate as module
    commits, calls = [], []
    class FakeApi:
        def __init__(self, **kwargs): pass
        def create_repo(self, *args, **kwargs): pass
        def create_commit(self, *args, **kwargs):
            commits.append([op.path_in_repo for op in kwargs['operations']])
            return SimpleNamespace(oid=str(len(commits)))
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeApi)
    def fake_run(command, **kwargs):
        job = json.loads(Path(command[-1]).read_text())
        calls.append(job['condition'])
        work, start = Path(job['work']), Path(job['start_dir'])
        (work / 'trajectory.hdf5').write_bytes(b'test')
        (work / 'video.mp4').write_bytes(b'video')
        (start / 'initial_state.npz').write_bytes(b'state')
        (start / 'scene.xml').write_text('<mujoco/>')
        atomic_json(work / 'result.json', {'success': True, 'num_steps': 10,
            'raw_metrics': {'speed': 10, 'acceleration': .01}, 'group': '/data/demo_0',
            'metric_protocol': 'test', 'initial_state_verified': True,
            'initial_state_hash': 'init', 'scene_hash': 'scene', 'settled_state_hash': 'settled'})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    conf = cfg(); conf.update(output=str(tmp_path), num_starts=2, hf={'repo_id': 'user/test'})
    assert generate(conf)['saved_trajectories'] == 6
    assert len(calls) == 6
    assert not list(tmp_path.rglob('*.hdf5')) and not list(tmp_path.rglob('*.mp4'))
    assert sum(p.endswith('trajectory.hdf5') for commit in commits for p in commit) == 6
    assert sum(any(p.endswith('trajectory.hdf5') for p in commit) for commit in commits) == 1
    generate(conf)
    assert len(calls) == 6  # cleaned remote episodes must not be regenerated


def test_background_upload_overlaps_and_snapshots(tmp_path):
    import threading
    from perm_pipeline.upload import BackgroundPublisher
    entered, release = threading.Event(), threading.Event()
    received = []
    manifest = tmp_path / 'generation/trajectories.jsonl'
    append_jsonl(manifest, {'episode': 1})
    class SlowPublisher:
        enabled = True
        root = tmp_path
        def publish(self, paths, **kwargs):
            entered.set()
            assert release.wait(5)
            received.append(kwargs['snapshots']['generation/trajectories.jsonl'])
    with BackgroundPublisher(SlowPublisher(), max_pending=10, batch_size=1) as uploads:
        uploads.submit(['generation/trajectories.jsonl'])
        assert entered.wait(5)
        # Work continues while first network call is blocked.
        append_jsonl(manifest, {'episode': 2})
        uploads.submit(['generation/trajectories.jsonl'])
        assert uploads.pending == 2
        release.set()
    assert [len(data.splitlines()) for data in received] == [1, 2]
    assert uploads.pending == 0


def test_background_upload_queue_limit(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from perm_pipeline.upload import BackgroundPublisher
    entered, release, second_started = threading.Event(), threading.Event(), threading.Event()
    class SlowPublisher:
        enabled = True
        root = tmp_path
        def publish(self, *args, **kwargs):
            entered.set()
            assert release.wait(5)
    with BackgroundPublisher(SlowPublisher(), max_pending=1, batch_size=1) as uploads:
        uploads.submit([])
        assert entered.wait(5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            def submit_second():
                second_started.set()
                uploads.submit([])
            future = pool.submit(submit_second)
            assert second_started.wait(5)
            assert not future.done()
            assert uploads.pending == 1
            release.set()
            future.result(timeout=5)
    assert uploads.pending == 0


def test_background_upload_failure_retains_and_stops_queue(tmp_path):
    import threading
    from perm_pipeline.upload import BackgroundPublisher
    release, failed = threading.Event(), threading.Event()
    artifact = tmp_path / 'trajectory.hdf5'; artifact.write_bytes(b'pending')
    calls = []
    class FailingPublisher:
        enabled = True
        root = tmp_path
        def publish(self, *args, **kwargs):
            assert release.wait(5)
            calls.append(1)
            failed.set()
            raise ConnectionError('offline')
    with pytest.raises(RuntimeError, match='Background HF upload failed'):
        with BackgroundPublisher(FailingPublisher(), max_pending=2, batch_size=1) as uploads:
            uploads.submit([])
            uploads.submit([])
            release.set()
    assert calls == [1]  # Later manifests must not be committed after a failure.
    assert artifact.read_bytes() == b'pending'
    with pytest.raises(RuntimeError, match='Background HF upload failed'):
        uploads.check()


def test_hf_rate_limit_has_actionable_error_without_response_body(tmp_path, monkeypatch):
    import huggingface_hub
    class RateLimited(Exception):
        response = SimpleNamespace(status_code=429)
    class FakeApi:
        def __init__(self, **kwargs): pass
        def create_repo(self, *args, **kwargs): pass
        def create_commit(self, *args, **kwargs):
            raise RateLimited('sensitive response deliberately not logged')
    monkeypatch.setattr(huggingface_hub, 'HfApi', FakeApi)
    append_jsonl(tmp_path / 'generation/trajectories.jsonl', row('reference'))
    publisher = Publisher(tmp_path, {'repo_id': 'user/test'})
    with pytest.raises(RuntimeError, match='HTTP 429.*quota'):
        publisher.publish(['generation/trajectories.jsonl'], required=True)
    assert publisher.state['http_status'] == 429
    assert publisher.state['pending'] == ['generation/trajectories.jsonl']
    assert 'sensitive' not in publisher.status_path.read_text()


def test_background_upload_batches_ten_and_flushes_remainder(tmp_path):
    from perm_pipeline.upload import BackgroundPublisher
    received = []
    manifest = tmp_path / 'generation/trajectories.jsonl'
    class RecordingPublisher:
        enabled = True
        root = tmp_path
        def publish(self, paths, **kwargs):
            received.append((paths, kwargs['snapshots']['generation/trajectories.jsonl']))
    with BackgroundPublisher(RecordingPublisher(), max_pending=10, batch_size=10) as uploads:
        for i in range(23):
            append_jsonl(manifest, {'episode': i})
            uploads.submit(['generation/trajectories.jsonl', f'trajectories/{i}/trajectory.hdf5'])
            if i == 8:
                assert not received  # Nine trajectories do not trigger a commit.
        # Failed attempts update metadata without counting toward the batch size.
        uploads.submit(['generation/trajectories.jsonl'], trajectory=False)
    assert [sum(p.endswith('.hdf5') for p in paths) for paths, _ in received] == [10, 10, 3]
    assert [len(data.splitlines()) for _, data in received] == [10, 20, 23]
    assert uploads.pending == 0


def test_background_upload_rejects_unreachable_batch_size(tmp_path):
    from perm_pipeline.upload import BackgroundPublisher
    with pytest.raises(ValueError, match='upload_batch_size'):
        BackgroundPublisher(SimpleNamespace(enabled=True, root=tmp_path), max_pending=5, batch_size=10)
