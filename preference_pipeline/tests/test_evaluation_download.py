from collections import Counter
from enum import IntEnum
import json
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest
from perm_pipeline import evaluation_download as mod


class EntryType(IntEnum):
    FILE = 1
    DIRECTORY = 2
    SYMLINK = 3


class Volume:
    def __init__(self, profiles=('fpl-english',)):
        self.calls = Counter()
        self.listings = []
        self.missing = set()
        self.data = {f'/runs/run/{profile}/scores/{name}':
                     b'{"eval_id":"test"}\n' if name.endswith('.jsonl') else b'{"value":1}\n'
                     for profile in profiles for name in ('stats.json','scored.jsonl','calibration.json','config.json')}
        self.data.update({'/runs/run/calibration.json': b'{"anchors":{}}',
                          '/runs/run/.runtime/run.log': b'Run completed\n',
                          '/runs/run/trajectories/root.hdf5': b'exclude'})
        for profile in profiles:
            for name, data in {
                'config.json': b'{}', 'raw.jsonl': b'{"metrics":{}}\n', 'inference_stats.json': b'{}',
                '.runtime/policy.log': b'Policy log\n', '.runtime/workers/100.log': b'Worker log\n',
                '.runtime/locks/.writer.lock': b'', 'extra.bin': b'\xff\x00\xfe',
                'trajectories/episode/trajectory.hdf5': b'exclude',
                'trajectories/episode/video.mp4': b'exclude',
                'trajectories/episode/result.json': b'{}',
                'diagnostics/trajectories/other.hdf5': b'exclude',
            }.items():
                self.data[f'/runs/run/{profile}/{name}'] = data
    def listdir(self, root, recursive=False):
        assert not recursive
        assert 'trajectories' not in PurePosixPath(root).parts
        self.listings.append(root)
        entries = {}
        for name in self.data:
            if not name.startswith(root + '/'):
                continue
            parts = PurePosixPath(name).relative_to(root).parts
            entries[root + '/' + parts[0]] = EntryType.DIRECTORY if len(parts) > 1 else EntryType.FILE
        return [SimpleNamespace(path=name.lstrip('/'), type=kind) for name, kind in sorted(entries.items())]
    def read_file(self, path):
        self.calls[path] += 1
        if path not in self.data or path in self.missing:
            raise FileNotFoundError(path)
        yield self.data[path]


def test_discovery_repeated_download_and_empty_file_collision(tmp_path):
    volume = Volume(('fpl-english','fpl-numeric'))
    out = tmp_path/'results'; out.touch()
    mod.download_run(volume, 'run', out)
    assert len(list(out.glob('*/scores/*'))) == 8
    expected = {name: data for name, data in volume.data.items()
                if 'trajectories' not in PurePosixPath(name).parts}
    assert set(volume.calls) == set(expected)
    for name, data in expected.items():
        assert (out/PurePosixPath(name).relative_to('/runs/run')).read_bytes() == data
    assert not list(out.rglob('trajectories'))
    assert (out/'fpl-english/diagnostics').is_dir()
    remote = '/runs/run/fpl-english/scores/stats.json'
    volume.data[remote] = b'{"value":2}'
    mod.download_run(volume, 'run', out)
    assert json.loads((out/'fpl-english/scores/stats.json').read_text()) == {'value':2}
    assert not list(out.rglob('*.part'))


def test_profile_selection_and_nonempty_collision(tmp_path):
    volume = Volume(('fpl-english','fpl-numeric'))
    out = tmp_path/'results'; out.write_text('keep me')
    with pytest.raises(FileExistsError, match='Nonempty'):
        mod.download_run(volume, 'run', out)
    assert out.read_text() == 'keep me' and not volume.calls
    volume.listings.clear()
    mod.download_run(volume, 'run', tmp_path/'selected', ['fpl-numeric'])
    assert not any('/fpl-english/' in name for name in volume.calls)
    assert not any('/fpl-english' in name for name in volume.listings)
    assert '/runs/run/calibration.json' in volume.calls
    assert '/runs/run/.runtime/run.log' in volume.calls
    assert not list((tmp_path/'selected').rglob('trajectories'))


def test_partial_network_failure_retries_and_preserves_old_file(tmp_path, monkeypatch):
    sleeps=[]; monkeypatch.setattr(mod.time, 'sleep', sleeps.append)
    destination = tmp_path/'stats.json'; destination.write_text('{"old":1}')
    calls=[]
    def read_file(remote):
        calls.append(remote)
        if len(calls)==1:
            yield b'{"partial":'
            raise TimeoutError('temporary network issue')
        assert destination.read_text() == '{"old":1}'
        yield b'{"new":1}'
    mod.download_file(SimpleNamespace(read_file=read_file),'remote',destination)
    assert len(calls)==2 and sleeps==[1]
    assert json.loads(destination.read_text())=={'new':1}
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.parametrize('name,data', [('stats.json',b'broken'), ('stats.json',b'[,]'),
                                      ('scored.jsonl',b'{"a":1}\n{"b":'), ('scored.jsonl',b'{"a":1}')])
def test_invalid_download_never_replaces_existing_file(tmp_path, name, data):
    destination=tmp_path/name; destination.write_text('{"old":1}\n')
    volume=Volume(); volume.data['remote']=data
    with pytest.raises(ValueError):
        mod.download_file(volume,'remote',destination)
    assert destination.read_text()=='{"old":1}\n'
    assert volume.calls['remote']==1 and not list(tmp_path.glob('*.part'))


def test_retry_limit_and_missing_files_fail_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.time,'sleep',lambda _: None)
    calls=[]
    def read_file(remote):
        calls.append(remote)
        raise ConnectionError('offline')
    destination=tmp_path/'stats.json'; destination.write_text('{"old":1}')
    with pytest.raises(ConnectionError):
        mod.download_file(SimpleNamespace(read_file=read_file),'remote',destination,attempts=3)
    assert len(calls)==3 and destination.read_text()=='{"old":1}'
    volume=Volume(); volume.missing.add('/runs/run/fpl-english/scores/stats.json')
    with pytest.raises(RuntimeError,match='Rerun this command to retry'):
        mod.download_run(volume,'run',tmp_path/'missing')
    assert volume.calls['/runs/run/fpl-english/scores/stats.json']==1


@pytest.mark.parametrize('run,profiles', [('../outside',None), ('run',['../x']), ('run',['']), ('run',['x','x'])])
def test_unsafe_paths_rejected(tmp_path, run, profiles):
    with pytest.raises(ValueError):
        mod.download_run(Volume(),run,tmp_path/'out',profiles)
    assert not (tmp_path/'out').exists()


def test_unknown_profile_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown model profiles'):
        mod.download_run(Volume(), 'run', tmp_path/'out', ['missing'])
    assert not (tmp_path/'out').exists()


def test_run_without_scores_and_json_arrays(tmp_path):
    volume = Volume()
    volume.data = {'/runs/run/config.json': b'{}', '/runs/run/diagnostics.json': b'[1,2,3]'}
    mod.download_run(volume, 'run', tmp_path)
    assert (tmp_path/'config.json').read_bytes() == b'{}'
    assert json.loads((tmp_path/'diagnostics.json').read_bytes()) == [1,2,3]


@pytest.mark.parametrize('path,kind', [('runs/outside/file', EntryType.FILE),
                                     ('runs/run/../outside', EntryType.FILE),
                                     ('runs/run/link', EntryType.SYMLINK)])
def test_listing_paths_and_symlinks_rejected(tmp_path, path, kind):
    volume = Volume()
    volume.listdir = lambda *args, **kwargs: [SimpleNamespace(path=path, type=kind)]
    with pytest.raises(ValueError):
        mod.download_run(volume, 'run', tmp_path/'out')
    assert not volume.calls
