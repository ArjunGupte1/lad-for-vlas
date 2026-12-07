"""Durable single-writer JSONL, portable dataset roots, and optional HF publishing."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def read_rows(path, repair=False):
    """Only repair a torn final append, never silently skip malformed full lines."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        if not repair:
            raise ValueError(f'Incomplete final JSONL line: {path}')
        data = data[:data.rfind(b'\n') + 1]
        with path.open('wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
    return [json.loads(line) for line in data.splitlines() if line.strip()]


@contextmanager
def writer_lock(directory, name='.writer.lock'):
    """Process-scoped OS lock releases on crash; no stale lock-file problem."""
    import fcntl
    directory = Path(directory) / '.runtime' / 'locks'; directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another writer is active in {directory}') from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def safe_relative(value):
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Expected dataset-relative path: {value}')
    return str(p)


class Dataset:
    """Root is a local directory or hf://datasets/owner/repo@revision[/prefix]."""
    def __init__(self, root):
        self.root = str(root).rstrip('/')
        self.remote = self.root.startswith('hf://datasets/')
        if self.remote:
            if Path('.env').exists():
                from dotenv import load_dotenv
                load_dotenv('.env', override=False)
            parts = self.root[len('hf://datasets/'):].split('/')
            if len(parts) < 2:
                raise ValueError('HF root must include owner/repo')
            repo, sep, revision = '/'.join(parts[:2]).partition('@')
            self.repo, self.revision = repo, revision if sep else 'main'
            self.prefix = '/'.join(parts[2:])

    def file(self, relative):
        relative = safe_relative(relative)
        if not self.remote:
            return Path(self.root) / relative
        from huggingface_hub import hf_hub_download
        filename = '/'.join(p for p in (self.prefix, relative) if p)
        return Path(hf_hub_download(self.repo, filename, repo_type='dataset', revision=self.revision))

    def json(self, relative):
        return json.loads(self.file(relative).read_text())

    def rows(self, relative='generation/trajectories.jsonl'):
        # An explicit absolute manifest path supports remote source + local rewrites.
        path = Path(relative)
        return read_rows(path if path.is_absolute() else self.file(relative))


class Publisher:
    """Single-owner publisher. Durable pending set survives failed uploads."""
    def __init__(self, root, config):
        self.root, self.config = Path(root), config or {}
        self.enabled = bool(self.config.get('repo_id'))
        self.status_path = self.root / '.runtime' / 'upload_status.json'
        self.state = json.loads(self.status_path.read_text()) if self.status_path.exists() else {'pending': []}

    def publish(self, paths=(), *, prune=False, required=False, snapshots=None):
        if not self.enabled:
            return
        destination = [self.config['repo_id'], self.config.get('prefix', '').strip('/')]
        if self.state.get('destination') not in (None, destination):
            raise ValueError('HF destination changed: use a new output directory')
        self.state['destination'] = destination
        self.state['cleanup'] = sorted(set(self.state.get('cleanup', [])) | {
            safe_relative(str(p)) for p in paths
            if prune and str(p).startswith('trajectories/') and Path(p).name in ('trajectory.hdf5', 'video.mp4')})
        self.state['pending'] = sorted(set(self.state['pending']) | {safe_relative(str(p)) for p in paths})
        atomic_json(self.status_path, self.state)
        if not self.state['pending']:
            self._cleanup_uploaded()
            return
        try:
            from huggingface_hub import HfApi, CommitOperationAdd
            api = HfApi(token=os.environ.get('HF_TOKEN'))
            repo = self.config['repo_id']
            api.create_repo(repo, repo_type='dataset', private=self.config.get('private', True), exist_ok=True)
            prefix = self.config.get('prefix', '').strip('/')
            if prefix:
                safe_relative(prefix)
            operations = [CommitOperationAdd(path_in_repo='/'.join(p for p in (prefix, rel) if p),
                                             path_or_fileobj=(snapshots or {}).get(rel, str(self.root / rel)))
                          for rel in self.state['pending']]
            if self.config.get('dataset_card', False):
                from huggingface_hub import hf_hub_download
                from huggingface_hub.errors import EntryNotFoundError
                from .hf_dataset import dataset_card
                try:
                    previous = Path(hf_hub_download(repo, 'README.md', repo_type='dataset',
                                                   token=os.environ.get('HF_TOKEN'))).read_text()
                except EntryNotFoundError:
                    previous = ''
                card, _ = dataset_card(self.root, prefix, previous, snapshots, self.state['pending'])
                if card is not None and card != previous:
                    operations.append(CommitOperationAdd(path_in_repo='README.md',
                                                         path_or_fileobj=card.encode()))
            result = api.create_commit(repo, repo_type='dataset', operations=operations,
                                       commit_message='Save completed preference pipeline records')
            self.state.update(pending=[], revision=result.oid)
            for key in ('last_error', 'http_status', 'error_hint'):
                self.state.pop(key, None)
        except Exception as exc:
            # Never include credentials or potentially sensitive HTTP request bodies.
            self.state['last_error'] = type(exc).__name__
            response = getattr(exc, 'response', None)
            status = getattr(response, 'status_code', None)
            self.state['http_status'] = status
            hints = {
                429: 'HF rate limit reached. Wait for the quota to reset before retrying; frequent commits can exhaust the commit quota.',
                401: 'HF authentication failed. Check your HF token.',
                403: 'HF rejected write access. Check token permissions and repository access.',
                409: 'HF commit conflict. Check for another process writing to this repository.',
            }
            hint = hints.get(status, 'Check HF connectivity and repository access.')
            self.state['error_hint'] = hint
            print(f'HF upload pending ({type(exc).__name__}, HTTP {status}): {hint} Local outputs are safe.', flush=True)
        atomic_json(self.status_path, self.state)
        if not self.state['pending']:
            self._cleanup_uploaded()
        elif required:
            raise RuntimeError(f"HF upload failed (HTTP {self.state.get('http_status')}). "
                               f"{self.state.get('error_hint', '')} "
                               'Generation stopped; unuploaded local files are safe.')

    def _cleanup_uploaded(self):
        # A durable successful commit receipt must precede deletion. On restart,
        # cleanup is retried even if a previous process died between unlinks.
        for relative in self.state.get('cleanup', []):
            (self.root / safe_relative(relative)).unlink(missing_ok=True)
        if self.state.get('cleanup'):
            self.state['cleanup'] = []
            atomic_json(self.status_path, self.state)


def output_path(root, explicit, relative):
    """Explicit output paths are cwd-relative; defaults live under the local run root."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    if str(root).startswith('hf://'):
        raise ValueError('Remote inputs require an explicit local --output')
    return Path(root).expanduser().resolve() / relative


def sidecar(path, name, default_stem):
    """Use short stage filenames by default; custom outputs get unique sidecars."""
    path = Path(path)
    stage = {'rewritten': 'language', 'pairs': 'dpo'}.get(default_stem)
    standard = path.stem == default_stem and path.parent.name == stage
    return path.parent / (f'{name}.json' if standard else f'{path.stem}.{name}.json')
