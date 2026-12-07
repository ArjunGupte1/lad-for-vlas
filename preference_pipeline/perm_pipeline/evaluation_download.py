"""Download saved Modal evaluation runs, always excluding trajectories."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import time

from tqdm.auto import tqdm
from .configuration import integer_setting
from .storage import safe_relative, writer_lock

def ensure_directory(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'Destination must not be a symlink: {path}')
    if path.is_file():
        if path.stat().st_size:
            raise FileExistsError(f'Nonempty file blocks the destination directory; leaving it untouched: {path}')
        path.unlink()  # Recover the empty file left by Modal's recursive CLI downloader.
    path.mkdir(parents=True, exist_ok=True)


def retry(operation, attempts, retryable):
    for attempt in range(attempts):
        try:
            return operation()
        except retryable:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2 ** attempt, 8))


def validate_file(path, jsonl):
    with path.open(encoding='utf-8') as stream:
        if not jsonl:
            json.load(stream)
        else:
            for number, line in enumerate(stream, 1):
                if not line.endswith('\n'):
                    raise ValueError(f'Incomplete JSONL line {number}')
                if line.strip():
                    json.loads(line)


def download_file(volume, remote, destination, attempts=3, retryable=(TimeoutError, ConnectionError)):
    """A failed read/validation leaves the previous local copy untouched."""
    destination = Path(destination)
    def transfer():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.'+destination.name+'.',
                                             suffix='.part', delete=False) as stream:
                temporary = Path(stream.name)
                for chunk in volume.read_file(remote):
                    stream.write(chunk)
                stream.flush(); os.fsync(stream.fileno())
            if destination.suffix in ('.json', '.jsonl'):
                validate_file(temporary, destination.suffix == '.jsonl')
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    retry(transfer, attempts, retryable)


def run_files(volume, remote_root, profiles, attempts, retryable):
    """List one directory at a time so excluded trees are never traversed."""
    def entries_under(directory):
        entries = retry(lambda: volume.listdir(str(directory), recursive=False), attempts, retryable)
        result = []
        for entry in entries:
            path = PurePosixPath('/' + safe_relative(entry.path.lstrip('/')))
            if path.parent != directory:
                raise ValueError(f'Unexpected path in volume listing: {entry.path}')
            result.append((path, entry.type.name))
        return sorted(result)

    root = PurePosixPath(remote_root)
    entries = entries_under(root)
    if profiles is not None:
        available = {path.name for path, kind in entries if kind == 'DIRECTORY' and path.name != 'trajectories'}
        missing = set(profiles) - available
        if missing:
            raise ValueError(f'Unknown model profiles: {", ".join(sorted(missing))}')
    directories, files = [], []
    pending = [(root, entries)]
    while pending:
        directory, entries = pending.pop()
        for path, kind in entries:
            relative = path.relative_to(root)
            if 'trajectories' in relative.parts:
                continue
            if kind == 'DIRECTORY':
                if directory == root and profiles is not None and path.name not in profiles and not path.name.startswith('.'):
                    continue
                directories.append(relative)
                pending.append((path, entries_under(path)))
            elif kind == 'FILE':
                files.append(relative)
            else:
                raise ValueError(f'Unsupported volume entry type {kind}: {path}')
    return sorted(directories, key=lambda path: (len(path.parts), str(path))), sorted(files)


def download_run(volume, run, output, profiles=None, attempts=3,
                 retryable=(TimeoutError, ConnectionError)):
    integer_setting(attempts, 'attempts')
    run = safe_relative(run)
    if run in ('', '.'):
        raise ValueError('A run name is required')
    remote_root = '/runs/' + run
    if profiles is not None and (not profiles or len(profiles) != len(set(profiles))):
        raise ValueError('Expected at least one unique model profile')
    for profile in profiles or ():
        if '/' in safe_relative(profile) or profile in ('', '.', '..'):
            raise ValueError('Profile must be a single directory name')
    directories, files = run_files(volume, remote_root, profiles, attempts, retryable)
    output = Path(output).absolute()
    ensure_directory(output)
    with writer_lock(output, '.eval-download.lock'):
        for relative in directories:
            ensure_directory(output/relative)
        for relative in tqdm(files, desc='Downloading eval files', unit='file'):
            remote = f'{remote_root}/{relative}'
            try:
                download_file(volume, remote, output/relative, attempts, retryable)
            except Exception as exc:
                raise RuntimeError(f'Could not download {remote}: {exc}. Existing valid local files are preserved. '
                                   'Rerun this command to retry.') from exc
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, help='Run name under the volume\'s /runs directory')
    p.add_argument('--output', help='Default: outputs/eval/<run>')
    p.add_argument('--profiles', default='all', help='All run files, or selected profiles plus shared root files')
    p.add_argument('--volume', default='329H-eval-results')
    p.add_argument('--env', default=os.environ.get('MODAL_ENVIRONMENT', 'main'))
    p.add_argument('--attempts', type=int, default=3, help='Total attempts per transient failure')
    args = p.parse_args()
    try:
        import modal
        from modal import exception
    except ImportError:
        p.error('Install the Modal SDK in this environment: python -m pip install modal')
    transient = (TimeoutError, ConnectionError, exception.ConnectionError, exception.ServiceError,
                 exception.InternalError, exception.ResourceExhaustedError, exception.DataLossError)
    profiles = None if args.profiles == 'all' else [name.strip() for name in args.profiles.split(',')]
    try:
        volume = modal.Volume.from_name(args.volume, environment_name=args.env)
        output = args.output or str(Path('outputs')/'eval'/safe_relative(args.run))
        saved = download_run(volume, args.run, output, profiles, args.attempts, transient)
    except Exception as exc:
        p.exit(1, f'{type(exc).__name__}: {exc}\n')
    print(f'Evaluation files saved to {saved} (trajectories excluded)')


if __name__ == '__main__':
    main()
