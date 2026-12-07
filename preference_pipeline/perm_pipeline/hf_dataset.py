"""Expose existing JSONL tables as native HF configurations; no HDF5 duplication."""
import argparse
import re
from pathlib import Path
import shutil
import yaml
from .storage import safe_relative

TABLES = {
    'trajectories': 'generation/trajectories.jsonl',
    'prompts': 'language/rewritten.jsonl',
    'dpo': 'dpo/pairs.jsonl',
    'fpl': 'fpl/pairs.jsonl',
}


def dataset_card(root, prefix='', existing='', snapshots=None, available_paths=None, table_paths=None):
    """Merge only this run's table declarations, preserving other configs/body."""
    root = Path(root)
    prefix = prefix.strip('/')
    if prefix:
        safe_relative(prefix)
    metadata, body = {}, existing
    if existing.startswith('---\n'):
        parts = existing.split('\n---', 1)
        if len(parts) != 2:
            raise ValueError('Malformed existing HF card; refusing to overwrite it')
        metadata = yaml.safe_load(parts[0][4:]) or {}
        body = parts[1].lstrip('\r\n')
    if not isinstance(metadata, dict) or not isinstance(metadata.get('configs', []), list):
        raise ValueError('Invalid existing HF card metadata')
    configs = {c['config_name']: c for c in metadata.get('configs', [])}
    stem = re.sub(r'[^A-Za-z0-9_-]', '--', prefix) if prefix else 'default'
    found = []
    for name, relative in (TABLES if table_paths is None else table_paths).items():
        if available_paths is not None and relative not in available_paths:
            continue
        path = root / relative
        data = (snapshots or {}).get(relative)
        if data is None and path.is_file():
            data = path.read_bytes()
        if not data or not data.strip():
            continue
        config_name = f'{stem}-{name}'
        configs[config_name] = {'config_name': config_name, 'data_files': [
            {'split': 'data', 'path': '/'.join(x for x in (prefix, relative) if x)}]}
        found.append(relative)
    if not configs:
        return None, []
    metadata['configs'] = list(configs.values())
    if not body.strip():
        body = """# LIBERO-PeRM preference trajectories and training tables

Choose a configuration with `datasets.load_dataset(repo_id, config_name)`.
Each configuration exposes a `data` split. DPO rows retain their own `split`
column; filter that column to select train/validation/test. Raw trajectories
are not automatically assigned training splits. Prompt catalogs are shared text
resources, not independent train/test observations.

HDF5 paths are relative to the run prefix, not to the table's directory. The
HDF5/video files are companion artifacts; the viewer displays metadata and
training records rather than rendering simulator episodes. Frozen `config.json`
under each run prefix defines indexed levels and measurement semantics.
"""
    return '---\n' + yaml.safe_dump(metadata, sort_keys=False) + '---\n\n' + body, found


def prepare(root, output, prefix=''):
    """Create a local Hub-layout preview, copying only small tables/configs."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if root == output or root.is_relative_to(output):
        raise ValueError('Use a separate preview output, not the source run or its parent')
    card_path = output / 'README.md'
    card, files = dataset_card(root, prefix, card_path.read_text() if card_path.exists() else '')
    if card is None:
        raise ValueError('No nonempty dataset tables found')
    output.mkdir(parents=True, exist_ok=True)
    for relative in files + ['config.json']:
        source = root / relative
        if source.exists():
            dest = output / prefix / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    card_path.write_text(card)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    prepare(args.root, args.output, args.prefix)


if __name__ == '__main__':
    main()
