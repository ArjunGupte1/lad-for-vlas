"""Import pinned upstream implementations from the complete checkout.

Namespace packages bypass upstream's simulator-heavy __init__.py files without
changing any source. LIBERO_PERM_ROOT must name the repository root, not LIBERO/.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2] / 'third_party/libero_perm'
COMMIT = '712c808f4836046fb63df190a49f4cc00d09b9ec'


def source_root():
    return Path(os.environ.get('LIBERO_PERM_ROOT', ROOT)).expanduser().resolve()


@lru_cache(maxsize=None)
def _namespace(root):
    receipt = json.loads((Path(__file__).resolve().parents[1] / 'upstream_lock.json').read_text())
    for relative, expected in receipt['files'].items():
        if not relative.endswith('.py'):
            continue
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Upstream source differs from pinned commit {COMMIT}: {path}')
    name = '_perm_' + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    for suffix in ('', '.Preference', '.Preference.low_level'):
        package = types.ModuleType(name + suffix)
        package.__path__ = [str(root / 'LIBERO' / suffix.lstrip('.').replace('.', '/'))]
        sys.modules[name + suffix] = package
    return name



def source_info():
    root = source_root()
    _namespace(root)  # Fail early if an external checkout has incompatible code.
    return {'commit': COMMIT, 'mode': 'checkout',
            'path': str(root)}
