"""Four policy profiles on one frozen eval set; one GPU and batched simulator workers per run.

Prepare sources with bash prepare_eval_inference.sh. This module builds/deploys only when
invoked through Modal; importing it locally defines images without loading any models.
"""
import hashlib
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import threading

import modal

PIPE = Path(__file__).resolve().parent if modal.is_local() else Path('/workspace/eval_pipeline')
sys.path.insert(0, str(PIPE))
from perm_pipeline.configuration import load_yaml
from perm_pipeline.storage import safe_relative

CONFIG_PATH = Path(os.environ.get('PERM_EVAL_CONFIG', str(PIPE/'configs/evaluation_inference.yaml')))
CONFIG = load_yaml(CONFIG_PATH)
if modal.is_local():
    CONFIG['sources']['submission_revision'] = subprocess.check_output(['git', '-C', str(PIPE.parent), 'rev-parse', 'HEAD'], text=True).strip()
RESOURCES = CONFIG['modal']
GPU = os.environ.get('PERM_EVAL_GPU', RESOURCES['gpu'])
app = modal.App('329h-eval-inference')


def build_image():
    native = branch = PIPE.parent
    if not (native/'third_party/libero_perm/LIBERO').is_dir():
        raise RuntimeError('Initialize third_party/libero_perm before building the inference image')
    base_image = modal.Image.from_dockerfile(native/'docker/Dockerfile.lean.fpl', context_dir=native/'docker')
    runtime = CONFIG['sources']['openpi_runtime_revision']
    remote_config = '/workspace/eval_pipeline/resolved_inference' + CONFIG_PATH.suffix.lower()
    image = (base_image
        .apt_install('libegl1', 'libgl1', 'libglvnd0', 'libgles2', 'libosmesa6', 'libglib2.0-0', 'ffmpeg', 'git-lfs', 'build-essential')
        .pip_install('uv==0.8.22')
        .env({'GIT_LFS_SKIP_SMUDGE': '1', 'UV_LINK_MODE': 'copy', 'JAX_PLATFORMS': 'cpu'})
        .run_commands(
            'python3.12 -m venv --without-pip /opt/sim && curl -sS https://bootstrap.pypa.io/get-pip.py | /opt/sim/bin/python',
            'mkdir -p /usr/share/glvnd/egl_vendor.d && '
            'echo \'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\' '
            '> /usr/share/glvnd/egl_vendor.d/10_nvidia.json',
            f'git init /opt/openpi && cd /opt/openpi && git fetch --depth=1 https://github.com/Physical-Intelligence/openpi.git {runtime} && git checkout FETCH_HEAD',
            'cd /opt/openpi && uv sync --frozen --no-dev --python 3.11',
            'cd /opt/openpi && cp -R src/openpi/models_pytorch/transformers_replace/. .venv/lib/python3.11/site-packages/transformers/ && '
            'uv pip list --python .venv/bin/python --format freeze > /tmp/openpi-constraints.txt && '
            'uv pip install --python .venv/bin/python -c /tmp/openpi-constraints.txt h5py==3.13.0',
            "cd /opt/openpi && .venv/bin/python -c 'from openpi.models.tokenizer import PaligemmaTokenizer; PaligemmaTokenizer()'",
        )
        .add_local_file(native/'docker/requirements-sim-fpl.txt', '/tmp/requirements-sim-fpl.txt', copy=True)
        .run_commands('/opt/sim/bin/pip install --no-cache-dir -r /tmp/requirements-sim-fpl.txt --extra-index-url https://download.pytorch.org/whl/cpu',
                      '/opt/sim/bin/pip install tqdm imageio imageio-ffmpeg')
        .add_local_dir(native/'third_party/libero_perm/LIBERO', '/opt/libero_perm/LIBERO', copy=True,
                       ignore=['**/__pycache__', '**/*.pyc'])
        # env() is a build step: keep it before startup-only local file mounts.
        .env({'LIBERO_PERM_ROOT': '/opt/libero_perm', 'PYTHONPATH': '/workspace/eval_pipeline:/workspace',
              'TOKENIZERS_PARALLELISM': 'false', 'NVIDIA_DRIVER_CAPABILITIES': 'all',
              'PERM_EVAL_CONFIG': remote_config, 'PERM_EVAL_GPU': GPU})
        .add_local_dir(native/'src', '/workspace/src')
        .add_local_dir(branch/'vla_dpo', '/workspace/models/vla_dpo', ignore=['videos/**', '**/__pycache__'])
        .add_local_dir(PIPE/'perm_pipeline', '/workspace/eval_pipeline/perm_pipeline',
                       ignore=['**/__pycache__', '**/*.pyc', 'test.json'])
        .add_local_dir(PIPE/'configs', '/workspace/eval_pipeline/configs')
        .add_local_file(native/'artifacts/evaluation/fpl-numeric-p05p95/fpl_scores.json',
                        '/workspace/artifacts/evaluation/fpl-numeric-p05p95/fpl_scores.json')
        .add_local_file(CONFIG_PATH, remote_config)
        .add_local_file(PIPE/'upstream_lock.json', '/workspace/eval_pipeline/upstream_lock.json'))
    return image


image = build_image() if modal.is_local() else modal.Image.debian_slim()
results = modal.Volume.from_name(RESOURCES['results_volume'], create_if_missing=True)
mounts = {'/data': modal.Volume.from_name(RESOURCES['data_volume']).read_only(),
          '/out': modal.Volume.from_name(RESOURCES['checkpoint_volume']).read_only(), '/results': results}


@app.function(image=image, gpu=GPU, cpu=RESOURCES['cpu'], memory=RESOURCES['memory_mb'],
              timeout=RESOURCES['timeout_seconds'], volumes=mounts, max_containers=4, retries=0,
              scaledown_window=2)
def infer(config: dict, profile: str, eval_root: str, output: str, workers: int,
          max_batch: int, limit: int = 0, video: bool = False):
    from perm_pipeline.evaluation_inference import run
    results.reload()
    kind = config['profiles'][profile]['kind']
    native = kind == 'fpl'
    model_python = sys.executable if native else '/opt/openpi/.venv/bin/python'
    source = '/workspace' if native else '/workspace/models'
    revision = config['sources'].get('submission_revision', 'submission-working-tree')
    stopped = threading.Event()
    errors = []

    def persist():
        while not stopped.wait(30):
            try:
                results.commit()
            except Exception as exc:
                errors.append(type(exc).__name__)

    thread = threading.Thread(target=persist, daemon=True); thread.start()
    try:
        return run(config, profile, eval_root, output, model_python, '/opt/sim/bin/python', source,
                   revision, workers, max_batch, video, limit or None)
    finally:
        stopped.set(); thread.join()
        results.commit()  # Also preserve successful episodes if a later case fails.
        if errors:
            print(f'{len(errors)} periodic volume commits failed; final commit succeeded', flush=True)


@app.function(image=image, cpu=2, memory=4096, timeout=3600, volumes=mounts)
def score(eval_root: str, output: str, profiles: list[str], train_root: str, continuous: bool):
    results.reload()
    calibration = str(Path(output)/'calibration.json')
    command = ['/opt/sim/bin/python', '-m', 'perm_pipeline', 'eval-score']
    options = ['--config', str(PIPE/'configs/evaluation_scoring.yaml')]
    try:
        subprocess.run(command + ['calibrate', '--train-root', train_root, '--root', eval_root,
                                  '--output', calibration] + options, check=True)
        for profile in profiles:
            dest = Path(output)/profile
            subprocess.run(command + ['score', '--root', eval_root, '--rollouts', str(dest),
                '--calibration', calibration, '--output', str(dest/'scores'),
                '--continuous-scoring' if continuous else '--no-continuous-scoring'] + options, check=True)
    finally:
        results.commit()


def upload_eval(directory):
    """Upload only frozen evaluation inputs under a content-addressed results-volume prefix."""
    root = Path(directory).resolve()
    for name in ('config.json', 'manifest.jsonl'):
        if not (root/name).is_file():
            raise FileNotFoundError(root/name)
    files = [p for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()
             and '.runtime' not in p.relative_to(root).parts and p.suffix in ('.json', '.jsonl', '.npz', '.xml')]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode()); digest.update(path.read_bytes())
    prefix = '/inputs/' + digest.hexdigest()[:20]
    with results.batch_upload(force=True) as batch:
        for path in files:
            batch.put_file(path, prefix + '/' + str(path.relative_to(root)))
    return '/results' + prefix


@app.local_entrypoint()
def main(eval_root: str = '/data/eval/pudding_eval_fresh_v3', eval_local: str = '',
         output: str = 'pudding_eval_v1', profiles: str = 'all', workers: int = 0,
         max_batch: int = 0, limit: int = 0, video: bool = False,
         parallel_models: bool = False, score_after: bool = False, score_only: bool = False,
         train_root: str = '/data/pudding_grid_329', continuous: bool = False,
         numeric_target_mode: str = ''):
    config = deepcopy(CONFIG)
    names = list(CONFIG['profiles']) if profiles == 'all' else profiles.split(',')
    if not names or len(set(names)) != len(names) or any(n not in CONFIG['profiles'] for n in names):
        raise ValueError(f'Choose unique profiles from {list(CONFIG["profiles"])}')
    if numeric_target_mode:
        if numeric_target_mode not in ('fixed', 'percentile'):
            raise ValueError('numeric_target_mode must be fixed or percentile')
        numeric = [name for name in names if config['profiles'][name].get('kind') == 'fpl'
                   and config['profiles'][name].get('conditioning') == 'numeric']
        if not numeric:
            raise ValueError('--numeric-target-mode requires a selected FPL numeric profile')
        for name in numeric:
            config['profiles'][name]['target_mode'] = numeric_target_mode
    if min(workers, max_batch, limit) < 0:
        raise ValueError('Limits must be nonnegative; zero selects defaults/all cases')
    output = '/results/runs/' + safe_relative(output)
    workers = workers or CONFIG['rollout']['workers']
    max_batch = max_batch or CONFIG['server']['max_batch']
    if not score_only:
        from perm_pipeline.evaluation_inference import resolve_profile
        for name in names:
            resolve_profile(config, name, '/workspace', workers=workers, max_batch=max_batch, video=video)
    if eval_local:
        eval_root = upload_eval(eval_local)
    if not score_only:
        calls = []
        try:
            for name in names:
                args = (config, name, eval_root, str(Path(output)/name), workers, max_batch, limit, video)
                if parallel_models:
                    calls.append(infer.spawn(*args))
                else:
                    infer.remote(*args)
            if calls:
                from perm_pipeline.evaluation_inference import wait_for_profiles
                wait_for_profiles(calls)
        except BaseException:
            for call in calls:
                try:
                    call.cancel()
                except Exception as exc:
                    print(f'Could not cancel a remaining model call: {type(exc).__name__}', flush=True)
            raise
    if score_after or score_only:
        score.remote(eval_root, output, names, train_root, continuous)
    print(f'Results: {RESOURCES["results_volume"]}:{output.removeprefix("/results")}')
