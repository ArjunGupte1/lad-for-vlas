"""Policy-side bridge for the fetched DPO/FPL branches; run in the MODEL environment.

Local authenticated IPC keeps torch/NumPy2 out of the simulator environment.
Only connect trusted local processes: multiprocessing.connection uses pickle.
"""
import argparse
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .configuration import stable_seed, finite_float, integer_setting
from .evaluation_protocol import pack, unpack
from .storage import fingerprint
from .upstream import source_root


def load_dpo(checkpoint, device, base_checkpoint=None):
    """Reuse the DPO branch's loader and validate head-only checkpoint provenance."""
    import json
    import torch
    from openpi_pilot import load_bundle
    state_path=checkpoint if checkpoint.is_file() else checkpoint/'last.pt'
    if state_path.is_file():
        from train_dataset import checkpoint_digest
        saved=torch.load(state_path,map_location='cpu',weights_only=True)
        base=Path(base_checkpoint or saved['base_checkpoint']).resolve()
        if checkpoint_digest(base)!=saved['config']['base_sha256']:
            raise ValueError('DPO base checkpoint does not match training checkpoint')
        _,bundle=load_bundle(base,torch.device(device))
        bundle._model.action_out_proj.load_state_dict(saved['head'])
        bundle._model.eval()
        return bundle,{},1,base
    if base_checkpoint is not None:
        raise ValueError('--base-checkpoint is for a head-only last.pt checkpoint')
    _,bundle=load_bundle(checkpoint,torch.device(device))
    camera=json.loads((checkpoint/'pilot.json').read_text()) if (checkpoint/'pilot.json').exists() else {}
    first=1 if camera.get('observation_timing')=='post_action' else 0
    return bundle,camera,first,checkpoint


def inference_seed(case, index, seed=0):
    """Per-start noise, independent of prompt, batching, worker and scheduling order."""
    return stable_seed('eval-inference-v1', case.get('layout_seed', 0),
                       case.get('start_id', case['eval_id']), seed, index)


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def camera_images(obs):
    return tuple(np.ascontiguousarray(obs[k][::-1, ::-1])
                 for k in ('agentview_image', 'robot0_eye_in_hand_image'))


class Policy:
    def __init__(self, kind, checkpoint, device, code_root, target=.9, base_checkpoint=None,
                 conditioning=None, code_revision=None, expected_sha256=None, seed=0, profile=None,
                 target_settings=None):
        import torch
        self.torch, self.kind, self.device, self.target = torch, kind, device, target
        self.conditioning = conditioning or ('numeric' if kind == 'fpl' else 'english')
        if self.conditioning not in ('english', 'numeric') or (kind != 'fpl' and self.conditioning != 'english'):
            raise ValueError('Numeric conditioning requires the native FPL backend')
        self.seed = seed
        target_details = None
        if kind == 'fpl' and self.conditioning == 'numeric':
            from .evaluation_targets import resolve_numeric_targets
            info = json.loads((checkpoint/'fpl_policy.json').read_text())
            self.axis_targets, target_details = resolve_numeric_targets({**(target_settings or {}), 'target': target}, info)
        sys.path.insert(0, str(code_root))
        sys.path.insert(0, str(source_root()/'LIBERO'))
        hashes = {}
        for relative, expected in (expected_sha256 or {}).items():
            from .storage import safe_relative
            actual = file_sha256(checkpoint/safe_relative(relative))
            if actual != expected:
                raise ValueError(f'Checkpoint checksum mismatch: {relative}')
            hashes[relative] = actual
        if kind == 'fpl':
            from src.fpl_model.policy import load_policy, make_preprocessor, make_postprocessor, POLICY_STATS_FILE
            from src.fpl_model.eval_policy import inference_item
            from src.fpl_model.policy_data import build_prompt
            self.policy, self.info = load_policy(checkpoint, device=device)
            self.pre = make_preprocessor(self.policy, checkpoint/POLICY_STATS_FILE)
            self.post = make_postprocessor(self.policy, checkpoint/POLICY_STATS_FILE)
            self.inference_item, self.build_prompt = inference_item, build_prompt
            self.policy.eval().requires_grad_(False)
            first_action, execute_steps = 1, 8
        else:
            sys.path.insert(0, str(code_root/'vla_dpo'))
            self.policy, self.camera_settings, first_action, base = load_dpo(checkpoint, device, base_checkpoint)
            self.policy._model.eval().requires_grad_(False)
            execute_steps = 5 if kind == 'pi05_libero' else 8
            if kind == 'pi05_libero':
                # Match frozen_english/base_model.py, including float32 sampling.
                self.policy._model.float()
                first_action = 0
            self.checked_batch = False
        revision = code_revision or subprocess.check_output(
            ['git', '-C', str(code_root), 'rev-parse', 'HEAD'], text=True).strip()
        paths = [checkpoint] if checkpoint.is_file() else sorted(checkpoint.rglob('*'))
        if kind != 'fpl' and base != checkpoint:
            paths += sorted(base.rglob('*'))
        # Hash inference inputs, excluding training optimizer/resume state.
        for path in paths:
            if path.is_file() and (path.suffix in ('.json', '.safetensors') or path == checkpoint):
                name = str(path.relative_to(checkpoint)) if checkpoint.is_dir() and path.is_relative_to(checkpoint) else str(path)
                if name not in hashes:
                    hashes[name] = file_sha256(path)
        self.metadata = dict(kind=kind, profile=profile, checkpoint=str(checkpoint), code_revision=revision,
                             checkpoint_signature=fingerprint(hashes), checkpoint_hashes=hashes,
                             target=target, device=device, conditioning=self.conditioning,
                             first_action_index=first_action, execute_steps=execute_steps,
                             noise_protocol='matched-cpu-gaussian-v1', seed=seed)
        self.metadata['hardware'] = dict(torch=torch.__version__, numpy=np.__version__,
            gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None)
        if kind == 'fpl':
            self.metadata['base_checkpoint_sha256'] = self.info['base_checkpoint_sha256']
        if target_details is not None:
            self.metadata.update(target=None, target_mode='percentile', numeric_targets=target_details)

    def reset(self, case):
        """Build conditioning without mutable per-episode state (safe across clients)."""
        mode = getattr(self, 'conditioning', 'numeric' if self.kind == 'fpl' else 'english')
        if mode == 'numeric':
            axes = self.info['axes']
            if any(p['axis'] not in axes for p in case['preferences']):
                raise ValueError('Requested axis absent from FPL checkpoint')
            targets = {a: 0. for a in axes}
            pairs = getattr(self, 'axis_targets', None)
            targets.update({p['axis']: (pairs[p['axis']][p['direction']] if pairs else
                            self.target * (1 if p['direction'] == 'higher' else -1)) for p in case['preferences']})
            prompt = self.build_prompt(case['task'], axes, [targets[a] for a in axes], int(self.info['decimal_places']))
            return dict(mode='oracle_direction_to_score', prompt=prompt, targets=targets)
        return dict(mode='natural_language', prompt=case['Nprompt'])

    def predict_batch(self, requests):
        torch = self.torch
        prompts = [self.reset(r['case'])['prompt'] for r in requests]
        seeds = [inference_seed(r['case'], r['chunk_index'], self.seed) for r in requests]
        observations = [r['obs'] for r in requests]
        cameras = [camera_images(obs) for obs in observations]
        with torch.inference_mode():
            if self.kind == 'fpl':
                from torch.utils.data import default_collate
                from src.fpl_model.eval_policy import INFERENCE_KEYS
                from contextlib import nullcontext
                items = [dict(self.inference_item(*imgs, obs['robot0_joint_pos'], obs['robot0_gripper_qpos'],
                                                  int(self.info['image_size'])), task=prompt)
                         for obs, imgs, prompt in zip(observations, cameras, prompts)]
                batch = self.pre(default_collate(items))
                if batch['observation.language.attention_mask'].all(dim=1).any():
                    raise ValueError('English/state input fills tokenizer capacity; possible truncation')
                batch = {k: batch[k].to(self.device) for k in INFERENCE_KEYS}
                cfg = self.policy.policy.config
                noise = torch.stack([torch.randn((cfg.chunk_size, cfg.max_action_dim),
                         generator=torch.Generator().manual_seed(s)) for s in seeds]).to(self.device)
                amp = torch.autocast('cuda', dtype=torch.bfloat16) if self.device.startswith('cuda') else nullcontext()
                with amp:
                    actions = self.policy.policy.predict_action_chunk(batch, noise=noise)
                result = self.post(actions.float()).detach().cpu().numpy()
            else:
                result = self._openpi_batch(observations, cameras, prompts, seeds)
        if result.ndim != 3 or result.shape[0] != len(requests) or result.shape[2] != 7 or not np.isfinite(result).all():
            raise ValueError('Expected finite [batch, horizon, 7] actions')
        return result

    def _openpi_batch(self, observations, cameras, prompts, seeds):
        import jax
        from openpi.models.model import Observation
        from PolicyEval.hdf5_writer import _quat2axisangle
        torch = self.torch
        inputs, noises, raw_inputs = [], [], []
        for obs, (agent, wrist), prompt, seed in zip(observations, cameras, prompts, seeds):
            if self.camera_settings.get('rotate_images'):
                agent, wrist = (np.ascontiguousarray(a[::-1, ::-1]) for a in (agent, wrist))
            elif self.camera_settings.get('flip_images_horizontal'):
                agent, wrist = (np.ascontiguousarray(a[:, ::-1]) for a in (agent, wrist))
            if self.kind == 'pi05_libero':
                from openpi_client import image_tools
                agent, wrist = (image_tools.convert_to_uint8(image_tools.resize_with_pad(a, 224, 224))
                                for a in (agent, wrist))
            state = np.concatenate((obs['robot0_eef_pos'], _quat2axisangle(obs['robot0_eef_quat']),
                                    obs['robot0_gripper_qpos'])).astype(np.float32)
            raw = {'observation/image': agent, 'observation/wrist_image': wrist,
                   'observation/state': state, 'prompt': prompt}
            raw_inputs.append(raw)
            transformed = self.policy._input_transform(dict(raw))
            if np.asarray(transformed['tokenized_prompt_mask']).all():
                raise ValueError('OpenPI prompt fills tokenizer capacity; possible truncation')
            inputs.append(transformed)
            # Shared 16-slot CPU noise; OpenPI consumes the first 10 slots.
            noises.append(torch.randn((16, 32), generator=torch.Generator().manual_seed(seed))[:10].numpy())
        batch = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=self.device), *inputs)
        actions = self.policy._model.sample_actions(torch.device(self.device), Observation.from_dict(batch),
            noise=torch.as_tensor(np.stack(noises), device=self.device), num_steps=10)
        result = np.stack([self.policy._output_transform({'actions': a, 'state': x['state']})['actions']
                           for x, a in zip(inputs, actions.float().cpu().numpy())])
        if not self.checked_batch:
            official = self.policy.infer(raw_inputs[0], noise=noises[0])['actions']
            np.testing.assert_allclose(result[0], official, rtol=5e-4, atol=5e-4)
            self.checked_batch = True
        return result


def serve(policy, port=6100, max_batch=8, batch_wait_ms=20):
    import threading
    from .evaluation_batching import BatchPredictor
    predictor = BatchPredictor(policy.predict_batch, max_batch, batch_wait_ms)
    policy.metadata.update(max_batch=max_batch, batch_wait_ms=batch_wait_ms)

    def client(connection):
        case = None  # Connection-local; never stored on the shared model.
        with connection:
            while True:
                try:
                    request = connection.recv()
                except EOFError:
                    return
                try:
                    kind = request['kind']
                    if kind == 'metadata':
                        response = policy.metadata
                    elif kind == 'stats':
                        response = predictor.stats()
                    elif kind == 'reset':
                        case = request['case']
                        response = policy.reset(case)
                    elif kind == 'infer':
                        if case is None:
                            raise ValueError('Reset this connection before inference')
                        actions = predictor.submit(dict(case=case, chunk_index=request['chunk_index'],
                            obs={k: unpack(v) for k, v in request['obs'].items()}))
                        response = {'actions': pack(actions)}
                    else:
                        raise ValueError(f'Unknown request {kind}')
                    connection.send(response)
                except Exception as exc:
                    connection.send({'error': f'{type(exc).__name__}: {exc}'})

    with Listener(('127.0.0.1', port), backlog=128, authkey=os.environ['PERM_EVAL_AUTH'].encode()) as listener:
        print(f'Policy ready on localhost:{port}; batch={max_batch}', flush=True)
        while True:
            threading.Thread(target=client, args=(listener.accept(),), daemon=True).start()


def main():
    from .configuration import load_yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', help='Resolved policy JSON/YAML (written by eval-inference)')
    p.add_argument('--kind', choices=['dpo', 'fpl', 'pi05_libero'])
    p.add_argument('--conditioning', choices=['english', 'numeric'])
    p.add_argument('--checkpoint'); p.add_argument('--code-root'); p.add_argument('--code-revision')
    p.add_argument('--base-checkpoint'); p.add_argument('--device', default=None)
    p.add_argument('--port', type=int); p.add_argument('--target', type=float)
    p.add_argument('--target-mode', choices=['fixed', 'percentile'])
    p.add_argument('--seed', type=int); p.add_argument('--max-batch', type=int)
    p.add_argument('--batch-wait-ms', type=float)
    a = vars(p.parse_args())
    path = a.pop('config')
    cfg = load_yaml(path) if path else {}
    cfg.update({k: v for k, v in a.items() if v is not None})
    for key in ('kind', 'checkpoint', 'code_root'):
        if not cfg.get(key):
            p.error(f'{key} is required')
    target = finite_float(cfg.get('target', .9), 'target')
    if target == 0:
        p.error('target must be positive')
    from .evaluation_targets import validate_target_settings
    validate_target_settings(cfg)
    if cfg.get('target_mode', 'fixed') != 'fixed' and (cfg['kind'] != 'fpl' or cfg.get('conditioning', 'numeric') != 'numeric'):
        p.error('Percentile targets require FPL numeric conditioning')
    max_batch = integer_setting(cfg.get('max_batch', 8), 'max_batch')
    wait_ms = finite_float(cfg.get('batch_wait_ms', 20), 'batch_wait_ms')
    policy = Policy(cfg['kind'], Path(cfg['checkpoint']).resolve(), cfg.get('device', 'cuda'),
                    Path(cfg['code_root']).resolve(), target, cfg.get('base_checkpoint'),
                    cfg.get('conditioning'), cfg.get('code_revision'), cfg.get('expected_sha256'),
                    cfg.get('seed', 0), cfg.get('profile'), target_settings=cfg)
    serve(policy, cfg.get('port', 6100), max_batch, wait_ms)


if __name__ == '__main__':
    main()
