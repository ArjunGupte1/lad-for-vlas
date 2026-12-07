"""One isolated simulator attempt. Reuses upstream execute_plan without editing it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from .storage import atomic_json


def state_hash(state):
    # Exclude simulator clock; numerical noise below 1e-8 does not change the start.
    return hashlib.sha256(np.round(np.asarray(state)[1:], 8).astype('<f8').tobytes()).hexdigest()


def scene_hash(xml):
    return hashlib.sha256(ET.canonicalize(xml).encode()).hexdigest()


def run(job):
    root, work, start = (Path(job[k]).resolve() for k in ('upstream', 'work', 'start_dir'))
    mission, config = job['mission'], job['config']
    renderer = config.get('renderer', 'auto')
    if renderer == 'auto':
        renderer = 'glfw' if sys.platform == 'darwin' else 'egl'
    os.environ['MUJOCO_GL'] = renderer
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['MPLCONFIGDIR'] = str(Path(job['cache_dir']) / 'matplotlib')
    os.environ['LIBERO_CONFIG_PATH'] = str(work / 'libero_config')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    paths = work / 'libero_config'; paths.mkdir(parents=True, exist_ok=True)
    base = root / 'LIBERO/libero/libero'
    (paths / 'config.yaml').write_text(yaml.safe_dump({
        'benchmark_root': str(base), 'assets': str(base / 'assets'),
        'bddl_files': str(base / 'bddl_files'), 'init_states': str(base / 'init_files'),
        'datasets': str(work)}))
    sys.path.insert(0, str(root / 'LIBERO'))
    os.chdir(root / 'LIBERO')
    # Import renderer binding before upstream motion_gen's historical EGL override.
    from libero.libero.envs import OffScreenRenderEnv
    from TaskGen.task import TaskPlan
    import MotionGen.motion_gen as motion
    from Preference.low_level.speed import SpeedRangePreference, AccRangePreference
    from Preference.low_level.trajectory import HeightOffsetPreference
    classes = {'speed': SpeedRangePreference, 'acceleration': AccRangePreference, 'height': HeightOffsetPreference}
    directory = root / mission['base']['directory']
    info = yaml.safe_load((directory / 'mission_info.yaml').read_text())
    plan = TaskPlan(mission['task'])
    plan.plans = info['task_plan']
    plan.naive_plans = info.get('naive_plan', plan.plans)
    if (directory / 'skill_params.txt').exists():
        plan.load_skill_params(str(directory))
    size = config.get('camera_size', 256)
    random.seed(job['layout_seed']); np.random.seed(job['layout_seed'])
    env = OffScreenRenderEnv(bddl_file_name=str(directory / info['bddl_file']),
                            camera_heights=size, camera_widths=size,
                            camera_names=['agentview', 'frontview_closer', 'frontview', 'robot0_eye_in_hand'],
                            hard_reset=False, ignore_done=True)
    try:
        env.seed(job['layout_seed']); env.reset()
        init_path, xml_path = start / 'initial_state.npz', start / 'scene.xml'
        if init_path.exists():
            xml = xml_path.read_text()
            if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
                env.reset_from_xml_string(xml)
            initial = np.load(init_path)['state']
            env.set_init_state(initial)
        else:
            initial = env.sim.get_state().flatten().copy()
            xml = env.sim.model.get_xml()
            xml_path.write_text(xml)
            with (start / 'initial_state.tmp').open('wb') as f:
                np.savez(f, state=initial); f.flush(); os.fsync(f.fileno())
            (start / 'initial_state.tmp').replace(init_path)
        # Controller reset state depends on reset RNG too, not just qpos/qvel.
        # Keep reset randomness identical; restore planner RNG after settling.
        original_reset = env.reset
        def reset_identically():
            random.seed(job['layout_seed']); np.random.seed(job['layout_seed'])
            env.seed(job['layout_seed'])
            return original_reset()
        env.reset = reset_identically
        motion.INIT_STATE_POOL = [initial]
        motion.PAIR_INDEX = 0
        # Fail loudly if upstream restoration fails silently, and capture settled state.
        original_step, step_count, settled = env.step, 0, None
        def observed_step(action, *args, **kwargs):
            nonlocal step_count, settled
            if step_count == 0:
                if not np.allclose(env.sim.get_state().flatten(), initial, rtol=0, atol=1e-8):
                    raise ValueError('Initial-state restoration mismatch')
                if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
                    raise ValueError('Scene changed across conditions')
            if step_count == 5:
                settled = env.sim.get_state().flatten().copy()
            step_count += 1
            result = original_step(action, *args, **kwargs)
            if step_count == 5:
                random.seed(job['planner_seed']); np.random.seed(job['planner_seed'])
            return result
        env.step = observed_step
        condition = job['condition']
        if 'axes' in mission:
            from Preference.low_level import apply_low_pref
            from .grid import configure_worker
            configure_worker(apply_low_pref, mission['conditions'][condition]['settings'])
            prefs = [classes[s['metric']](**s['params']) for s in mission['conditions'][condition]['settings']]
        else:
            prefs = [] if condition == 'reference' else [classes[mission['preferences'][condition]['metric']](
                **mission['preferences'][condition]['params'])]
        path_dict = {'layout_folder': str(work), 'output_data_folder': str(work)}
        for name, folder in [('hdf5_folder', 'HDF5'), ('video_folder', 'Videos'), ('plot_folder', 'Plots'),
                             ('evaluation_image_folder', 'Evaluation_Images'), ('evaluation_data_folder', 'Evaluation_Images')]:
            target = work / folder; target.mkdir(exist_ok=True)
            path_dict[name] = str(target)
        t = time.perf_counter()
        # Single execution: our global retry policy is task-success-only. Do not invoke
        # upstream's extra acceleration rejection loop behind the user's attempt limit.
        success, _, steps = motion.execute_plan(
            env, _plan=plan.get_real_plans(), task_plan=plan, dataset_id=mission['base']['upstream_mission'],
            path_dict=path_dict, high_pref=None, low_pref2apply=prefs,
            subtask_offset=mission['base'].get('subtask_offset', {}),
            damping_level=mission['base'].get('damping_level', 0),
            batch_id=job['planner_seed'], n_save_video=job['planner_seed'] if config['video'] else -1,
            generate_evaluation_data=False, save_eval_hdf5=False, save_gif=False)
        result = {'success': bool(success), 'num_steps': int(steps), 'seconds': time.perf_counter() - t}
        if success:
            candidates = list((work / 'HDF5').glob('*.hdf5'))
            if len(candidates) != 1 or settled is None:
                raise ValueError('Missing successful HDF5 or settled-state capture')
            shutil.move(str(candidates[0]), work / 'trajectory.hdf5')
            if config['video']:
                videos = [p for p in (work / 'Videos').glob('*.mp4') if p.stat().st_size > 1024]
                if videos:
                    shutil.move(str(videos[0]), work / 'video.mp4')
            from .trajectory_metrics import raw_metrics
            result.update(raw_metrics(work / 'trajectory.hdf5'))
            result.update(initial_state_hash=state_hash(initial), scene_hash=scene_hash(xml),
                          settled_state_hash=state_hash(settled), initial_state_verified=True)
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--job', required=True)
    args = p.parse_args()
    job = json.loads(Path(args.job).read_text())
    try:
        result = run(job)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result = {'success': False, 'error': type(exc).__name__, 'message': str(exc)[:500]}
    atomic_json(Path(job['work']) / 'result.json', result)


if __name__ == '__main__':
    main()
