"""Build a fixed, resumable evaluation manifest; no planner or policy rollouts."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import random
import numpy as np
from tqdm.auto import tqdm
from .configuration import load_yaml, stable_seed
from .grid import request_key
from .storage import Dataset, append_jsonl, atomic_json, fingerprint, read_rows, writer_lock


def requests_for(mission):
    """Every nonempty subset and every higher/lower assignment; no categories."""
    axes = list(mission['axes'])
    return [[dict(axis=a, direction=d) for a,d in zip(subset,directions)]
            for n in range(1,len(axes)+1) for subset in combinations(axes,n)
            for directions in product(('higher','lower'),repeat=n)]


def build_plan(mission, settings, catalog=None):
    if 'counts' in settings:
        raise ValueError('Replace old category counts with num_starts in evaluation config')
    name = settings['mission']
    count = settings.get('num_starts',10)
    if type(count) is not int or count < 1:
        raise ValueError('num_starts must be a positive integer')
    by_request = defaultdict(list)
    for row in catalog or []:
        if row['mission'] == name and row['preferences']:
            text = row.get('Nprompt',row.get('prompt'))
            if text and text.strip():
                by_request[request_key(name,row['preferences'],mission['task'])].append(row)
    plan=[]
    for i in range(count):
        start_id=f'start_{i:06d}'
        for prefs in requests_for(mission):
            key=request_key(name,prefs,mission['task'])
            case=dict(eval_id=f'{start_id}_{key}',start_id=start_id,mission=name,
                num_axes=len(prefs),preferences=prefs,request_id=key,task=mission['task'])
            if catalog is not None:
                if not by_request[key]: raise ValueError(f'Missing rewritten prompt pool: {prefs}')
                rng=random.Random(stable_seed(settings['seed'],start_id,key))
                prompt=rng.choice(sorted(by_request[key],key=lambda r:r['prompt_id']))
                case.update(prompt_id=prompt['prompt_id'],Nprompt=prompt.get('Nprompt',prompt.get('prompt')))
            plan.append(case)
    return plan


def prepare(train_root, prompts, output, settings, rewrite_config=None, concurrency=None):
    source, out = Dataset(train_root), Path(output).resolve()
    frozen, training = source.json('config.json'), source.rows()
    mission = settings['mission']; mc = frozen['mission_configs'][mission]
    from .evaluation_language import rewrite_settings, rewrite_cases
    fresh=settings.get('requery_llm',True)
    catalog=None if fresh else source.rows(prompts)
    language=rewrite_settings(source,prompts,rewrite_config,concurrency) if fresh else None
    plan = build_plan(mc, settings, catalog)
    receipt = dict(schema_version=3, settings=settings, source_root=source.root,
                   source_hash=fingerprint(training), prompt_hash=fingerprint(catalog), language_config=language,
                   mission_configs={mission:mc}, plan_hash=fingerprint(plan))
    out.mkdir(parents=True, exist_ok=True)
    with writer_lock(out):
        path = out/'config.json'
        if path.exists() and Dataset(out).json('config.json') != receipt:
            raise ValueError('Evaluation source/config changed; use a new output directory')
        atomic_json(path, receipt)
        if fresh:
            plan=rewrite_cases(plan,mc,language,settings['seed'],out/'language/rewritten.jsonl')
        complete = read_rows(out/'manifest.jsonl', repair=True)
        done = {r['eval_id'] for r in complete}
        starts = read_rows(out/'starts.jsonl', repair=True)
        saved_starts = {r['start_id']:r for r in starts}
        if len(saved_starts)!=len(starts) or len(done)!=len(complete):
            raise ValueError('Duplicate evaluation state/case records')
        forbidden = {r.get(k) for r in training for k in ('initial_state_hash','settled_state_hash')} - {None}
        forbidden.update(r['initial_state_hash'] for r in starts)
        forbidden.update(r['settled_state_hash'] for r in starts)
        seeds = {r.get('layout_seed') for r in training+starts}
        from .evaluation_rollout import make_env, restore_start
        from .rollout_worker import state_hash, scene_hash
        start_ids=list(dict.fromkeys(r['start_id'] for r in plan))
        for start_id in tqdm(start_ids, desc='Evaluation starts', unit='start'):
            folder=out/'starts'/start_id; folder.mkdir(parents=True,exist_ok=True)
            if start_id in saved_starts:
                saved=saved_starts[start_id]
                if not all((out/saved[k]).is_file() for k in ('initial_state_path','scene_path')):
                    raise ValueError('Completed evaluation start is missing state/scene files')
                continue
            row=dict(start_id=start_id,mission=mission)
            for attempt in range(settings.get('max_state_attempts', 50)):
                seed = stable_seed('evaluation', settings['seed'], start_id, attempt)
                if seed in seeds:
                    continue
                env = make_env(mc, settings, out, seed)
                try:
                    initial = env.sim.get_state().flatten().copy()
                    xml = env.sim.model.get_xml()
                    restore_start(env, initial, seed, settings.get('settle_steps', 5))
                    settled = env.sim.get_state().flatten().copy()
                    if scene_hash(env.sim.model.get_xml()) != scene_hash(xml):
                        raise ValueError('Scene changed while preparing evaluation state')
                    h, sh = state_hash(initial), state_hash(settled)
                    if h in forbidden or sh in forbidden or env.check_success():
                        continue
                    (folder/'scene.xml').write_text(xml)
                    tmp = folder/'initial_state.tmp'
                    with tmp.open('wb') as f:
                        np.savez(f, state=initial, settled_state=settled)
                    tmp.replace(folder/'initial_state.npz')
                    row.update(layout_seed=seed, initial_state_hash=h, settled_state_hash=sh,
                               scene_hash=scene_hash(xml),
                               initial_state_path=str((folder/'initial_state.npz').relative_to(out)),
                               scene_path=str((folder/'scene.xml').relative_to(out)))
                    append_jsonl(out/'starts.jsonl', row)
                    saved_starts[start_id]=row
                    forbidden.update((h, sh)); seeds.add(seed)
                    break
                finally:
                    env.close()
            else:
                raise RuntimeError(f'Could not sample a new unsolved state: {start_id}')
        # A resumed interrupted manifest append reuses the already-saved starts.
        for case in plan:
            if case['eval_id'] not in done:
                append_jsonl(out/'manifest.jsonl',{**case,**saved_starts[case['start_id']]})
        rows = read_rows(out/'manifest.jsonl')
        atomic_json(out/'stats.json', dict(cases=len(rows),starts=len(saved_starts),
                    cases_by_axis_count=dict(Counter(r['num_axes'] for r in rows)),
                    unique_prompts=len({r['Nprompt'] for r in rows}),
                    language_source=('fresh per-case LLM calls; no overlap/uniqueness checks' if fresh else 'existing training rewrite catalog')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root', required=True)
    p.add_argument('--prompts', required=True, help='Training catalog; fresh mode reads its adjacent config.json for the exact training prompt')
    p.add_argument('--config', default='configs/evaluation.yaml')
    p.add_argument('--requery-llm',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--rewrite-config',help='Optional YAML override; default uses saved training rewrite configuration')
    p.add_argument('--llm-concurrency',type=int)
    p.add_argument('--env-file',default='.env')
    p.add_argument('--num-starts', type=int, help='Override config; default 10')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    from dotenv import load_dotenv
    load_dotenv(a.env_file,override=False)
    settings=load_yaml(a.config)
    if a.requery_llm is not None: settings['requery_llm']=a.requery_llm
    if a.num_starts is not None: settings['num_starts']=a.num_starts
    prepare(a.train_root,a.prompts,a.output,settings,a.rewrite_config,a.llm_concurrency)


if __name__ == '__main__':
    main()
