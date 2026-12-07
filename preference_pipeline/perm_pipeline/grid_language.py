"""Bounded, resumable language catalog for grid requests (no trajectory duplication)."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
from tqdm.auto import tqdm
from .grid import request_key
from .pairwise import metric_pairs, requests as pair_requests, resolve_thresholds, synonyms
from .configuration import stable_seed
from .language_generation import rewrite_instruction
from .storage import Dataset, Publisher, fingerprint, append_jsonl, atomic_json, read_rows, writer_lock, sidecar


def rewrite_grid(root, manifest, output, config, fake=False, output_root=None):
    source = Dataset(root)
    if source.remote and output_root is None:
        raise ValueError('Remote rewriting requires --output-root')
    local = Path(output_root or root).resolve()
    output = Path(output).resolve() if output else local / 'language/rewritten.jsonl'
    if not output.is_relative_to(local):
        raise ValueError('Output must be inside output-root')
    frozen, rows = source.json('config.json'), source.rows(manifest)
    if not source.remote and output == (Path(manifest) if Path(manifest).is_absolute() else source.file(manifest)).resolve():
        raise ValueError('Cannot overwrite source manifest')
    thresholds = resolve_thresholds(source, rows, frozen, config.get('thresholds'), config.get('percentile_gap',10))
    requests = {}
    for mission,start,a,b,labels,gaps in metric_pairs(rows,frozen,thresholds,Counter()):
        for prefs,label,axis_labels in pair_requests(labels):
            requests[request_key(mission,prefs,frozen['mission_configs'][mission]['task'])] = (mission,prefs)
    cap = int(config.get('max_prompts_per_request',3))
    retries = int(config.get('max_duplicate_attempts',3))
    if cap < 1 or retries < 1:
        raise ValueError('Prompt cap and duplicate attempts must be positive')
    fake = fake or config.get('provider') == 'fake'
    model = 'fake-no-api' if fake else config.get('model') or os.environ.get('REWRITE_MODEL')
    if requests and not fake and (not model or not os.environ.get('OPENAI_API_KEY')):
        raise ValueError('Set OPENAI_API_KEY and REWRITE_MODEL (or config model); use --fake for offline testing')
    client = None
    if requests and not fake:
        from openai import OpenAI
        client = OpenAI(timeout=60,max_retries=3)
    receipt = {'schema_version':3,'dataset_root':source.root,'source_manifest':manifest,
               'source_hash':fingerprint(rows),'threshold_hash':fingerprint(thresholds),'config':config,'model':model,'fake':fake}
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with writer_lock(local):
            cfgpath = sidecar(output,'config','rewritten')
            if cfgpath.exists() and json.loads(cfgpath.read_text()) != receipt:
                raise ValueError('Language input/config changed; use a new output')
            atomic_json(cfgpath,receipt)
            atomic_json(sidecar(output,'thresholds','rewritten'),thresholds)
            atomic_json(sidecar(output,'source','rewritten'),{'dataset_root':source.root,'schema_version':3})
            completed = read_rows(output,repair=True)
            output.touch(exist_ok=True)
            def one(key,mission,prefs):
                existing = [r for r in completed if r['request_id']==key]
                seen = {r.get('Nprompt',r.get('prompt')).strip().casefold() for r in existing}
                results = []
                mc = frozen['mission_configs'][mission]
                for variant in range(len(existing),cap):
                    accepted = False
                    for attempt in range(retries):
                        rng = random.Random(stable_seed(config.get('seed',0),key,variant,attempt))
                        values = [rng.choice(synonyms(mc['axes'][x['axis']],x['direction'])) for x in prefs]
                        text = rewrite_instruction(mc['task'], values, config, client, model, fake)
                        if text and text.strip().casefold() not in seen:
                            text=text.strip(); seen.add(text.casefold())
                            results.append({'prompt_id':fingerprint([key,text])[:24],'request_id':key,'mission':mission,'preferences':prefs,'Nprompt':text})
                            accepted=True
                            break
                    if not accepted:
                        break
                return results
            failures=[]
            with ThreadPoolExecutor(max_workers=int(config.get('concurrency',8))) as pool:
                pending={pool.submit(one,k,*v):k for k,v in requests.items()}
                for future in tqdm(as_completed(pending),total=len(pending),desc='Rewriting',unit='request'):
                    try:
                        for row in future.result():
                            append_jsonl(output,row)
                    except Exception as exc:
                        failures.append({'request_id':pending[future],'error':type(exc).__name__})
            # Reference text is copied, never sent to the model.
            done={r['request_id'] for r in read_rows(output)}
            for mission,mc in frozen['mission_configs'].items():
                key=request_key(mission,[],mc['task'])
                if key not in done:
                    append_jsonl(output,{'prompt_id':key,'request_id':key,'mission':mission,'preferences':[],'Nprompt':mc['task']})
            counts=Counter(r['request_id'] for r in read_rows(output))
            stats={'requests':len(requests),'prompts':sum(counts.values()),'counts':dict(counts),'under_cap':{k:counts[k] for k in requests if counts[k]<cap},'failures':failures}
            atomic_json(sidecar(output,'stats','rewritten'),stats)
            publisher=Publisher(local,config.get('hf'))
            publisher.publish([str(x.relative_to(local)) for x in (output,cfgpath,sidecar(output,'source','rewritten'),sidecar(output,'stats','rewritten'),sidecar(output,'thresholds','rewritten'))],required=True)
            if failures:
                raise RuntimeError('Some language requests failed; rerun to resume')
            return stats
    finally:
        if client:
            client.close()
