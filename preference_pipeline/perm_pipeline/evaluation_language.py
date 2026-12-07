"""Fresh per-case eval wording, using the training prompt/interface without deduplication."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
from tqdm.auto import tqdm
from .configuration import load_yaml, stable_seed
from .language_generation import rewrite_instruction
from .pairwise import synonyms
from .storage import append_jsonl, fingerprint, read_rows


def rewrite_settings(source, prompts, override=None, concurrency=None):
    if override:
        config=load_yaml(override)
    else:
        path=Path(prompts).with_name('config.json')
        receipt=json.loads((path if path.is_absolute() else source.file(str(path))).read_text())
        config=dict(receipt['config'])
        config['model']=config.get('model') or receipt.get('model')
    config=dict(config)
    config['model']=config.get('model') or os.environ.get('REWRITE_MODEL')
    if concurrency is not None: config['concurrency']=concurrency
    if int(config.get('concurrency',8))<1: raise ValueError('Rewrite concurrency must be positive')
    if not config.get('system_prompt'): raise ValueError('Missing training system prompt')
    if config.get('provider','openai') not in ('openai','fake'): raise ValueError('Unsupported rewrite provider')
    return config


def rewrite_cases(plan, mission, config, seed, output):
    """Caller owns the run's writer lock. Save each response; resume without requerying."""
    output=Path(output)
    saved={r['eval_id']:r for r in read_rows(output,repair=True)}
    pending=[r for r in plan if r['eval_id'] not in saved]
    fake=config.get('provider')=='fake'
    if pending and not fake and (not config.get('model') or not os.environ.get('OPENAI_API_KEY')):
        raise ValueError('Set OPENAI_API_KEY in .env and a rewrite model')
    client=None
    if pending and not fake:
        from openai import OpenAI
        client=OpenAI(timeout=60,max_retries=3)
    def one(case):
        rng=random.Random(stable_seed('eval-wording',seed,case['eval_id']))
        wordings=[rng.choice(synonyms(mission['axes'][p['axis']],p['direction'])) for p in case['preferences']]
        text=rewrite_instruction(case['task'],wordings,config,client,config.get('model'),fake)
        # Basic output validity only. No train-overlap, semantic or duplicate checks.
        if not isinstance(text,str) or not text.strip(): raise ValueError('Empty LLM response')
        text=text.strip()
        return dict(eval_id=case['eval_id'],request_id=case['request_id'],
                    Nprompt=text,prompt_id=fingerprint([case['eval_id'],text])[:24],input_wordings=wordings)
    errors=[]
    try:
        with ThreadPoolExecutor(max_workers=int(config.get('concurrency',8))) as pool:
            futures={pool.submit(one,case):case['eval_id'] for case in pending}
            for future in tqdm(as_completed(futures),total=len(futures),desc='Eval wording',unit='prompt'):
                try:
                    row=future.result(); append_jsonl(output,row); saved[row['eval_id']]=row
                except Exception as exc:
                    errors.append((futures[future],type(exc).__name__))
        if errors: raise RuntimeError(f'{len(errors)} eval rewrites failed ({errors[:3]}); rerun to retry missing cases')
        return [{**case,**{k:saved[case['eval_id']][k] for k in ('Nprompt','prompt_id')}} for case in plan]
    finally:
        if client: client.close()
