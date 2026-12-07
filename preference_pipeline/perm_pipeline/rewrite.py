"""Rewrite a manifest independently; never modify trajectories or the source JSONL."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
from tqdm.auto import tqdm

from .configuration import load_yaml, stable_seed
from .storage import Dataset, Publisher, append_jsonl, atomic_json, fingerprint, read_rows, writer_lock, sidecar


def rewrite(root, manifest, output, config, fake=False, output_root=None):
    source = Dataset(root)
    if any('axes' in m for m in source.json('config.json')['mission_configs'].values()):
        from .grid_language import rewrite_grid
        return rewrite_grid(root, manifest, output, config, fake, output_root)
    if output_root is not None:
        local_root = Path(output_root).expanduser().resolve()
    elif source.remote:
        raise ValueError('Remote rewriting requires --output-root for local results')
    else:
        local_root = Path(root).expanduser().resolve()
    output = Path(output).expanduser().resolve() if output else local_root / 'language/rewritten.jsonl'
    if not output.is_relative_to(local_root):
        raise ValueError('--output must be inside the local run root; use --output-root to choose another root')
    if not source.remote and (Path(manifest) if Path(manifest).is_absolute() else source.file(manifest)).resolve() == output:
        raise ValueError('Rewriting must write a NEW manifest')
    rows, frozen = source.rows(manifest), source.json('config.json')
    config = {**config, 'provider': 'fake' if fake else config.get('provider', 'openai'),
              'reference_mode': 'copy_task'}
    needs_llm = any(row['condition'] != 'reference' for row in rows)
    is_fake = config['provider'] == 'fake'
    if not is_fake and config['provider'] != 'openai':
        raise ValueError('Supported providers: openai or fake')
    model = 'fake-no-api' if is_fake else config.get('model') or os.environ.get('REWRITE_MODEL')
    if needs_llm and not model:
        raise ValueError('Set REWRITE_MODEL in .env or model in rewriting config')
    if needs_llm and not is_fake and not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('Set OPENAI_API_KEY in .env')
    config['model'] = model
    config_hash = fingerprint(config)
    client = None
    if needs_llm and not is_fake:
        from openai import OpenAI
        client = OpenAI(timeout=60, max_retries=3)

    def one(row):
        condition = row['condition']
        task = frozen['mission_configs'][row['mission']]['task']
        if condition == 'reference':
            return {**row, 'rewritten_prompt': task, 'rewrite': {
                'provider': 'passthrough', 'model': None, 'config_hash': config_hash,
                'input_preference': '', 'response_id': None, 'semantic_review_required': False}}
        wording = row.get('preference') or ''
        if config.get('use_synonyms') and config.get('synonyms', {}).get(condition):
            choices = config['synonyms'][condition]
            if not isinstance(choices, list) or not all(isinstance(x, str) and x.strip() for x in choices):
                raise ValueError('Synonyms must be a nonempty list of strings')
            wording = random.Random(stable_seed(config.get('seed', 0), row['episode_id'])).choice(choices)
        user_input = {'task': task, 'preference': wording}
        response_id = None
        if is_fake:
            text = task.rstrip('.') + (f', with this preference: {wording}.' if wording else '.')
        else:
            response = client.responses.create(model=model, instructions=config['system_prompt'],
                                               input=json.dumps(user_input), store=False)
            text, response_id = response.output_text, response.id
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Empty LLM response')
        return {**row, 'rewritten_prompt': text.strip(), 'rewrite': {
            'provider': config['provider'], 'model': model, 'config_hash': config_hash,
            'input_preference': wording, 'response_id': response_id, 'semantic_review_required': not is_fake}}

    output.parent.mkdir(parents=True, exist_ok=True)
    with writer_lock(local_root):
        receipt_path = sidecar(output, 'config', 'rewritten')
        receipt = {'source_root': source.root, 'source_manifest': manifest,
                   'source_hash': fingerprint(rows), 'config': config}
        if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
            raise ValueError('Rewrite configuration or input changed; choose a new output filename')
        atomic_json(receipt_path, receipt)
        completed = read_rows(output, repair=True)
        done = {r['episode_id'] for r in completed}
        if not output.exists():
            output.touch()
        # Sidecar makes relative trajectory references resolvable when output is elsewhere.
        atomic_json(sidecar(output, 'source', 'rewritten'), {'dataset_root': source.root, 'mission_config_hash': fingerprint(frozen['mission_configs'])})
        publisher = Publisher(local_root, config.get('hf'))
        publish_files = [str(p.relative_to(local_root)) for p in
                         (output, receipt_path, sidecar(output, 'source', 'rewritten'))]
        failures = []
        with ThreadPoolExecutor(max_workers=int(config.get('concurrency', 8))) as pool:
            pending = {pool.submit(one, row): row for row in rows if row['episode_id'] not in done}
            for future in tqdm(as_completed(pending), total=len(rows), initial=len(done), desc='Rewriting', unit='prompt'):
                try:
                    result = future.result()
                except Exception as exc:
                    failures.append({'episode_id': pending[future]['episode_id'], 'error': type(exc).__name__})
                    atomic_json(sidecar(output, 'errors', 'rewritten'), failures)
                    continue
                append_jsonl(output, result)
                publisher.publish(publish_files)
        publisher.publish(publish_files)
        if client:
            client.close()
        summary = {'written_total': len(read_rows(output)), 'failed_this_run': len(failures),
                   'provider': config['provider'], 'output': str(output)}
        atomic_json(sidecar(output, 'stats', 'rewritten'), summary)
        publisher.publish(publish_files + [str(sidecar(output, 'stats', 'rewritten').relative_to(local_root))])
        if failures:
            raise RuntimeError('Some rewrites failed; rerun to resume missing entries')
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True); p.add_argument('--manifest', default='generation/trajectories.jsonl')
    p.add_argument('--output', help='Default: <run>/language/rewritten.jsonl')
    p.add_argument('--output-root', help='Local run root for remote inputs or separate output runs')
    p.add_argument('--config', default='configs/rewriting.yaml')
    p.add_argument('--env-file', default='.env'); p.add_argument('--fake', action='store_true')
    a = p.parse_args()
    from dotenv import load_dotenv
    load_dotenv(a.env_file, override=False)
    rewrite(a.root, a.manifest, a.output, load_yaml(a.config), a.fake, a.output_root)


if __name__ == '__main__':
    main()
