"""Matched-start preference/reference comparisons; report reference-wins explicitly."""
import argparse
from collections import Counter, defaultdict
import math
from .storage import Dataset, atomic_json, append_jsonl, fingerprint, output_path, sidecar
from .configuration import split_for


def convert(rows, config, tolerance=1e-8, all_pairs=False, canonical=False):
    index, counts, by_preference = {}, Counter(), {}
    groups = defaultdict(list)
    for row in rows:
        if not canonical and row['condition'] != 'reference' and not (row.get('rewritten_prompt') or '').strip():
            raise ValueError('Missing rewritten_prompt; run rewriting first or use --canonical')
        key = row['mission'], row['start_id'], row['condition']
        if key in index:
            raise ValueError(f'Duplicate accepted episode: {key}')
        index[key] = row
        groups[(row['mission'], row['start_id'])].append(row)
    pairs = []
    candidates = []
    for row in rows:
        if row['condition'] == 'reference':
            continue
        if all_pairs:
            candidates.extend((row, other) for other in groups[(row['mission'], row['start_id'])]
                              if other['condition'] != row['condition'])
        else:
            candidates.append((row, index.get((row['mission'], row['start_id'], 'reference'))))
    for row, ref in candidates:
        counts['candidates'] += 1
        key = f"{row['mission']}/{row['condition']}"
        pc = by_preference.setdefault(key, Counter())
        pc['candidates'] += 1
        reason = None
        if ref is None:
            reason = 'missing_reference'
        elif not row['success'] or not ref['success']:
            reason = 'task_failure'
        elif not row.get('initial_state_verified') or not ref.get('initial_state_verified') or any(
                not row.get(k) or row[k] != ref.get(k) for k in ('initial_state_hash', 'scene_hash', 'settled_state_hash')):
            reason = 'unmatched_initial_state'
        pref = config['mission_configs'][row['mission']]['preferences'][row['condition']]
        v = row.get('raw_metrics', {}).get(pref['metric'])
        r = ref.get('raw_metrics', {}).get(pref['metric']) if ref else None
        metric_valid = v is not None and r is not None and math.isfinite(v) and math.isfinite(r)
        if reason is None and not metric_valid:
            reason = 'missing_metric'
        delta = pref['direction'] * (v - r) if metric_valid else None
        if reason is None and abs(delta) <= tolerance:
            reason = 'tie'
        if reason:
            counts[reason] += 1; pc[reason] += 1
            continue
        flipped = delta < 0
        reference_flipped = flipped and ref['condition'] == 'reference'
        winner, loser = (ref, row) if flipped else (row, ref)
        for counter in (counts, pc):
            counter['valid_pairs'] += 1
            counter['flipped_expected_winner'] += int(flipped)
            counter['flipped_reference_better'] += int(reference_flipped)
            counter['flipped_other_preference_better'] += int(flipped and not reference_flipped)
        pairs.append({'pair_id': fingerprint([row['episode_id'], ref['episode_id']])[:24],
                      'mission': row['mission'], 'start_id': row['start_id'],
                      'preference': pref['preference'], 'condition': row['condition'], 'axis': pref['axis'],
                      'prompt': row['canonical_prompt'] if canonical else row['rewritten_prompt'],
                      'chosen': winner['trajectory'], 'rejected': loser['trajectory'],
                      'chosen_episode': winner['episode_id'], 'rejected_episode': loser['episode_id'],
                      'raw_preference': v, 'raw_reference': r if ref['condition'] == 'reference' else None,
                      'raw_opponent': r, 'opponent_condition': ref['condition'],
                      'reference_better': bool(ref['condition'] == 'reference' and delta is not None and delta < -tolerance),
                      'label_source': 'raw_metric',
                      'expected_winner_episode': row['episode_id'],
                      'flipped_expected_winner': flipped,
                      'split': split_for(row['mission'] + ':' + row['start_id'], config['seed'], [.8, .1, .1])})
    for name in ('flipped_expected_winner', 'flipped_reference_better', 'flipped_other_preference_better'):
        counts.setdefault(name, 0)
    counts.setdefault('valid_pairs', 0)
    return pairs, {'mode': 'all' if all_pairs else 'reference', 'total': dict(counts), 'by_preference': {k: dict(v) for k, v in by_preference.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--manifest', help='Default: language/rewritten.jsonl (generation/trajectories.jsonl with --canonical)')
    p.add_argument('--filter-ties', '--filter_ties', action='store_true',
                   help='Exclude overall label 0.5 from DPO output; stats still count ties')
    p.add_argument('--canonical', action='store_true', help='Use canonical prompts instead of rewritten prompts')
    p.add_argument('--output', help='Default: <run>/dpo/pairs.jsonl')
    p.add_argument('--thresholds', help='Frozen percentile tie thresholds JSON')
    p.add_argument('--percentile-gap', type=float, default=10)
    p.add_argument('--tie-tolerance', type=float, default=1e-8)
    p.add_argument('--all', dest='all_pairs', action='store_true',
                   help='All matched-start comparisons under each preference prompt; raw metrics choose winners')
    a = p.parse_args()
    if a.tie_tolerance < 0:
        p.error('Tie tolerance must be nonnegative')
    if any('axes' in m for m in Dataset(a.root).json('config.json')['mission_configs'].values()):
        from .grid_dpo import export
        export(a.root, a.manifest, a.output, a.canonical, a.thresholds, a.percentile_gap, filter_ties=a.filter_ties)
        return
    a.manifest = a.manifest or ('generation/trajectories.jsonl' if a.canonical else 'language/rewritten.jsonl')
    ds = Dataset(a.root)
    pairs, stats = convert(ds.rows(a.manifest), ds.json('config.json'), a.tie_tolerance, all_pairs=a.all_pairs, canonical=a.canonical)
    out = output_path(a.root, a.output, 'dpo/pairs.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.jsonl.tmp')
    tmp.write_text('')
    for row in pairs:
        append_jsonl(tmp, row)
    tmp.replace(out)
    stats['dataset_root'] = ds.root
    stats['manifest'] = a.manifest
    stats['prompt_source'] = 'canonical' if a.canonical else 'rewritten'
    atomic_json(sidecar(out, 'stats', 'pairs'), stats)


if __name__ == '__main__':
    main()
