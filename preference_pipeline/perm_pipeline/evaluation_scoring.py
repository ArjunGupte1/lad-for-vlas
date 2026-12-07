"""Offline conditional or single-axis expert calibration; never calls a policy."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import numpy as np
from .configuration import split_for, load_yaml
from .grid import row_levels
from .storage import Dataset, atomic_json, fingerprint, writer_lock


DEFAULT_SCORING = dict(split='train', reference='opposite_axis', within_start='median',
    anchor_mode='conditional',
    target_percentile=50, reference_percentile=50, min_starts=2, match_starts=False,
    thresholds=[25,50,75,95], scores=[0,.25,.5,1])
DEFAULT_CONFLICTS = [dict(speed='higher',acceleration='lower'),dict(speed='lower',acceleration='higher'),
                     dict(speed='higher',height='higher'),dict(speed='lower',height='lower')]


def report_group(row, conflicts):
    """Classify a request by axis count and the configured direction conflicts."""
    if len(row['preferences'])==1: return 'single'
    values={p['axis']:p['direction'] for p in row['preferences']}
    conflict=any(all(values.get(a)==d for a,d in rule.items()) for rule in conflicts)
    return 'multi_conflicting' if conflict else 'multi_nonconflicting'


def calibrate(config, training, cases, settings=None):
    """Expert anchors from conditional grid cells or isolated baseline-axis sweeps."""
    settings = {**DEFAULT_SCORING, **(settings or {})}
    if settings.pop('method','opposite_endpoints')!='opposite_endpoints':
        raise ValueError('Percentile-rank scoring was removed; use median anchors and --continuous-scoring')
    settings.pop('continuous_scoring',None)
    split=settings['split']; scores=settings['scores']; cuts=settings['thresholds']
    if split not in ('train','all') or settings['reference'] not in ('opposite_axis','baseline_axis'):
        raise ValueError('Unsupported split/reference rule')
    if settings['anchor_mode'] not in ('conditional','single_axis'):
        raise ValueError('anchor_mode must be conditional or single_axis')
    if settings['anchor_mode']=='single_axis' and (settings['reference']!='opposite_axis'
            or settings['target_percentile']!=settings['reference_percentile']):
        raise ValueError('single_axis requires opposite_axis and equal endpoint percentiles')
    if (not scores or len(scores)!=len(cuts) or list(cuts)!=sorted(set(cuts))
            or any(not math.isfinite(p) or not 0<p<100 for p in cuts)
            or list(scores)!=sorted(scores) or any(not math.isfinite(v) or not 0<=v<=1 for v in scores)):
        raise ValueError('Invalid satisfaction thresholds/scores')
    if settings['min_starts']<2 or any(not 0<=settings[k]<=100 for k in ('target_percentile','reference_percentile')):
        raise ValueError('Need >=2 starts and percentiles in [0,100]')
    if settings['within_start'] not in ('median','mean'):
        raise ValueError('within_start must be median or mean')
    reducer=statistics.median if settings['within_start']=='median' else statistics.fmean
    seen=set(); eligible=defaultdict(list)
    for row in training:
        if row['episode_id'] in seen: raise ValueError('Duplicate training episode')
        seen.add(row['episode_id'])
        membership=row.get('split') or split_for(row['mission']+':'+row['start_id'],config['seed'],[.8,.1,.1])
        if row['success'] and (split=='all' or membership==split):
            eligible[row['mission']].append(row)
    def pool(rows, levels, metric):
        by_start=defaultdict(list)
        for row in rows:
            value=row['raw_metrics'].get(metric)
            if all(row_levels(row).get(a)==v for a,v in levels.items()) and value is not None and math.isfinite(value):
                by_start[row['start_id']].append(value)
        return {s:reducer(v) for s,v in by_start.items()}
    anchors={}
    for key,case in {r['request_id']:r for r in cases}.items():
        definitions=config['mission_configs'][case['mission']]['axes']
        endpoints={p['axis']:len(definitions[p['axis']]['levels'])-1 if p['direction']=='higher' else 0
                   for p in case['preferences']}
        axis_bins={}
        for pref in case['preferences']:
            axis=pref['axis']; spec=definitions[axis]
            sign=spec['orientation']*(1 if pref['direction']=='higher' else -1)
            target_levels=({a:s['baseline'] for a,s in definitions.items()}
                           if settings['anchor_mode']=='single_axis' else dict(endpoints))
            target_levels[axis]=endpoints[axis]
            reference=dict(target_levels)
            reference[axis]=(len(spec['levels'])-1-endpoints[axis] if settings['reference']=='opposite_axis' else spec['baseline'])
            target_pool=pool(eligible[case['mission']],target_levels,spec['metric'])
            ref_pool=pool(eligible[case['mission']],reference,spec['metric'])
            shared=sorted(set(target_pool)&set(ref_pool))
            target_ids=shared if settings['match_starts'] else sorted(target_pool)
            reference_ids=shared if settings['match_starts'] else sorted(ref_pool)
            target=float(np.percentile([target_pool[s] for s in target_ids],settings['target_percentile'])) if target_ids else None
            base=float(np.percentile([ref_pool[s] for s in reference_ids],settings['reference_percentile'])) if reference_ids else None
            enough=min(len(target_ids),len(reference_ids))>=settings['min_starts']
            valid=enough and sign*(target-base)>1e-9
            axis_bins[axis]=dict(metric=spec['metric'],direction=pref['direction'],quality_sign=sign,
                target_levels=target_levels,reference_levels=reference,target_anchor=target,reference_anchor=base,
                target_starts=len(target_pool),reference_starts=len(ref_pool),matched_starts=shared,
                used_target_starts=target_ids,used_reference_starts=reference_ids,
                valid=valid,reason='ok' if valid else ('insufficient calibration starts' if not enough else 'equal or reversed anchors'))
        anchors[key]=dict(mission=case['mission'],preferences=case['preferences'],target_levels=endpoints,axes=axis_bins)
    protocols={r['metric_protocol'] for rows in eligible.values() for r in rows if r.get('metric_protocol')}
    if len(protocols)!=1: raise ValueError('Training must use one declared metric protocol')
    return dict(schema_version=3,method='opposite_endpoints',settings=settings,
        mission_configs={m:config['mission_configs'][m] for m in {r['mission'] for r in cases}},
        source_hash=fingerprint(training),metric_protocol=protocols.pop(),requests=anchors)


def score_row(row, calibration, continuous_scoring=False):
    """Score one rollout against its request's expert anchors.

    Aggregate over the requested axes using either score buckets or continuous
    satisfaction percentages. Task failure gives zero success-gated credit.
    """
    if calibration.get('schema_version')!=3 or calibration['method']!='opposite_endpoints':
        raise ValueError('Rebuild calibration with the current median-anchor command')
    if row['metric_protocol']!=calibration['metric_protocol']:
        raise ValueError('Metric protocol differs from calibration')
    anchor=calibration['requests'][row['request_id']]
    if anchor['mission']!=row['mission'] or sorted(anchor['preferences'],key=lambda x:x['axis'])!=sorted(row['preferences'],key=lambda x:x['axis']):
        raise ValueError('Request/calibration mismatch')
    per_axis={}
    for axis,spec in anchor['axes'].items():
        value=row['raw_metrics'].get(spec['metric']); bucket=None; satisfaction=None
        if value is not None and math.isfinite(value) and spec['valid']:
            from .trajectory_metrics import metric_class
            metric=metric_class(spec['metric'])()
            metric.naive_anchor=spec['reference_anchor']; metric.pref_anchor=spec['target_anchor']
            satisfaction=metric.satisfaction(value)
            if satisfaction is not None:
                # Thresholds are lower bounds for the four scores; clamp below the first.
                cuts=calibration['settings']['thresholds']
                nearest=min(cuts,key=lambda cut:abs(cut-satisfaction))
                # Anchor arithmetic can turn an exact 95% into 94.99999999999997.
                bucket_value=nearest if math.isclose(satisfaction,nearest,rel_tol=0,abs_tol=1e-9) else satisfaction
                index=max(0,int(np.searchsorted(cuts,bucket_value,side='right'))-1)
                bucket=calibration['settings']['scores'][index]
        per_axis[axis]=dict(direction=spec['direction'],raw=value,satisfaction=satisfaction,
                            continuous_score=None if satisfaction is None else satisfaction/100,
                            bucket=bucket,calibration_valid=spec['valid'])
    buckets=[v['satisfaction' if continuous_scoring else 'bucket'] for v in per_axis.values()]
    valid=all(v is not None for v in buckets) and bool(buckets)
    aggregate={name:fn(buckets) if valid else None for name,fn in
               [('mean',statistics.fmean),('min',min),('max',max)]}
    gated={name:value if row['success'] else 0. for name,value in aggregate.items()}
    return {**row,'scoring_mode':'continuous' if continuous_scoring else 'bucketed',
            'anchor_mode':calibration['settings'].get('anchor_mode','conditional'),
            'preference_score_range':[0,100] if continuous_scoring else [0,1],
            'axis_satisfaction':per_axis,'preference_satisfaction':aggregate,
            'success_gated_satisfaction':gated}


def summarize(rows, expected, conflicts=None, continuous_scoring=False):
    """Summarize observed rollouts by request, axis count, and conflict group.

    Report success-gated preference scores across observed episodes and
    preference scores among successful episodes. List missing case IDs separately.
    """
    mode="continuous" if continuous_scoring else "bucketed"
    if any(r.get("scoring_mode","bucketed")!=mode for r in rows):
        raise ValueError("Mixed or mismatched scoring modes")
    conflicts=DEFAULT_CONFLICTS if conflicts is None else conflicts
    ids=[r['eval_id'] for r in rows]
    if len(set(ids))!=len(ids):
        raise ValueError('Duplicate evaluation results')
    if not set(ids)<={r['eval_id'] for r in expected}:
        raise ValueError('Unknown evaluation case')
    groups={'overall':rows}
    for category in sorted({report_group(r,conflicts) for r in expected}):
        groups[category]=[r for r in rows if report_group(r,conflicts)==category]
    for count in sorted({len(r['preferences']) for r in expected}):
        groups[f'axes/{count}']=[r for r in rows if len(r['preferences'])==count]
    for key in sorted({r['request_id'] for r in expected}):
        groups['request/'+key]=[r for r in rows if r['request_id']==key]
    def mean(values):
        return statistics.fmean(values) if values and all(v is not None for v in values) else None
    result={}
    for group,records in groups.items():
        successes=[r for r in records if r['success']]
        result[group]=dict(completed=len(records),successes=len(successes),
            task_completion=mean([int(r['success']) for r in records]),
            preference_completion={key:mean([r['success_gated_satisfaction'][key] for r in records]) for key in ('mean','min','max')},
            preference_given_success={key:mean([r['preference_satisfaction'][key] for r in successes]) for key in ('mean','min','max')},
            missing_success_metrics=sum(any(v['bucket'] is None for v in r['axis_satisfaction'].values()) for r in successes))
    return dict(scoring_mode=mode,preference_score_range=[0,100] if continuous_scoring else [0,1],
                expected=len(expected),completed=len(rows),missing=sorted({r['eval_id'] for r in expected}-set(ids)),groups=result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('calibrate'); c.add_argument('--train-root',required=True)
    c.add_argument('--root',required=True); c.add_argument('--output',required=True)
    c.add_argument('--split',choices=['train','all'])
    c.add_argument('--anchor-mode',choices=['conditional','single_axis'],
                   help='conditional: joint request anchors; single_axis: hold other expert axes at baseline')
    c.add_argument('--config',default='configs/evaluation_scoring.yaml')
    s=sub.add_parser('score'); s.add_argument('--root',required=True)
    s.add_argument('--rollouts',required=True); s.add_argument('--calibration',required=True)
    s.add_argument('--config',default='configs/evaluation_scoring.yaml',help='Reporting groups can change without inference')
    s.add_argument('--continuous-scoring',action=argparse.BooleanOptionalAction,default=None,
                   help='Report continuous preference scores 0-100 instead of buckets (default off)')
    s.add_argument('--output',required=True); s.add_argument('--recompute-metrics',action='store_true')
    a=p.parse_args(); dataset=Dataset(a.root); cases=dataset.rows('manifest.jsonl')
    if a.command=='calibrate':
        source=Dataset(a.train_root); config=source.json('config.json')
        for mission,mc in dataset.json('config.json')['mission_configs'].items():
            if mc!=config['mission_configs'][mission]:
                raise ValueError('Training/eval mission config mismatch')
        settings=load_yaml(a.config)
        if a.split: settings['split']=a.split
        if a.anchor_mode: settings['anchor_mode']=a.anchor_mode
        result=calibrate(config,source.rows(),cases,settings)
        result['source_root']=source.root
        atomic_json(a.output,result)
    else:
        calibration=json.loads(Path(a.calibration).read_text())
        if calibration['mission_configs'] != dataset.json('config.json')['mission_configs']:
            raise ValueError('Calibration/evaluation mission configurations differ')
        source=Dataset(a.rollouts); receipt=source.json('config.json')
        if receipt['eval_hash']!=fingerprint(cases):
            raise ValueError('Rollouts were produced for a different eval manifest')
        if ('eval_config_hash' in receipt
                and receipt['eval_config_hash'] != fingerprint(dataset.json('config.json'))):
            raise ValueError('Rollouts were produced for a different eval configuration')
        rows=source.rows('raw.jsonl'); expected={r['eval_id']:r for r in cases}
        for row in rows:
            if row['eval_id'] not in expected or any(row[k]!=v for k,v in expected[row['eval_id']].items()):
                raise ValueError('Result does not match its frozen evaluation case')
        if a.recompute_metrics:
            from .trajectory_metrics import raw_metrics
            rows=[{**r,**raw_metrics(source.file(r['trajectory']['path']),r['trajectory']['group'])} for r in rows]
        reporting=load_yaml(a.config)
        continuous=reporting.get('continuous_scoring',False) if a.continuous_scoring is None else a.continuous_scoring
        if type(continuous) is not bool: raise ValueError('continuous_scoring must be a boolean')
        reporting['continuous_scoring']=continuous
        reporting['anchor_mode']=calibration['settings'].get('anchor_mode','conditional')
        scored=[score_row(r,calibration,continuous) for r in rows]
        stats=summarize(scored,cases,reporting.get('conflicts',DEFAULT_CONFLICTS),continuous)
        stats['anchor_mode']=reporting['anchor_mode']
        out=Path(a.output).resolve()
        if out in (Path(a.rollouts).resolve(), Path(a.root).resolve()):
            raise ValueError('Use a separate scoring directory')
        with writer_lock(out):
            tmp=out/'scored.tmp'
            with tmp.open('w') as f:
                for row in scored: f.write(json.dumps(row,allow_nan=False)+'\n')
            tmp.replace(out/'scored.jsonl')
            atomic_json(out/'calibration.json',calibration)
            atomic_json(out/'stats.json',stats)
            atomic_json(out/'config.json',dict(rollouts=source.root,raw_hash=fingerprint(rows),
                         calibration_hash=fingerprint(calibration),policy=receipt['server'],reporting=reporting))


if __name__=='__main__':
    main()
