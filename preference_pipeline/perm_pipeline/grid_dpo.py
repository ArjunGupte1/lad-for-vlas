"""Compact unified DPO and fixed-orientation FPL exports."""
from collections import Counter, defaultdict
from array import array
import json
import math
import os
import random
import numpy as np
from .grid import request_key
from .pairwise import metric_pairs, requests, resolve_thresholds, synonyms
from .configuration import stable_seed, split_for
from .storage import Dataset, atomic_json, fingerprint, output_path, writer_lock



def trajectory_reference(row, axes, definitions):
    """Keep original metric units and include only the requested axis names."""
    metrics = {}
    for axis in axes:
        value = row['raw_metrics'].get(definitions[axis]['metric'])
        metrics[axis] = value if value is not None and math.isfinite(value) else None
    return {'episode_id': row['episode_id'], **row['trajectory'], 'raw_metrics': metrics}


def export(root, manifest=None, output=None, canonical=False, thresholds_path=None,
           percentile_gap=10, fpl=False, filter_ties=False):
    if fpl and filter_ties:
        raise ValueError("filter_ties applies only to DPO")
    ds=Dataset(root);cfg=ds.json('config.json');rows=ds.rows('generation/trajectories.jsonl')
    thresholds=resolve_thresholds(ds,rows,cfg,thresholds_path,percentile_gap)
    catalog=defaultdict(list)
    if not fpl and not canonical:
        for r in ds.rows(manifest or 'language/rewritten.jsonl'):
            catalog[r['request_id']].append(r)
    stage='fpl' if fpl else 'dpo'
    out=output_path(root,output,f'{stage}/pairs.jsonl');out.parent.mkdir(parents=True,exist_ok=True)
    stats=Counter();by_request={};distributions=defaultdict(lambda:array('d'))
    def record_gaps(mission, group, gaps, axes):
        for axis in axes:
            distributions[(mission,group,axis)].append(gaps[axis])
    with writer_lock(out.parent):
        with out.with_suffix('.jsonl.tmp').open('w') as wins:
            for mission,start,a,b,labels,gaps in metric_pairs(rows,cfg,thresholds,stats):
                base={'mission':mission,'start_id':start,
                      'split':split_for(mission+':'+start,cfg['seed'],[.8,.1,.1])}
                definitions=cfg['mission_configs'][mission]['axes']
                if fpl:
                    row={**base,'pair_id':fingerprint([a['episode_id'],b['episode_id']])[:24],
                         'axis_labels':labels,
                         'trajectory_a':trajectory_reference(a,definitions,definitions),
                         'trajectory_b':trajectory_reference(b,definitions,definitions)}
                    wins.write(json.dumps(row)+'\n')
                    stats['records']+=1
                    for axis,label in labels.items():
                        group='ties' if label==.5 else 'wins'
                        stats['axis_'+group]+=1
                        record_gaps(mission,group,gaps,[axis])
                    continue
                groups_seen=set()
                for prefs,label,axis_labels in requests(labels):
                    key=request_key(mission,prefs,cfg['mission_configs'][mission]['task'])
                    pair_id=fingerprint([a['episode_id'],b['episode_id'],key])[:24]
                    group='ties' if label==.5 else 'wins'
                    stats[group]+=1;groups_seen.add(group)
                    request_stats=by_request.setdefault(key,{'preferences':prefs,'wins':0,'ties':0})
                    request_stats[group]+=1
                    stats[f'{group}/{len(prefs)}_axes']+=1
                    if label!=.5 and .5 in axis_labels.values(): stats['wins_with_tied_axes']+=1
                    record_gaps(mission,group,gaps,axis_labels)
                    if filter_ties and label==.5:
                        stats['filtered_ties']+=1
                        continue
                    if canonical:
                        mc=cfg['mission_configs'][mission]
                        prompt=mc['task']+' '+ '; '.join(synonyms(mc['axes'][x['axis']],x['direction'])[0] for x in prefs)+'.'
                        prompt_id=key
                    else:
                        pool=sorted(catalog.get(key,[]),key=lambda x:x['prompt_id'])
                        if not pool:
                            raise ValueError(f'Missing language request {prefs}; rewrite with matching thresholds first')
                        chosen=random.Random(stable_seed(cfg['seed'],pair_id)).choice(pool)
                        prompt,prompt_id=chosen.get('Nprompt',chosen.get('prompt')),chosen['prompt_id']
                    row={**base,'pair_id':pair_id,'preferences':prefs,'prompt_id':prompt_id,
                         'Nprompt':prompt,'label':label,'axis_labels':axis_labels,
                         'trajectory_a':trajectory_reference(a,axis_labels,definitions),
                         'trajectory_b':trajectory_reference(b,axis_labels,definitions)}
                    wins.write(json.dumps(row)+'\n')
                    stats['records']+=1
                for group in groups_seen: stats['unique_pairs_with_'+group]+=1
            wins.flush();os.fsync(wins.fileno())
        out.with_suffix('.jsonl.tmp').replace(out)
        if not fpl:
            # Remove the obsolete companion only after the replacement succeeds.
            out.with_name('ties.jsonl' if out.name=='pairs.jsonl' else out.stem+'.ties.jsonl').unlink(missing_ok=True)
        gap_stats={}
        for (mission,group,axis),values in distributions.items():
            limit=thresholds['thresholds'][mission][axis]['threshold']
            percentiles=dict(zip(('p10','p16','median','p84','p90'),map(float,np.percentile(values,[10,16,50,84,90]))))
            gap_stats.setdefault(mission,{}).setdefault(group,{})[axis]={
                'count':len(values),'raw':percentiles,
                'threshold_units':{k:v/limit for k,v in percentiles.items()} if limit else None}
        for key in (('records','axis_wins','axis_ties') if fpl else ('records','wins','ties','filtered_ties','wins_with_tied_axes','unique_pairs_with_wins','unique_pairs_with_ties')):
            stats.setdefault(key,0)
        result={'schema_version':4,'dataset_root':ds.root,'total':dict(stats),'by_request':dict(by_request),
                'gap_distributions':gap_stats,'gap_weighting':'one observation per emitted request-axis (FPL: pair-axis)',
                'prompt_manifest':None if fpl or canonical else (manifest or 'language/rewritten.jsonl'),
                'label_convention':'1=A wins; 0=B wins; 0.5=tie',
                'filter_ties':filter_ties if not fpl else None,
                'count_scope':'wins/ties count all candidates; records counts written rows',
                'fpl_orientation':{m:{a:s['orientation'] for a,s in mc['axes'].items()} for m,mc in cfg['mission_configs'].items()} if fpl else None}
        atomic_json(out.with_name('stats.json' if out.name=='pairs.jsonl' else out.stem+'.stats.json'),result)
        atomic_json(out.with_name('thresholds.json' if out.name=='pairs.jsonl' else out.stem+'.thresholds.json'),thresholds)
        return result
