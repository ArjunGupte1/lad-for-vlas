"""Endpoint medians with other axes fixed at baseline; upstream bucket scoring."""
import math
import statistics
from .storage import fingerprint
from .trajectory_metrics import score
from .grid import row_levels


def calibrate_grid(cfg, rows):
    anchors={}
    for mission,mc in cfg['mission_configs'].items():
        anchors[mission]={}
        baseline={a:c['baseline'] for a,c in mc['axes'].items()}
        for axis,c in mc['axes'].items():
            groups=[]
            for index in (0,len(c['levels'])-1):
                expected={**baseline,axis:index};values={}
                for r in rows:
                    v=r['raw_metrics'].get(c['metric'])
                    if r['mission']==mission and r['success'] and row_levels(r)==expected and v is not None and math.isfinite(v):
                        if r['start_id'] in values:
                            raise ValueError('Duplicate calibration start/condition')
                        values[r['start_id']]=v
                groups.append(values)
            # Pair endpoints by start to avoid different start mixes after failures.
            shared=set(groups[0]) & set(groups[1])
            low,high=[statistics.median(g[s] for s in shared) if shared else None for g in groups]
            valid=bool(shared) and c['orientation']*(high-low)>0
            anchors[mission][axis]={'low_median':low,'high_median':high,'valid':valid,'matched_starts':len(shared),
                'endpoint_counts':[len(g) for g in groups],'reason':'ok' if valid else 'missing, equal, or reversed endpoints'}
    return {'schema_version':3,'mission_config_hash':fingerprint(cfg['mission_configs']),'metric_protocol':'upstream-v1-whole-episode-speed',
        'anchors':anchors,'buckets':[[95,1.0],[70,.75],[40,.25],[0,0.0]],'source_hash':fingerprint(rows)}


def evaluate_grid(result, cfg, calibration, mission, request):
    scores={}
    for item in request.split(','):
        axis,direction=item.split(':')
        direction={'increase':'higher','decrease':'lower'}.get(direction,direction)
        if direction not in ('higher','lower') or axis in scores:
            raise ValueError('Use distinct axis:higher or axis:lower entries')
        c=cfg['mission_configs'][mission]['axes'][axis]; a=calibration['anchors'][mission][axis]
        low,high=a['low_median'],a['high_median']
        ref,target=(low,high) if direction=='higher' else (high,low)
        raw=result['raw_metrics'][c['metric']]
        scores[axis]={'direction':direction,'raw':raw,**score(raw,{'metric':c['metric'],'params':{}},
            {'reference_median':ref,'preference_median':target,'valid':a['valid']})}
    buckets=[v['bucket'] for v in scores.values()]
    joint=min(buckets) if all(v is not None for v in buckets) else None
    result.update(mission=mission,preferences=scores,joint_satisfaction=joint,success_gated_satisfaction=joint if result['success'] else 0.)
    return result
