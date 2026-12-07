from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from perm_pipeline.configuration import generation_config
from perm_pipeline.grid import comparisons,expand,generation_fields,row_levels,row_condition
from perm_pipeline.grid_calibration import calibrate_grid,evaluate_grid
from perm_pipeline.grid_language import rewrite_grid
from perm_pipeline.grid_dpo import export
from perm_pipeline.storage import atomic_json,append_jsonl,read_rows

BASE=Path(__file__).resolve().parents[1]

def config(mode='individual'):
    return generation_config(BASE/'configs/generation.yaml',grid_mode=mode)

def rows(cfg):
    mission,mc=next(iter(cfg['mission_configs'].items()))
    result=[]
    for condition,c in mc['conditions'].items():
        s,a,h=(c['levels'][k] for k in ('speed','acceleration','height'))
        result.append(dict(episode_id=condition,mission=mission,start_id='start_000000',condition=condition,levels=c['levels'],success=True,
            initial_state_verified=True,initial_state_hash='initial',scene_hash='scene',settled_state_hash='settled',
            raw_metrics={'speed':200-s*10,'acceleration':.001+a*.001,'height':.1+h*.1},
            trajectory={'path':condition+'/trajectory.hdf5','group':'/data/demo_0'}))
    return result

def test_grid_counts_and_baseline():
    for mode,count in [('full',64),('individual',10)]:
        cfg=config(mode);mc=next(iter(cfg['mission_configs'].values()))
        assert len(mc['conditions'])==count
        assert len({tuple(c['levels'].values()) for c in mc['conditions'].values()})==count
        assert mc['conditions']['reference']['settings']==[]

def test_pair_reversal_ties_and_matching():
    cfg=config();data=rows(cfg);a,b=deepcopy(data[0]),deepcopy(data[1])
    b['raw_metrics']={'speed':100,'acceleration':.001,'height':.9}
    stats=Counter();pairs=list(comparisons([a,b],cfg,stats))
    assert len(pairs)==14
    for first,second in zip(pairs[::2],pairs[1::2]):
        assert first[3]==second[4] and first[4]==second[3]
        assert all(x['direction']!=y['direction'] for x,y in zip(first[2],second[2]))
    b['raw_metrics']=a['raw_metrics'].copy()
    assert not list(comparisons([a,b],cfg,Counter()))
    b['raw_metrics']['speed']-=1e-10
    assert len(list(comparisons([a,b],cfg,Counter())))==2
    b['scene_hash']='different'
    assert not list(comparisons([a,b],cfg,Counter()))

def test_language_dpo_calibration_end_to_end(tmp_path):
    cfg=config(); data=rows(cfg)
    for row in data:
        condition=row.pop('condition');row.pop('levels')
        row.update(generation_fields(cfg['mission_configs'][row['mission']],condition,row['start_id']))
    atomic_json(tmp_path/'config.json',cfg)
    for row in data: append_jsonl(tmp_path/'generation/trajectories.jsonl',row)
    language={'max_prompts_per_request':2,'concurrency':4,'seed':1,'system_prompt':'rewrite','hf':{}}
    rewrite_grid(tmp_path,'generation/trajectories.jsonl',None,language,True)
    before=(tmp_path/'language/rewritten.jsonl').read_bytes()
    rewrite_grid(tmp_path,'generation/trajectories.jsonl',None,language,True)
    assert (tmp_path/'language/rewritten.jsonl').read_bytes()==before
    catalog=read_rows(tmp_path/'language/rewritten.jsonl')
    counts=Counter(r['request_id'] for r in catalog)
    assert max(counts.values())<=2
    assert all('raw_metrics' not in r and 'trajectory' not in r for r in catalog)
    stats=export(tmp_path);pairs=read_rows(tmp_path/'dpo/pairs.jsonl')
    assert stats['total']['records']==len(pairs)>0
    assert all('raw_metrics' not in r and 'preferences' in r for r in pairs)
    anchors=calibrate_grid(cfg,data);mission=data[0]['mission']
    assert all(a['valid'] for a in anchors['anchors'][mission].values())
    result=evaluate_grid({'success':True,'raw_metrics':{'speed':170,'acceleration':.001,'height':.4}},cfg,anchors,mission,'speed:increase,acceleration:decrease,height:increase')
    assert result['joint_satisfaction']==1
    result=evaluate_grid({'success':False,'raw_metrics':{'speed':170,'acceleration':.001,'height':.4}},cfg,anchors,mission,'speed:decrease')
    assert result['success_gated_satisfaction']==0


def test_fixed_speed_adapter():
    from types import SimpleNamespace
    from perm_pipeline.grid import allow_fixed_speeds
    module=SimpleNamespace(ALLOWED_SPEED_SCALES=[1,1.5,2])
    setting={'metric':'speed','params':{'min_speed':4/3,'max_speed':4/3}}
    allow_fixed_speeds(module,[setting]);allow_fixed_speeds(module,[setting])
    assert module.ALLOWED_SPEED_SCALES==[1,1.5,2,4/3]


def test_endpoint_failure_and_reversed_order():
    cfg=config();data=rows(cfg);mission=data[0]['mission']
    # The high-speed endpoint fails; other axis anchors remain usable.
    bad=deepcopy(data)
    endpoint=next(r for r in bad if r['levels']['speed']==3)
    endpoint['success']=False
    anchors=calibrate_grid(cfg,bad)['anchors'][mission]
    assert not anchors['speed']['valid']
    assert anchors['height']['valid'] and anchors['acceleration']['valid']
    bad=deepcopy(data)
    endpoint=next(r for r in bad if r['levels']['speed']==3)
    endpoint['raw_metrics']['speed']=300
    assert not calibrate_grid(cfg,bad)['anchors'][mission]['speed']['valid']
    counts=Counter();list(comparisons(bad,cfg,counts))
    assert counts['level_order_reversals/speed']>0


def test_ramp_adapter_uses_each_configured_level():
    from types import SimpleNamespace
    from perm_pipeline.grid import configure_worker
    def ramp(actions, last_action=None, accel_m=.0012):
        return accel_m
    for limit in (.0012,.0024,.0036):
        module=SimpleNamespace(ALLOWED_SPEED_SCALES=[1,2],ramp_limit_actions=ramp,ACC_USE_RAMP=True)
        configure_worker(module,[{'metric':'acceleration','params':{'max_acc':limit}}])
        assert module.ramp_limit_actions([])==limit


def test_generation_dictionary_and_statistics():
    import pytest
    from perm_pipeline.generate import statistics
    cfg=config();mission,mc=next(iter(cfg['mission_configs'].items()))
    data=rows(cfg)
    for row in data:
        condition=row.pop('condition');expected=row.pop('levels')
        row.update(generation_fields(mc,condition,row['start_id']))
        assert row_levels(row)==expected
        assert row_condition(row)==condition
        assert row['schema_version']==5
        assert row['canonical_prompt']==mc['task']
        assert row['reference_episode']==(f"{mission}/{row['start_id']}/reference" if condition!='reference' else None)
        assert not {'levels','condition','axis','preference','preference_value'} & row.keys()
    result=statistics(cfg,data,[])
    assert result['complete_starts']==1 and result['saved_trajectories']==10
    assert row_levels({'axis':['speed','height'],'preference':[1,2]})=={'speed':1,'height':2}
    old={'levels':{'speed':1}}
    assert row_levels(old)=={'speed':1}
    for bad in ({'preference_dict':{'speed':-1}},
                {'preference_dict':{'speed':True}},
                {'preference_dict':[]},
                {'axis':['speed'],'preference':[]},
                {'axis':['speed','speed'],'preference':[0,1]},
                {'axis':['speed'],'preference':[-1]}):
        with pytest.raises(ValueError):row_levels(bad)
