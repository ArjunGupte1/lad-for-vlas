from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
from perm_pipeline.pairwise import fit_thresholds, metric_pairs, requests, resolve_thresholds
from perm_pipeline.storage import atomic_json, append_jsonl, read_rows, Dataset
from perm_pipeline.grid_dpo import export
from perm_pipeline.grid_language import rewrite_grid


def fixture():
    axes={a:{'metric':a,'orientation':sign,'synonyms':{'higher':['higher '+a],'lower':['lower '+a]}}
          for a,sign in [('speed',-1),('acceleration',1),('height',1)]}
    cfg={'seed':5,'mission_configs':{'m':{'task':'Move the object.','axes':axes}}}
    rows=[]
    for i,values in enumerate(([100,20,30],[105,10,40])):
        rows.append({'mission':'m','start_id':'s','episode_id':str(i),'success':True,
            'initial_state_verified':True,'initial_state_hash':'i','scene_hash':'scene','settled_state_hash':'s',
            'raw_metrics':dict(zip(axes,values)), 'trajectory':{'path':str(i)+'.hdf5','group':'/data/demo_0'}})
    thresholds=fit_thresholds(rows,cfg)
    for a,t in [('speed',5),('acceleration',5),('height',20)]:thresholds['thresholds']['m'][a]['threshold']=t
    return cfg,rows,thresholds


def test_threshold_formula_and_zero_spread():
    cfg,rows,_=fixture()
    many=[]
    for i in range(101):
        r=deepcopy(rows[0]);r['episode_id']=str(i);r['raw_metrics']={'speed':i,'acceleration':7,'height':i};many.append(r)
    result=fit_thresholds(many,cfg)
    assert result['thresholds']['m']['speed']['threshold']==10
    assert result['thresholds']['m']['acceleration']['threshold']==0
    assert result['thresholds']['m']['acceleration']['zero_spread']


def test_boundary_weak_dominance_both_orientations():
    cfg,rows,t=fixture()
    pair=list(metric_pairs(rows,cfg,t,Counter()))[0]
    labels=pair[4]
    assert labels=={'speed':.5,'acceleration':1,'height':.5}
    out=list(requests(labels));assert len(out)==26
    triple=[r for r in out if len(r[0])==3]
    assert len(triple)==8 and {r[1] for r in triple}=={0,1}
    for prefs,label,per_axis in out:
        strict={v for v in per_axis.values() if v!=.5}
        assert strict==({label} if label!=.5 else set())
        assert all(x['direction'] in ('higher','lower') for x in prefs)
    assert len(list(requests({'speed':.5,'height':.5,'acceleration':.5})))==26
    strict=list(requests({'speed':1,'height':0,'acceleration':1}))
    assert len(strict)==14
    assert len({json.dumps(prefs,sort_keys=True) for prefs,_,_ in strict})==14


def test_exports_and_frozen_thresholds(tmp_path):
    cfg,rows,t=fixture();atomic_json(tmp_path/'config.json',cfg)
    for row in rows:append_jsonl(tmp_path/'generation/trajectories.jsonl',row)
    atomic_json(tmp_path/'calibration/tie_thresholds.json',t)
    assert resolve_thresholds(Dataset(tmp_path),[],cfg)==t
    export(tmp_path,canonical=True)
    combined=read_rows(tmp_path/'dpo/pairs.jsonl')
    wins=[r for r in combined if r['label']!=.5];ties=[r for r in combined if r['label']==.5]
    assert not (tmp_path/'dpo/ties.jsonl').exists()
    assert len(wins)==18 and len(ties)==8
    assert all(r['label'] in (0,1) and 'Nprompt' in r for r in wins)
    assert all(r['label']==.5 and set(r['axis_labels'].values())=={.5} for r in ties)
    (tmp_path/'dpo/ties.jsonl').write_text('obsolete')
    stats=export(tmp_path,canonical=True,filter_ties=True)
    assert stats['total']['ties']==8 and stats['total']['filtered_ties']==8
    assert stats['total']['records']==18
    assert all(r['label']!=.5 for r in read_rows(tmp_path/'dpo/pairs.jsonl'))
    assert not (tmp_path/'dpo/ties.jsonl').exists()
    export(tmp_path,fpl=True)
    fpl=read_rows(tmp_path/'fpl/pairs.jsonl')
    assert len(fpl)==1 and fpl[0]['axis_labels']=={'speed':.5,'acceleration':1,'height':.5}
    assert 'Nprompt' not in fpl[0] and 'preferences' not in fpl[0]
    assert not (tmp_path/'fpl/ties.jsonl').exists()


def test_wording_only_llm_payload(tmp_path,monkeypatch):
    import openai
    cfg,rows,t=fixture();atomic_json(tmp_path/'config.json',cfg)
    for row in rows:append_jsonl(tmp_path/'generation/trajectories.jsonl',row)
    atomic_json(tmp_path/'calibration/tie_thresholds.json',t)
    payloads=[]
    class Client:
        def __init__(self,**kwargs):self.responses=self
        def create(self,**kwargs):
            payload=json.loads(kwargs['input']);payloads.append(payload)
            return SimpleNamespace(output_text='Move it: '+' and '.join(payload['preferences']))
        def close(self):pass
    monkeypatch.setattr(openai,'OpenAI',Client)
    monkeypatch.setenv('OPENAI_API_KEY','mock-not-a-real-key')
    rewrite_grid(tmp_path,'generation/trajectories.jsonl',None,
                 {'model':'mock','system_prompt':'Rewrite.','max_prompts_per_request':1,'concurrency':1})
    assert len(payloads)==26
    assert all(set(x)=={'task','preferences'} and all(isinstance(v,str) for v in x['preferences']) for x in payloads)
    catalog=read_rows(tmp_path/'language/rewritten.jsonl')
    assert len(catalog)==27 and all('Nprompt' in r for r in catalog)
    before=len(payloads)
    rewrite_grid(tmp_path,'generation/trajectories.jsonl',None,
                 {'model':'mock','system_prompt':'Rewrite.','max_prompts_per_request':1,'concurrency':1})
    assert len(payloads)==before
