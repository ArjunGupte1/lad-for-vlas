"""Pure synthetic checks: no simulator, model, network or dataset generation."""
import pytest
from perm_pipeline.evaluation_set import requests_for, build_plan
from perm_pipeline.evaluation_scoring import calibrate, score_row, summarize, report_group, DEFAULT_CONFLICTS
from perm_pipeline.grid import request_key


def fixture():
    definitions={a:dict(levels=[None,None],baseline=0,metric=a,orientation=-1 if a=='speed' else 1)
                 for a in ('speed','acceleration','height')}
    mc=dict(task='Pick up pudding.',axes=definitions)
    config=dict(seed=329,mission_configs={'pudding':mc})
    prefs=[dict(axis='speed',direction='higher'),dict(axis='acceleration',direction='lower')]
    key=request_key('pudding',prefs,mc['task'])
    case=dict(eval_id='conflicting_000000',mission='pudding',category='conflicting',request_id=key,preferences=prefs)
    rows=[dict(episode_id=f'e{i}',mission='pudding',start_id=f's{i}',success=True,split='train',
               preference_dict=dict(speed=1,acceleration=0,height=0),metric_protocol='test',
               raw_metrics=dict(speed=100+i,acceleration=float(i),height=1.)) for i in range(10)]
    target=list(rows)
    rows += [{**r,'episode_id':r['episode_id']+'-speed-ref',
              'preference_dict':dict(speed=0,acceleration=0,height=0),
              'raw_metrics':{**r['raw_metrics'],'speed':r['raw_metrics']['speed']+100}} for r in target]
    rows += [{**r,'episode_id':r['episode_id']+'-acc-ref',
              'preference_dict':dict(speed=1,acceleration=1,height=0),
              'raw_metrics':{**r['raw_metrics'],'acceleration':r['raw_metrics']['acceleration']+20}} for r in target]
    return config,case,rows


def test_full_plan_and_reporting_groups():
    config,case,_=fixture(); mission=config['mission_configs']['pudding']
    requests=requests_for(mission)
    assert len(requests)==26
    catalog=[dict(mission='pudding',preferences=p,prompt_id=str(i),Nprompt=f'Prompt {i}') for i,p in enumerate(requests)]
    plan=build_plan(mission,dict(mission='pudding',seed=42,num_starts=10),catalog)
    assert len(plan)==260 and len({r['eval_id'] for r in plan})==260
    assert 'category' not in plan[0]
    from collections import Counter
    assert set(Counter(r['start_id'] for r in plan).values())=={26}
    assert Counter(report_group(r,DEFAULT_CONFLICTS) for r in plan)==dict(single=60,multi_nonconflicting=100,multi_conflicting=100)
    assert Counter(report_group(r,[]) for r in plan)==dict(single=60,multi_nonconflicting=200)
    assert plan==build_plan(mission,dict(mission='pudding',seed=42,num_starts=10),catalog)


def test_endpoint_filter_train_split_and_orientation():
    config,case,rows=fixture()
    extra={**rows[0],'episode_id':'heldout','split':'test','raw_metrics':dict(speed=1,acceleration=100,height=0)}
    bins=calibrate(config,rows+[extra],[case])
    assert bins['requests'][case['request_id']]['axes']['speed']['target_starts']==10
    best=score_row({**case,'success':True,'metric_protocol':'test','raw_metrics':dict(speed=99,acceleration=-1)},bins)
    assert best['success_gated_satisfaction']==dict(mean=1.,min=1.,max=1.)
    mixed=score_row({**case,'success':True,'metric_protocol':'test','raw_metrics':dict(speed=99,acceleration=100)},bins)
    assert mixed['preference_satisfaction']==dict(mean=.5,min=0.,max=1.)
    failed=score_row({**case,'success':False,'metric_protocol':'test','raw_metrics':dict(speed=99,acceleration=-1)},bins)
    assert failed['preference_satisfaction']['mean']==1
    assert failed['success_gated_satisfaction']['mean']==0


def test_conditional_median_anchors_and_missing_metrics():
    config,case,rows=fixture(); bins=calibrate(config,rows,[case])
    axis=bins['requests'][case['request_id']]['axes']['speed']
    assert axis['target_anchor']==104.5
    assert axis['reference_anchor']==204.5
    assert axis['reference_levels']=={'speed':0,'acceleration':0}
    assert bins['requests'][case['request_id']]['axes']['acceleration']['reference_levels']=={'speed':1,'acceleration':1}
    scored=score_row({**case,'success':True,'metric_protocol':'test','raw_metrics':dict(speed=None,acceleration=1)},bins)
    stats=summarize([scored],[case])
    assert stats['groups']['overall']['preference_completion']['mean'] is None
    assert stats['groups']['overall']['missing_success_metrics']==1
    assert summarize([],[case])['missing']==[case['eval_id']]
    with pytest.raises(ValueError,match='Duplicate'):
        summarize([scored,scored],[case])


def test_calibration_rejects_empty_pool_duplicate_protocol():
    config,case,rows=fixture()
    sparse=calibrate(config,rows[:1],[case])
    assert not sparse['requests'][case['request_id']]['axes']['speed']['valid']
    with pytest.raises(ValueError,match='Duplicate'):
        calibrate(config,rows+[rows[0]],[case])
    bins=calibrate(config,rows,[case])
    with pytest.raises(ValueError,match='protocol'):
        score_row({**case,'metric_protocol':'different'},bins)


def test_nuisance_conditions_equal_start_weight():
    config,case,rows=fixture()
    extra={**rows[0],'episode_id':'nuisance','preference_dict':dict(speed=1,acceleration=0,height=1)}
    original=calibrate(config,rows,[case]); repeated=calibrate(config,rows+[extra],[case])
    assert original['requests'][case['request_id']]['axes']['speed']['target_anchor']==repeated['requests'][case['request_id']]['axes']['speed']['target_anchor']


def test_wire_arrays_roundtrip():
    import numpy as np
    from perm_pipeline.evaluation_protocol import pack, unpack
    value=np.arange(24,dtype=np.uint8).reshape(2,4,3)[:,::-1]
    packet=pack(value)
    assert isinstance(packet['data'],bytes)
    np.testing.assert_array_equal(unpack(packet),value)
    with pytest.raises(ValueError):
        pack(np.array([None],dtype=object))


def test_model_conditioning_uses_native_branch_prompt():
    from perm_pipeline.evaluation_policy import Policy
    from types import SimpleNamespace
    policy=Policy.__new__(Policy)
    policy.kind='fpl'; policy.target=.9
    policy.info={'axes':['speed','acceleration','height'],'decimal_places':1}
    policy.build_prompt=lambda task,axes,values,decimals: task + str(dict(zip(axes,values)))
    case={'task':'Pick pudding.','Nprompt':'Hurry, but ease into motion.',
          'preferences':[{'axis':'speed','direction':'higher'},{'axis':'acceleration','direction':'lower'}]}
    result=policy.reset(case)
    assert result['targets']=={'speed':.9,'acceleration':-.9,'height':0.}
    assert result['mode']=='oracle_direction_to_score'
    policy.kind='dpo'; policy.policy=SimpleNamespace()
    assert policy.reset(case)=={'mode':'natural_language','prompt':case['Nprompt']}


def test_anchors_match_starts_and_detect_reversed_direction():
    config,case,rows=fixture()
    rows=[r for r in rows if r['episode_id']!='e9-speed-ref']
    cal=calibrate(config,rows,[case],{'match_starts':True})
    speed=cal['requests'][case['request_id']]['axes']['speed']
    assert len(speed['matched_starts'])==9
    assert speed['target_anchor']==104
    all_starts=calibrate(config,rows,[case])
    assert all_starts['requests'][case['request_id']]['axes']['speed']['target_anchor']==104.5
    for row in rows:
        if row['episode_id'].endswith('speed-ref'): row['raw_metrics']['speed']-=150
    bad=calibrate(config,rows,[case])
    assert not bad['requests'][case['request_id']]['axes']['speed']['valid']
    assert bad['requests'][case['request_id']]['axes']['speed']['reason']=='equal or reversed anchors'


def test_dpo_head_checkpoint_loader(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from perm_pipeline.evaluation_policy import load_dpo
    saved={'base_checkpoint':str(tmp_path/'base'),'config':{'base_sha256':'abc'},'head':{'weight':123}}
    calls=[]
    head=SimpleNamespace(load_state_dict=lambda weights:calls.append(weights))
    bundle=SimpleNamespace(_model=SimpleNamespace(action_out_proj=head,eval=lambda:None))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(load=lambda *a,**kw:saved,device=lambda d:d))
    monkeypatch.setitem(sys.modules,'openpi_pilot',SimpleNamespace(load_bundle=lambda *a:(None,bundle)))
    monkeypatch.setitem(sys.modules,'train_dataset',SimpleNamespace(checkpoint_digest=lambda p:'abc'))
    path=tmp_path/'last.pt';path.touch()
    policy,camera,first,base=load_dpo(path,'cpu')
    assert policy is bundle and calls==[saved['head']] and first==1
    monkeypatch.setitem(sys.modules,'train_dataset',SimpleNamespace(checkpoint_digest=lambda p:'wrong'))
    with pytest.raises(ValueError,match='does not match'):
        load_dpo(path,'cpu')


def test_prepare_shared_starts_and_resume_without_simulation(tmp_path, monkeypatch):
    import json
    import numpy as np
    from types import SimpleNamespace
    from perm_pipeline.evaluation_set import prepare
    from perm_pipeline import evaluation_rollout
    from perm_pipeline.storage import read_rows
    config,_,training=fixture(); mc=config['mission_configs']['pudding']
    source=tmp_path/'source'; (source/'generation').mkdir(parents=True)
    (source/'config.json').write_text(json.dumps(config))
    (source/'generation/trajectories.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in training))
    catalog=[dict(mission='pudding',preferences=p,prompt_id=str(i),Nprompt=f'Prompt {i}')
             for i,p in enumerate(requests_for(mc))]
    (source/'prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in catalog))
    calls=[]
    def fake_env(mission,settings,out,seed):
        calls.append(seed)
        return SimpleNamespace(sim=SimpleNamespace(get_state=lambda:np.array([0.,float(seed),1.]),
                                model=SimpleNamespace(get_xml=lambda:'<mujoco/>')),
                               check_success=lambda:False,close=lambda:None)
    monkeypatch.setattr(evaluation_rollout,'make_env',fake_env)
    monkeypatch.setattr(evaluation_rollout,'restore_start',lambda *a:None)
    settings=dict(mission='pudding',num_starts=2,seed=42,requery_llm=False)
    out=tmp_path/'eval'; prepare(source,'prompts.jsonl',out,settings)
    rows=read_rows(out/'manifest.jsonl')
    assert len(calls)==2 and len(rows)==52 and len(read_rows(out/'starts.jsonl'))==2
    assert len({r['initial_state_path'] for r in rows})==2
    with np.load(out/rows[0]['initial_state_path']) as saved:
        assert 'settled_state' in saved
        from perm_pipeline.rollout_worker import state_hash
        assert state_hash(saved['settled_state']) == rows[0]['settled_state_hash']
    # Simulate an interrupted manifest append: starts must not be regenerated.
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows[:-1]))
    prepare(source,'prompts.jsonl',out,settings)
    assert len(calls)==2 and read_rows(out/'manifest.jsonl')==rows


def test_fresh_wording_same_training_prompt_no_dedup_and_resume(tmp_path, monkeypatch):
    import json
    import openai
    from types import SimpleNamespace
    from perm_pipeline.evaluation_language import rewrite_cases
    from perm_pipeline.storage import read_rows
    config,_,_=fixture(); mc=config['mission_configs']['pudding']
    for axis,spec in mc['axes'].items():
        spec['synonyms']={d:[f'{d} {axis}'] for d in ('higher','lower')}
    plan=build_plan(mc,dict(mission='pudding',seed=42,num_starts=2))
    calls=[]
    class Client:
        def __init__(self,**kwargs): self.responses=self
        def create(self,**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text='A repeated generated instruction.')
        def close(self): pass
    monkeypatch.setattr(openai,'OpenAI',Client)
    monkeypatch.setenv('OPENAI_API_KEY','mock-key')
    language=dict(provider='openai',model='mock',system_prompt='Exact saved training prompt.',concurrency=2)
    path=tmp_path/'rewritten.jsonl'
    result=rewrite_cases(plan,mc,language,42,path)
    assert len(calls)==len(result)==52
    assert len({r['Nprompt'] for r in result})==1  # No uniqueness / overlap rejection.
    assert all(c['instructions']==language['system_prompt'] for c in calls)
    assert all(set(json.loads(c['input']))=={'task','preferences'} for c in calls)
    assert all('input_wordings' in r for r in read_rows(path))
    monkeypatch.delenv('OPENAI_API_KEY')
    assert rewrite_cases(plan,mc,language,42,path)==result
    assert len(calls)==52


def test_saved_training_rewrite_settings(tmp_path):
    import json
    from perm_pipeline.evaluation_language import rewrite_settings
    from perm_pipeline.storage import Dataset
    (tmp_path/'language').mkdir()
    (tmp_path/'language/config.json').write_text(json.dumps(dict(config={'system_prompt':'original','concurrency':8},model='saved-model')))
    cfg=rewrite_settings(Dataset(tmp_path),'language/rewritten.jsonl',concurrency=100)
    assert cfg['system_prompt']=='original' and cfg['model']=='saved-model' and cfg['concurrency']==100


def test_continuous_scoring_uses_same_anchors_and_retains_buckets():
    config,case,rows=fixture(); cal=calibrate(config,rows,[case])
    row={**case,'success':True,'metric_protocol':'test',
         'raw_metrics':dict(speed=122.5,acceleration=4.5)}
    bucketed=score_row(row,cal)
    continuous=score_row(row,cal,continuous_scoring=True)
    assert bucketed['axis_satisfaction']==continuous['axis_satisfaction']
    assert bucketed['preference_satisfaction']==dict(mean=.75,min=.5,max=1)
    assert continuous['preference_satisfaction']==dict(mean=91.,min=82.,max=100.)
    assert continuous['preference_score_range']==[0,100]
    assert bucketed['scoring_mode']=='bucketed'
    failed=score_row({**row,'success':False},cal,True)
    assert failed['success_gated_satisfaction']==dict(mean=0.,min=0.,max=0.)
    stats=summarize([continuous],[case],continuous_scoring=True)
    assert stats['groups']['overall']['preference_completion']['mean']==91
    assert stats['groups']['overall']['task_completion']==1
    with pytest.raises(ValueError,match='scoring modes'):
        summarize([continuous],[case])
    with pytest.raises(ValueError,match='removed'):
        calibrate(config,rows,[case],{'method':'percentile'})
    with pytest.raises(ValueError,match='Rebuild calibration'):
        score_row(row,{**cal,'method':'percentile'})


def test_four_lower_bound_buckets():
    config,case,rows=fixture(); cal=calibrate(config,rows,[case])
    spec=cal['requests'][case['request_id']]['axes']['speed']
    for percentage,expected in [(0,0),(25,0),(49,0),(50,.25),(74,.25),(75,.5),(94,.5),(95,1),(100,1)]:
        raw=spec['reference_anchor']+(spec['target_anchor']-spec['reference_anchor'])*percentage/100
        row={**case,'success':True,'metric_protocol':'test','raw_metrics':dict(speed=raw,acceleration=0)}
        assert score_row(row,cal)['axis_satisfaction']['speed']['bucket']==expected


@pytest.mark.parametrize('threshold,expected', [(50,.25),(75,.5),(95,1.)])
def test_bucket_boundaries_tolerate_only_floating_point_roundoff(threshold, expected):
    import numpy as np
    config,case,rows=fixture(); cal=calibrate(config,rows,[case])
    for spec in cal['requests'][case['request_id']]['axes'].values():
        spec.update(reference_anchor=0.,target_anchor=100.)
    raw=float(np.nextafter(float(threshold),-np.inf))
    row={**case,'success':True,'metric_protocol':'test','raw_metrics':dict(speed=raw,acceleration=raw)}
    result=score_row(row,cal)
    assert all(value['bucket']==expected for value in result['axis_satisfaction'].values())
    assert result['axis_satisfaction']['speed']['satisfaction']==pytest.approx(raw)
    row['raw_metrics']={key:threshold-1e-6 for key in row['raw_metrics']}
    result=score_row(row,cal)
    assert all(value['bucket']<expected for value in result['axis_satisfaction'].values())


def isolated_axis_fixture():
    from itertools import product
    config,_,_=fixture()
    mc=config['mission_configs']['pudding']
    mc['axes']['acceleration']['baseline']=1
    cases=[]
    for i,prefs in enumerate(requests_for(mc)):
        cases.append(dict(eval_id=str(i),mission='pudding',preferences=prefs,
                          request_id=request_key('pudding',prefs,mc['task'])))
    rows=[]
    for start,(speed,acc,height) in product(range(4),product(range(2),repeat=3)):
        rows.append(dict(episode_id=f'{start}-{speed}-{acc}-{height}',mission='pudding',
            start_id=str(start),success=True,split='train' if start<3 else 'test',
            preference_dict=dict(speed=speed,acceleration=acc,height=height),metric_protocol='test',
            raw_metrics=dict(speed=200-50*speed+20*height+10*(1-acc)+start,
                             acceleration=1+2*acc+speed+.5*height+.1*start,
                             height=.2+.1*height+.01*speed+.02*acc+.001*start)))
    return config,cases,rows


def test_single_axis_experts_hold_other_axes_at_baseline_and_share_endpoints():
    config,cases,rows=isolated_axis_fixture()
    # Neither failed trajectories nor held-out outliers can change the anchors.
    failed={**rows[0],'episode_id':'failed','success':False,
            'raw_metrics':dict(speed=-1000,acceleration=1000,height=1000)}
    for row in rows:
        if row['split']=='test': row['raw_metrics']={a:1000 for a in row['raw_metrics']}
    bins=calibrate(config,rows+[failed],cases,{'anchor_mode':'single_axis'})
    expected={'speed':(201.,151.),'acceleration':(1.1,3.1),'height':(.221,.321)}
    for case in cases:
        for pref in case['preferences']:
            axis=pref['axis']; spec=bins['requests'][case['request_id']]['axes'][axis]
            lower,higher=expected[axis]
            assert spec['valid'] and spec['target_starts']==spec['reference_starts']==3
            assert spec['target_anchor']==pytest.approx(higher if pref['direction']=='higher' else lower)
            assert spec['reference_anchor']==pytest.approx(lower if pref['direction']=='higher' else higher)
            for other in set(expected)-{axis}:
                assert spec['target_levels'][other]==spec['reference_levels'][other]==config['mission_configs']['pudding']['axes'][other]['baseline']
    default=calibrate(config,rows,cases)
    assert default==calibrate(config,rows,cases,{'anchor_mode':'conditional'})
    assert default['requests']!=bins['requests']


def test_single_axis_scores_consistent_across_combinations_and_reverse_direction():
    config,cases,rows=isolated_axis_fixture()
    bins=calibrate(config,rows,cases,{'anchor_mode':'single_axis'})
    # Each raw value lies 75% of the way toward its higher-meaning endpoint.
    raw=dict(speed=163.5,acceleration=2.6,height=.296)
    for case in cases:
        row={**case,'metric_protocol':'test','success':True,'raw_metrics':raw}
        continuous=score_row(row,bins,True); bucketed=score_row(row,bins)
        assert continuous['anchor_mode']=='single_axis'
        for pref in case['preferences']:
            value=continuous['axis_satisfaction'][pref['axis']]
            assert value['satisfaction']==pytest.approx(75 if pref['direction']=='higher' else 25)
            assert value['bucket']==(.5 if pref['direction']=='higher' else 0)
        assert continuous['axis_satisfaction']==bucketed['axis_satisfaction']
        assert score_row({**row,'success':False},bins,True)['success_gated_satisfaction']==dict(mean=0,min=0,max=0)
    # Old calibration files lacking a mode still load as conditional.
    legacy=calibrate(config,rows,cases); legacy['settings'].pop('anchor_mode')
    assert score_row(row,legacy,True)['anchor_mode']=='conditional'


def test_single_axis_missing_isolated_experts_does_not_use_other_grid_cells():
    config,cases,rows=isolated_axis_fixture()
    rows=[r for r in rows if r['preference_dict']!=dict(speed=1,acceleration=1,height=0)]
    bins=calibrate(config,rows,cases,{'anchor_mode':'single_axis'})
    for case in cases:
        if any(p['axis']=='speed' for p in case['preferences']):
            axis=bins['requests'][case['request_id']]['axes']['speed']
            assert not axis['valid'] and axis['reason']=='insufficient calibration starts'


@pytest.mark.parametrize('settings', [dict(anchor_mode='unknown'),
    dict(anchor_mode='single_axis',reference='baseline_axis'),
    dict(anchor_mode='single_axis',target_percentile=75)])
def test_invalid_axis_anchor_settings(settings):
    config,case,rows=fixture()
    with pytest.raises(ValueError):
        calibrate(config,rows,[case],settings)
