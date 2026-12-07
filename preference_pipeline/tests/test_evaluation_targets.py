"""Conditioning target selection and launcher handoff; no policy loading or simulation."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from perm_pipeline.configuration import load_yaml
from perm_pipeline.evaluation_inference import resolve_profile
from perm_pipeline.evaluation_policy import Policy
from perm_pipeline.evaluation_targets import resolve_numeric_targets, validate_target_settings


def fixture(tmp_path):
    axes=['speed','acceleration','height']
    values=[[-2,-1,-.8],[0,1,.2],[2,3,1.2]]
    data=dict(axes=axes,z_mean=[0,0,0],z_std=[1,1,1],episodes=[
        dict(split='train',scores_z=row) for row in values]+[dict(split='validation',scores_z=[999]*3)])
    path=tmp_path/'scores.json';path.write_text(json.dumps(data))
    info=dict(axes=axes,z_mean=data['z_mean'],z_std=data['z_std'],decimal_places=1)
    config=dict(target_mode='percentile',target_split='train',target_scores_file=str(path),
                target_percentiles={a:dict(lower=5,higher=95) for a in axes},
                target_scores_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return config,info,values


def test_training_only_percentiles_rounding_and_checkpoint_normalization(tmp_path):
    cfg,info,values=fixture(tmp_path)
    cfg['target_percentiles']['acceleration']=dict(lower=10,higher=90)
    targets,receipt=resolve_numeric_targets(cfg,info)
    assert targets==dict(speed=dict(lower=-1.8,higher=1.8),
                         acceleration=dict(lower=-.6,higher=2.6),height=dict(lower=-.7,higher=1.1))
    assert receipt['episodes']==3 and receipt['split']=='train'
    assert receipt['z_mean']==info['z_mean']
    assert receipt['unrounded_targets']['speed']['lower']==pytest.approx(np.percentile(np.array(values)[:,0],5))
    assert receipt['targets']==targets


def test_bundled_scores_reproduce_published_numeric_targets(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    config = load_yaml(repo/'preference_pipeline/configs/evaluation_inference.yaml')
    recorded = json.loads((repo/'artifacts/evaluation/fpl-numeric-p05p95/config.json').read_text())
    expected = recorded['server']['numeric_targets']
    info = {key: expected[key] for key in ('z_mean', 'z_std', 'decimal_places')}
    info['axes'] = list(expected['targets'])

    monkeypatch.chdir(tmp_path)
    targets, receipt = resolve_numeric_targets(config['profiles']['fpl-numeric'], info)
    assert targets == expected['targets']
    for key in ('unrounded_targets', 'scores_sha256', 'episodes', 'split'):
        assert receipt[key] == expected[key]


def test_fixed_targets_do_not_read_score_file(tmp_path):
    cfg,info,_=fixture(tmp_path)
    targets,receipt=resolve_numeric_targets({**cfg,'target_mode':'fixed','target_scores_file':'/missing'},info)
    assert receipt is None
    assert targets=={a:dict(lower=-.9,higher=.9) for a in info['axes']}


def test_prompt_uses_axis_targets_and_keeps_unspecified_axes_zero(tmp_path):
    cfg,info,_=fixture(tmp_path)
    policy=Policy.__new__(Policy)
    policy.kind='fpl';policy.conditioning='numeric';policy.target=.9;policy.info=info
    policy.axis_targets,_=resolve_numeric_targets(cfg,info)
    policy.build_prompt=lambda task,axes,values,decimals: ', '.join([task]+[
        f'{a}: {v:.{decimals}f}' for a,v in zip(axes,values)])
    case=dict(task='Pick pudding.',Nprompt='unused',preferences=[dict(axis='speed',direction='lower'),dict(axis='height',direction='higher')])
    result=policy.reset(case)
    assert result['targets']==dict(speed=-1.8,acceleration=0,height=1.1)
    assert result['prompt']=='Pick pudding., speed: -1.8, acceleration: 0.0, height: 1.1'
    policy.conditioning='english'
    assert policy.reset(case)==dict(mode='natural_language',prompt='unused')


@pytest.mark.parametrize('change', [dict(target_mode='bad'),dict(target_split='validation'),
    dict(target_percentiles={}),dict(target_percentiles={'speed':{'lower':95,'higher':5}}),
    dict(target_percentiles={'speed':{'lower':-1,'higher':95}}),
    dict(target_percentiles={'speed':{'lower':5,'higher':101}}),
    dict(target_percentiles={'speed':{'lower':5,'higher':'nan'}}),
    dict(target_percentiles={'speed':{'lower':True,'higher':95}})])
def test_invalid_settings_fail_before_model_loading(tmp_path,change):
    cfg,_,_=fixture(tmp_path);cfg.update(change)
    config=dict(profiles={'numeric':dict(kind='fpl',conditioning='numeric',**cfg)})
    with pytest.raises(ValueError): resolve_profile(config,'numeric','/source')


def test_bad_metadata_or_collapsed_targets_rejected(tmp_path):
    cfg,info,_=fixture(tmp_path)
    with pytest.raises(ValueError,match='checksum'):
        resolve_numeric_targets({**cfg,'target_scores_sha256':'wrong'},info)
    with pytest.raises(ValueError,match='normalization'):
        resolve_numeric_targets(cfg,{**info,'z_mean':[1,0,0]})
    with pytest.raises(ValueError,match='axes must match'):
        resolve_numeric_targets({**cfg,'target_percentiles':{'typo':dict(lower=5,higher=95)}},info)
    close={a:dict(lower=49.999,higher=50.001) for a in info['axes']}
    with pytest.raises(ValueError,match='collapse'):
        resolve_numeric_targets({**cfg,'target_percentiles':close},info)


def test_target_config_survives_runtime_json(tmp_path):
    cfg,_,_=fixture(tmp_path)
    model,_=resolve_profile(dict(profiles={'numeric':dict(kind='fpl',conditioning='numeric',**cfg)}),'numeric','/source')
    path=tmp_path/'policy.json';path.write_text(json.dumps(model))
    assert load_yaml(path)==model
    assert validate_target_settings(load_yaml(path))==cfg['target_percentiles']


def test_modal_override_passes_to_only_selected_numeric_profile():
    # Execute only the launcher's function definition with fake dependencies; no Modal import/build/job.
    root=Path(__file__).parents[1]
    node=next(n for n in ast.parse((root/'modal_eval.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    node.decorator_list=[]
    config=load_yaml(root/'configs/evaluation_inference.yaml')
    config['profiles']['fpl-numeric']['target_mode']='fixed'  # Verify override without mutating input.
    calls=[]
    namespace=dict(CONFIG=config,RESOURCES=config['modal'],deepcopy=deepcopy,Path=Path,
        safe_relative=lambda x:x,infer=SimpleNamespace(remote=lambda *args:calls.append(args)),
        upload_eval=lambda _: '/results/inputs/fake')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<modal main>','exec'),namespace)
    namespace['main'](profiles='fpl-numeric',numeric_target_mode='percentile',output='new-run')
    assert len(calls)==1 and calls[0][1]=='fpl-numeric'
    assert calls[0][0]['profiles']['fpl-numeric']['target_mode']=='percentile'
    assert calls[0][0]['profiles']['fpl-english']==config['profiles']['fpl-english']
    assert config['profiles']['fpl-numeric']['target_mode']=='fixed'
    calls.clear()
    namespace['main'](profiles='fpl-numeric',numeric_target_mode='fixed',output='fixed-run')
    assert calls[0][0]['profiles']['fpl-numeric']['target_mode']=='fixed'
    with pytest.raises(ValueError,match='requires a selected'):
        namespace['main'](profiles='fpl-english',numeric_target_mode='percentile')
