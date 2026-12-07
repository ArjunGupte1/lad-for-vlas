import json
from pathlib import Path
import yaml
from perm_pipeline.hf_dataset import dataset_card, prepare


def test_card_merges_preserves_and_uses_frozen_manifest(tmp_path):
    (tmp_path/'generation').mkdir()
    (tmp_path/'generation/trajectories.jsonl').write_text('{"episode_id":"later"}\n')
    existing='---\nlicense: mit\nconfigs:\n- config_name: old\n  data_files: old.jsonl\n---\n\nKeep this description.\n'
    text,files=dataset_card(tmp_path,'run',existing,{'generation/trajectories.jsonl':b''})
    assert 'run-trajectories' not in text and 'Keep this description.' in text
    text,files=dataset_card(tmp_path,'run',existing,{'generation/trajectories.jsonl':b'{"episode_id":"published"}\n'})
    data=yaml.safe_load(text.split('---')[1])
    assert data['license']=='mit' and len(data['configs'])==2
    assert data['configs'][1]['data_files'][0]['path']=='run/generation/trajectories.jsonl'


def test_local_preview_preserves_schema(tmp_path):
    root=tmp_path/'source';root.mkdir();(root/'dpo').mkdir()
    row={'prompt':'go faster','preferences':[{'axis':'speed','direction':'increase'}],
         'chosen':{'path':'trajectories/chosen.hdf5','group':'/data/demo_0'},'split':'train'}
    (root/'dpo/pairs.jsonl').write_text(json.dumps(row)+'\n')
    out=tmp_path/'preview';prepare(root,out,'experiment')
    assert json.loads((out/'experiment/dpo/pairs.jsonl').read_text())==row
    assert 'experiment-dpo' in (out/'README.md').read_text()


def test_publisher_registers_only_committed_tables(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    from perm_pipeline.storage import Publisher
    (tmp_path/'generation').mkdir();(tmp_path/'dpo').mkdir()
    (tmp_path/'generation/trajectories.jsonl').write_text('{"episode_id":"a"}\n')
    (tmp_path/'dpo/pairs.jsonl').write_text('{"pair_id":"not_uploaded"}\n')
    previous=tmp_path/'existing.md';previous.write_text('# Existing description\n')
    commits=[]
    class Api:
        def __init__(self,**kwargs): pass
        def create_repo(self,*args,**kwargs): pass
        def create_commit(self,*args,**kwargs):
            commits.append(kwargs['operations'])
            return SimpleNamespace(oid='mock-commit')
    monkeypatch.setattr(huggingface_hub,'HfApi',Api)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',lambda *a,**k:str(previous))
    Publisher(tmp_path,{'repo_id':'test/local','prefix':'run','dataset_card':True}).publish(['generation/trajectories.jsonl'],required=True)
    card=next(x.path_or_fileobj.decode() for x in commits[0] if x.path_in_repo=='README.md')
    assert 'run-trajectories' in card and 'run-dpo' not in card
    assert 'Existing description' in card
