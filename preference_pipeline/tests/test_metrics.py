"""Coverage for the current metric adapters."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from perm_pipeline.trajectory_metrics import score


@pytest.mark.parametrize('sat,bucket', [(100,1), (95,1), (94.99,.75), (70,.75), (69.99,.25), (40,.25), (39.99,0), (0,0)])
def test_upstream_bucket_boundaries(sat, bucket):
    pref = {'metric': 'acceleration', 'params': {'max_acc': .03}}
    anchors = {'reference_median': 100, 'preference_median': 0, 'valid': True}
    result = score(100 - sat, pref, anchors)
    assert result['satisfaction'] == pytest.approx(sat)
    assert result['bucket'] == bucket


def test_pinned_metric_sources_are_unmodified():
    from perm_pipeline.upstream import source_root
    receipt = json.loads((Path(__file__).resolve().parents[1] / 'upstream_lock.json').read_text())
    for relative, expected in receipt['files'].items():
        assert hashlib.sha256((source_root() / relative).read_bytes()).hexdigest() == expected


def test_state_kinematics_matches_complete_mujoco_model():
    import mujoco
    from perm_pipeline.states import positions_from_states
    xml='''<mujoco><compiler angle="radian"/><worldbody>
      <body name="arm" pos="0.1 0.2 0.3"><joint name="j" type="hinge" axis="0 1 0" ref="0.1"/>
      <geom type="sphere" size=".1" mass="2"/>
      <body name="gripper0_eef" pos="0 0 .5"><geom type="sphere" size=".05"/></body></body>
      <body name="obj" pos="1 0 0"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
      </worldbody></mujoco>'''
    model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model)
    body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'gripper0_eef')
    states,expected=[],[]
    for q in np.linspace(-1,1,25):
        data.qpos[:]=model.qpos0; data.qpos[0]=q
        mujoco.mj_forward(model,data)
        states.append(np.r_[0.,data.qpos,data.qvel])
        expected.append(data.xpos[body].copy())
    np.testing.assert_allclose(positions_from_states(xml,states),expected,atol=1e-12)
