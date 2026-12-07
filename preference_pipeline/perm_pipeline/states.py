"""Extract body positions from stored MuJoCo states, without dynamics or rendering.

Only mj_kinematics is run. Geometry, textures and inertias cannot affect this
calculation: it depends on the retained body transforms, joints, qpos and joint
reference positions. Placeholder inertias only satisfy the model compiler.
This model MUST NOT be used for policy simulation, success checks or contacts.
"""
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


def kinematic_model(xml):
    root = ET.fromstring(xml)
    for node in list(root):
        if node.tag not in ('worldbody', 'default', 'compiler'):
            root.remove(node)
    compiler = root.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(root, 'compiler')
    compiler.set('inertiafromgeom', 'false')
    for parent in root.iter():
        for child in list(parent):
            if child.tag in ('geom', 'site', 'camera', 'light'):
                parent.remove(child)
    for body in root.iter('body'):
        if body.find('inertial') is None:
            ET.SubElement(body, 'inertial', pos='0 0 0', mass='1', diaginertia='1 1 1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def positions_from_states(xml, states, body_name='gripper0_eef'):
    model = kinematic_model(xml)
    data = mujoco.MjData(model)
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 1 + model.nq + model.nv:
        raise ValueError('Expected flattened [time, qpos, qvel] MuJoCo state')
    if not np.isfinite(states).all():
        raise ValueError('Non-finite simulator state')
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f'Missing body {body_name}')
    positions = np.empty((len(states), 3))
    for i, state in enumerate(states):
        data.qpos[:] = state[1:1 + model.nq]
        mujoco.mj_kinematics(model, data)
        positions[i] = data.xpos[body_id]
    return positions
