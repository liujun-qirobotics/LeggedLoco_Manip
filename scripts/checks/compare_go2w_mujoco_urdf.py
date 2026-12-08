#!/usr/bin/env python3
"""对比 Go2-W URDF 与 MuJoCo 的关节、质量和轮中心正运动学。"""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
urdf = ET.parse(ROOT / 'source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/go2w_piper.urdf').getroot()
model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/robots/go2w_piper/scene.xml'))
data = mujoco.MjData(model)
legs = ('FR', 'FL', 'RR', 'RL')

def vector(text):
    return np.fromstring(text or '0 0 0', sep=' ')

def urdf_wheel(leg, angles):
    position, rot = np.zeros(3), Rotation.identity()
    for part, angle in zip(('hip', 'thigh', 'calf', 'foot'), (*angles, 0.0)):
        joint = urdf.find(f"./joint[@name='{leg}_{part}_joint']")
        origin = joint.find('origin')
        position += rot.apply(vector(origin.get('xyz')))
        rot = rot * Rotation.from_euler('xyz', vector(origin.get('rpy')))
        axis = vector(joint.find('axis').get('xyz'))
        rot = rot * Rotation.from_rotvec(axis * angle)
    return position

for angles in ((0.0, 0.0, 0.0), (-0.1, 0.8, -1.5), (0.2, 1.25, -1.7)):
    for leg in legs:
        for part, angle in zip(('hip', 'thigh', 'calf'), angles):
            joint = model.joint(f'{leg}_{part}_joint').id
            data.qpos[model.jnt_qposadr[joint]] = angle
    mujoco.mj_forward(model, data)
    base = model.body('base_link').id
    base_rotation = Rotation.from_quat(data.xquat[base][[1, 2, 3, 0]])
    for leg in legs:
        wheel = model.body(f'{leg}_foot').id
        actual = base_rotation.inv().apply(data.xpos[wheel] - data.xpos[base])
        expected = urdf_wheel(leg, angles)
        err = np.linalg.norm(actual - expected)
        print(f'{leg} angles={angles} position_error_m={err:.9f}')
        if err > 1e-6:
            raise ValueError(f'{leg}: 轮中心运动学不一致')
for leg in legs:
    for part in ('hip', 'thigh', 'calf', 'foot'):
        name = f'{leg}_{part}_joint'
        joint = urdf.find(f"./joint[@name='{name}']")
        mj = model.joint(name).id
        axis = vector(joint.find('axis').get('xyz'))
        if not np.allclose(axis, model.jnt_axis[mj]):
            raise ValueError(f'{name}: 轴方向不一致')
        limit = joint.find('limit')
        if part != 'foot':
            expected = np.array([float(limit.get('lower')), float(limit.get('upper'))])
            if not np.allclose(expected, model.jnt_range[mj], atol=1e-5):
                raise ValueError(f'{name}: 关节限位不一致')
    masses = [float(urdf.find(f"./link[@name='{leg}_{part}']/inertial/mass").get('value'))
              for part in ('calf', 'foot_motor', 'foot')]
    mj_masses = [model.body_mass[model.body(f'{leg}_{part}').id]
                 for part in ('calf', 'foot_motor', 'foot')]
    print(f'{leg} URDF calf/motor/wheel mass={masses}, MuJoCo={np.round(mj_masses, 6).tolist()}')
    if not np.allclose(masses, mj_masses, atol=1e-6):
        raise ValueError(f'{leg}: 质量不一致')
print('关节轴、位置限位、轮中心运动学和小腿/电机/轮质量一致。接触模型和阻尼需另行对比。')
