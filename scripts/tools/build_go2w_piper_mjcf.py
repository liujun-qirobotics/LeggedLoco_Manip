#!/usr/bin/env python3
"""Build Go2-W+Piper MJCF from official Go2-W MJCF and project training URDF.

This is an asset conversion/build step, not a simulation or policy test.
"""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'mujoco/robots/go2w_piper'
ARM = ROOT / 'mujoco/robots/go2_piper/go2piper.xml'
URDF = ROOT / 'source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/go2w_piper.urdf'


def urdf_inertial(link):
    source = link.find('inertial')
    origin, inertia = source.find('origin'), source.find('inertia')
    return ET.Element('inertial', {
        'pos': origin.get('xyz', '0 0 0'), 'mass': source.find('mass').get('value'),
        'fullinertia': ' '.join(inertia.get(k, '0') for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')),
    })


def main():
    root = ET.parse(MODEL / 'go2w_base.xml').getroot()
    urdf = ET.parse(URDF).getroot()
    armroot = ET.parse(ARM).getroot()
    root.set('model', 'go2w_piper')
    root.find('./default/default/joint').set('damping', '0')
    root.find('./default/default/joint').set('frictionloss', '0.01')
    root.find('./default/default/joint').set('armature', '0.01')
    assets = root.find('asset')
    for mesh in list(assets.findall('mesh')):
        file = mesh.get('file')
        if file == 'foot.obj' or file in ('calf_mirror_0.obj', 'calf_mirror_1.obj'):
            assets.remove(mesh)
        elif file.endswith('.obj'):
            mesh.set('file', file[:-4] + '.stl')
    for mesh in armroot.findall('./asset/mesh'):
        if mesh.get('name') in ('arm_base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6',
                                'link7', 'link8', 'gripper_base'):
            node = deepcopy(mesh)
            node.set('file', Path(node.get('file')).name)
            assets.append(node)
    for body in root.findall('.//body'):
        name = body.get('name')
        source_name = 'base' if name == 'base_link' else name.replace('_wheel_link', '_foot')
        source = urdf.find(f"./link[@name='{source_name}']")
        if source is not None and source.find('inertial') is not None:
            old = body.find('inertial')
            if old is not None:
                body.remove(old)
            body.insert(0, urdf_inertial(source))
        if name and name.endswith('_wheel_link'):
            body.set('name', name.replace('_wheel_link', '_foot'))
            joint = body.find('joint')
            joint.set('name', joint.get('name').replace('_wheel_joint', '_foot_joint'))
            joint.set('limited', 'false')
            for i, geom in enumerate(body.findall('geom')):
                if i == 0:
                    geom.set('class', 'visual')
                else:
                    geom.set('friction', '0.8 0.02 0.01')
                    geom.set('contype', '1')
                    geom.set('conaffinity', '0')
        if name and name.endswith('_calf'):
            leg = name.split('_')[0]
            motor_link = urdf.find(f"./link[@name='{leg}_foot_motor']")
            motor_joint = urdf.find(f"./joint[@name='{leg}_foot_motor_joint']")
            motor = ET.SubElement(body, 'body', name=f'{leg}_foot_motor', pos=motor_joint.find('origin').get('xyz'))
            motor.append(urdf_inertial(motor_link))
            ET.SubElement(motor, 'geom', type='cylinder', size='0.05 0.025', quat='0.707106781 0.707106781 0 0',
                          contype='1', conaffinity='0', group='3')
    base = root.find("./worldbody/body[@name='base_link']")
    base.set('pos', '0 0 0.42')
    arm = deepcopy(armroot.find(".//body[@name='Piper']"))
    for joint in arm.iter('joint'):
        joint.set('damping', '0')
    base.append(arm)
    # Disable robot-to-robot collisions, as in the training articulation, while
    # retaining robot-to-floor collisions. MuJoCo visual geoms remain disabled.
    for geom in base.iter('geom'):
        if geom.get('class') != 'visual':
            geom.set('contype', '1')
            geom.set('conaffinity', '0')
    actuators = root.find('actuator')
    for motor in actuators.findall('motor'):
        if '_wheel_joint' in motor.get('joint', ''):
            motor.set('joint', motor.get('joint').replace('_wheel_joint', '_foot_joint'))
            motor.set('ctrlrange', '-23.7 23.7')
        elif '_calf_joint' in motor.get('joint', ''):
            motor.set('ctrlrange', '-35.55 35.55')
    for i in range(1, 7):
        ET.SubElement(actuators, 'motor', name=f'arm_motor_{i}', joint=f'joint{i}', ctrlrange='-40 40')
    sensors = root.find('sensor')
    for s in sensors:
        if s.get('joint', '').endswith('_wheel_joint'):
            s.set('joint', s.get('joint').replace('_wheel_joint', '_foot_joint'))
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(MODEL / 'go2w_piper.xml', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    main()
