#!/usr/bin/env python3
"""Combine official Go2-W URDF with this project's original MuJoCo Piper arm.

Requires the active project environment (mujoco, numpy, scipy). Generates a
portable URDF with local relative mesh paths; no external project is needed.
"""
import os
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / 'source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper'
MJCF = ROOT / 'mujoco/robots/go2_piper/go2piper.xml'
SCENE = ROOT / 'mujoco/robots/go2_piper/scene.xml'
OUTPUT = ASSET / 'go2w_piper.urdf'


def values(seq):
    return ' '.join(f'{float(v):.12g}' for v in seq)


def rpy(quat):
    return values(Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler('xyz'))


def main():
    root = ET.parse(ASSET / 'go2w_official.urdf').getroot()
    root.set('name', 'go2w_piper')
    for mesh in root.iter('mesh'):
        mesh.set('filename', mesh.get('filename').replace('package://go2w_description/dae/', 'meshes/'))
    # The importer creates visual references for the two fixed head bodies.
    # Supply transparent visuals so these references resolve after conversion.
    for name in ('Head_upper', 'Head_lower'):
        link = root.find(f"./link[@name='{name}']")
        visual = copy.deepcopy(link.find('collision'))
        visual.tag = 'visual'
        material = ET.SubElement(visual, 'material', name=f'{name}_invisible')
        ET.SubElement(material, 'color', rgba='0 0 0 0')
        link.append(visual)
    xml = ET.parse(MJCF).getroot()
    files = {x.get('name'): x.get('file') for x in xml.findall('./asset/mesh') if x.get('name')}
    arm = xml.find(".//body[@name='Piper']")
    model = mujoco.MjModel.from_xml_path(str(SCENE))

    def append_body(body, parent):
        old = body.get('name')
        name = 'link0' if old == 'Piper' else old
        bid = model.body(old).id
        link = ET.SubElement(root, 'link', name=name)
        if name == 'end_effector':
            visual = ET.SubElement(link, 'visual')
            geometry = ET.SubElement(visual, 'geometry')
            ET.SubElement(geometry, 'sphere', radius='0.001')
            material = ET.SubElement(visual, 'material', name='end_effector_invisible')
            ET.SubElement(material, 'color', rgba='0 0 0 0')
        inertial = ET.SubElement(link, 'inertial')
        ET.SubElement(inertial, 'origin', xyz=values(model.body_ipos[bid]), rpy=rpy(model.body_iquat[bid]))
        ET.SubElement(inertial, 'mass', value=str(model.body_mass[bid]))
        diag = model.body_inertia[bid]
        ET.SubElement(inertial, 'inertia', ixx=str(diag[0]), iyy=str(diag[1]), izz=str(diag[2]),
                      ixy='0', ixz='0', iyz='0')
        for geom in body.findall('geom'):
            mesh_name = geom.get('mesh')
            if not mesh_name:
                continue
            path = MJCF.parent / files[mesh_name]
            relative = os.path.relpath(path, OUTPUT.parent)
            for kind in ('visual', 'collision'):
                part = ET.SubElement(link, kind)
                geometry = ET.SubElement(part, 'geometry')
                ET.SubElement(geometry, 'mesh', filename=relative)
        child_joint = body.find('joint')
        kind = 'revolute' if child_joint is not None else 'fixed'
        attrs = {'name': child_joint.get('name') if child_joint is not None else f'{name}_fixed', 'type': kind}
        if name in ('link0', 'end_effector'):
            attrs['dont_collapse'] = 'true'
        joint = ET.SubElement(root, 'joint', attrs)
        ET.SubElement(joint, 'origin', xyz=values(model.body_pos[bid]), rpy=rpy(model.body_quat[bid]))
        ET.SubElement(joint, 'parent', link=parent)
        ET.SubElement(joint, 'child', link=name)
        if child_joint is not None:
            jid = model.joint(child_joint.get('name')).id
            ET.SubElement(joint, 'axis', xyz=values(model.jnt_axis[jid]))
            limits = model.jnt_range[jid]
            ET.SubElement(joint, 'limit', lower=str(limits[0]), upper=str(limits[1]), effort='40', velocity='5')
        for child in body.findall('body'):
            append_body(child, name)

    append_body(arm, 'base')
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(OUTPUT, encoding='utf-8', xml_declaration=True)
    print(OUTPUT)


if __name__ == '__main__':
    main()
