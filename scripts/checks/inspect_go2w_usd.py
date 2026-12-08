#!/usr/bin/env python3
"""只读检查训练 USD 的轮中心、关节轴、限位和碰撞形状；无需启动仿真。"""
import math
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parents[2]
stage = Usd.Stage.Open(str(root / 'source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/go2w_piper.usd'))
if not stage:
    raise RuntimeError('无法打开 Go2-W 训练 USD')
cache = UsdGeom.XformCache()
base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/go2w_piper/base')).GetInverse()
for leg in ('FR', 'FL', 'RR', 'RL'):
    foot = stage.GetPrimAtPath(f'/go2w_piper/{leg}_foot')
    position = (cache.GetLocalToWorldTransform(foot) * base).ExtractTranslation()
    mass = UsdPhysics.MassAPI(foot).GetMassAttr().Get()
    calf = stage.GetPrimAtPath(f'/go2w_piper/{leg}_calf')
    calf_mass = UsdPhysics.MassAPI(calf).GetMassAttr().Get()
    colliders = []
    for prim in Usd.PrimRange(foot, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append((str(prim.GetPath()), prim.GetAttribute('physics:approximation').Get()))
    print(f'{leg}: 轮中心={tuple(round(v, 6) for v in position)}, 轮质量={mass}, '
          f'小腿合并电机质量={calf_mass}, 轮碰撞={colliders}')
    if not colliders or abs(mass - .52) > 1e-5 or abs(calf_mass - .8) > 1e-5:
        raise ValueError(f'{leg}: 轮碰撞或质量异常')
    for part, expected_axis in (('hip', 'X'), ('thigh', 'Y'), ('calf', 'Y'), ('foot', 'Y')):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f'/go2w_piper/joints/{leg}_{part}_joint'))
        axis = joint.GetAxisAttr().Get()
        if axis != expected_axis:
            raise ValueError(f'{leg}_{part}: 关节轴 {axis} 不符合 {expected_axis}')
        low, high = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        if part != 'foot':
            print(f'  {part}: axis={axis} limits_rad=({math.radians(low):.4f}, {math.radians(high):.4f})')
        else:
            print(f'  {part}: axis={axis} limits_deg=({low}, {high})')
