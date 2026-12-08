# SPDX-License-Identifier: Apache-2.0
"""Go2-W with the existing Piper arm; wheel joints use velocity control."""
from pathlib import Path

from isaaclab.actuators import DelayedPDActuatorCfg
from LeggedManip_Lab.assets.go2_piper.go2_piper_articulation_cfg import GO2_PIPER_CFG

GO2W_PIPER_CFG = GO2_PIPER_CFG.copy()
GO2W_PIPER_CFG.spawn.usd_path = str(Path(__file__).resolve().parent / 'go2w_piper.usd')
# Starting height and wheel drive values are initial simulation settings, not real-hardware specifications.
GO2W_PIPER_CFG.init_state.pos = (0.0, 0.0, 0.42)
# Go2-W 官方关节初值：四个髋 Roll 为 0，前后大腿均为 0.8 rad。
for leg in ('FR', 'FL', 'RR', 'RL'):
    GO2W_PIPER_CFG.init_state.joint_pos[f'{leg}_hip_joint'] = 0.0
    GO2W_PIPER_CFG.init_state.joint_pos[f'{leg}_thigh_joint'] = 0.8
GO2W_PIPER_CFG.init_state.joint_pos['.*_foot_joint'] = 0.0
GO2W_PIPER_CFG.actuators['wheels'] = DelayedPDActuatorCfg(
    joint_names_expr=['.*_foot_joint'], stiffness=0.0, damping=1.0,
    effort_limit=23.7, velocity_limit=30.1, armature=0.01, friction=0.01,
    min_delay=0, max_delay=4,
)
