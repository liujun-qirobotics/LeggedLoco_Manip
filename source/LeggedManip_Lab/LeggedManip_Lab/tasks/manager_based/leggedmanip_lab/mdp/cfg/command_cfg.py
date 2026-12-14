# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from isaaclab.utils import configclass

from isaaclab.envs.mdp.commands import (
    UniformPoseCommandCfg as UniformPoseCommandBaseCfg,
)
from isaaclab.envs.mdp.commands import (
    UniformVelocityCommandCfg as UniformVelocityCommandBaseCfg,
)
from ..pose_command_wbc import UniformPoseWBCCommand
from ..pose_command_b import UniformBodyPoseCommand
from ..go2w_velocity_command import Go2WStraightVelocityCommand

# -- pose
@configclass
class UniformPoseCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type  = UniformBodyPoseCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False
    root_name: str = "link0"

@configclass
class UniformPoseWBCCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type  = UniformPoseWBCCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    link_name: str = "link0"
    """The name of the root body, which serves as the reference frame for the command."""
    curriculum_enabled: bool = False
    # 部分命令保持世界水平，航向跟随机身；0 保留原有采样行为。
    world_horizontal_probability: float = 0.0


# -- velocity
@configclass
class UniformVelocityCommandCfg(UniformVelocityCommandBaseCfg):
    """Configuration for the uniform velocity command generator."""

    ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""

    limit_ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False


@configclass
class Go2WStraightVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = Go2WStraightVelocityCommand
    # 非站立样本中改为纯前后直行的比例。
    straight_probability: float = 0.375
    # 以下概率均相对于非站立样本；其余样本保留三轴混合采样。
    lateral_probability: float = 0.25
    # 纯横移样本中优先采样负 Y，缓解目前右移探索不足。
    lateral_negative_probability: float = 0.65
    yaw_probability: float = 0.125
    # 纯前后直行速度绝对值分区（m/s）；各可用区间和前后方向均衡采样。
    straight_speed_bins: tuple[tuple[float, float], ...] = ((0.05, 0.3), (0.3, 0.6), (0.6, 1.0))
    # 纯横移速度绝对值（m/s）和纯转向角速度绝对值（rad/s）的采样区间。
    lateral_speed_bins: tuple[tuple[float, float], ...] = ((0.05, 0.2), (0.2, 0.4), (0.4, 0.6))
    yaw_speed_bins: tuple[tuple[float, float], ...] = ((0.05, 0.2), (0.2, 0.5), (0.5, 1.0))
