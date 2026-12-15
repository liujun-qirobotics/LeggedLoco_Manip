"""Go2 常规位姿中混合世界水平末端姿态；保留原有广域姿态采样。"""
import torch
from ...mdp.pose_command_wbc import UniformPoseWBCCommand


class Go2PoseWBCCommand(UniformPoseWBCCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not len(env_ids):
            return
        # 提高常规回收位姿及世界水平目标的出现频率，同时保留其余广域采样。
        chosen = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ranges = self.cfg.ranges
        # 固定目标或缩小课程范围时不越过调用者指定的边界。
        covers_normal = (ranges.pos_x[0] <= 0.45 and ranges.pos_x[1] >= 0.60
                         and ranges.pos_y[0] <= -0.12 and ranges.pos_y[1] >= 0.12
                         and ranges.pos_z[0] <= 0.40 and ranges.pos_z[1] >= 0.55)
        probability = self.cfg.normal_target_probability if covers_normal else 0.0
        chosen = chosen[torch.rand(len(chosen), device=self.device) < probability]
        if len(chosen):
            samples = torch.rand((len(chosen), 3), device=self.device)
            self.pose_command[chosen, 0] = 0.45 + samples[:, 0] * 0.15
            self.pose_command[chosen, 1] = -0.12 + samples[:, 1] * 0.24
            self.pose_command[chosen, 2] = 0.40 + samples[:, 2] * 0.15
            self.world_horizontal[chosen] = True
        pose = self.pose_command[env_ids]
        normal = ((pose[:, 0] >= 0.4) & (pose[:, 0] <= 0.62)
                  & (pose[:, 1].abs() <= 0.18) & (pose[:, 2] >= 0.35) & (pose[:, 2] <= 0.65))
        self.world_horizontal[env_ids] &= normal
