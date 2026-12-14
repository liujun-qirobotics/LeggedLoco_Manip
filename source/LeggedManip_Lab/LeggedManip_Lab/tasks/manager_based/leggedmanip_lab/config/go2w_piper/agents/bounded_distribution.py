# SPDX-License-Identifier: Apache-2.0
"""限制 Go2-W PPO 探索标准差，保持网络和 checkpoint 结构兼容。"""
import math

import torch
from torch.distributions import Normal
from rsl_rl.modules.distribution import GaussianDistribution


class BoundedGaussianDistribution(GaussianDistribution):
    """动作维度独立，标准差限制在 0.15～1.0；确定性输出仍为均值。"""

    def update(self, mlp_output: torch.Tensor) -> None:
        if self.std_type == 'log':
            std = self.log_std_param.clamp(math.log(0.15), math.log(1.0)).exp()
        else:
            std = self.std_param.clamp(0.15, 1.0)
        self._distribution = Normal(mlp_output, std.expand_as(mlp_output))
