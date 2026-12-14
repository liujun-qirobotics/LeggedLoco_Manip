# SPDX-License-Identifier: Apache-2.0
from isaaclab.utils import configclass
from copy import deepcopy
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2_piper.agents.rsl_rl_ppo_cfg import Go2PiperWBCPPORunnerCfg

_base_cfg = Go2PiperWBCPPORunnerCfg()


@configclass
class Go2WPiperWBCPPORunnerCfg(Go2PiperWBCPPORunnerCfg):
    experiment_name = 'go2w_piper_wbc'
    # 限制原始动作；训练、Play 和 MuJoCo 对新策略均使用相同限幅。
    clip_actions = 8.0
    actor = deepcopy(_base_cfg.actor)
    actor.distribution_cfg.class_name = (
        'LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2w_piper.agents.bounded_distribution:'
        'BoundedGaussianDistribution'
    )
    actor.distribution_cfg.init_std = 0.8
    algorithm = deepcopy(_base_cfg.algorithm)
    algorithm.entropy_coef = 0.002
