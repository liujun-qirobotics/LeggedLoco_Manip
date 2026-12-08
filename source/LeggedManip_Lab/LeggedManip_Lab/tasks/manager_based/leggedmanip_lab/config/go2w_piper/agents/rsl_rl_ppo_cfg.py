# SPDX-License-Identifier: Apache-2.0
from isaaclab.utils import configclass
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2_piper.agents.rsl_rl_ppo_cfg import Go2PiperWBCPPORunnerCfg


@configclass
class Go2WPiperWBCPPORunnerCfg(Go2PiperWBCPPORunnerCfg):
    experiment_name = 'go2w_piper_wbc'
