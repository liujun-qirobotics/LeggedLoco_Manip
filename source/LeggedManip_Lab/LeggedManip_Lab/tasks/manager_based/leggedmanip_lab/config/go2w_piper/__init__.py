"""Gym registrations for the Go2-W + Piper WBC task."""
import gymnasium as gym

for task_id, cfg in (
    ('GO2W-PIPER-WBC', 'Go2WPiperWBCEnvCfg'),
    ('GO2W-PIPER-WBC-Play', 'Go2WPiperWBCEnvCfg_PLAY'),
):
    gym.register(
        id=task_id, entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={
            'env_cfg_entry_point': f'{__name__}.wbc_env_cfg:{cfg}',
            'rsl_rl_cfg_entry_point': f'{__name__}.agents.rsl_rl_ppo_cfg:Go2WPiperWBCPPORunnerCfg',
        },
    )
