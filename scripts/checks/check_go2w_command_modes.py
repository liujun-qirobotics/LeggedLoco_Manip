#!/usr/bin/env python3
"""检查 Go2-W 训练指令分布与固定 X/Y/偏航测试指令。"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
import LeggedManip_Lab.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg('GO2W-PIPER-WBC', device=args.device, num_envs=512)
cfg.seed = 42
env = gym.make('GO2W-PIPER-WBC', cfg=cfg).unwrapped
try:
    env.reset()
    term = env.command_manager.get_term('base_velocity')
    ids = torch.arange(env.num_envs, device=env.device)
    totals = torch.zeros(5, device=env.device)
    for _ in range(50):
        term._resample_command(ids)
        term._update_command()
        cmd = term.command
        nonzero = cmd.abs() > 1e-7
        count = nonzero.sum(dim=1)
        totals += torch.stack(((count == 0).sum(), (nonzero[:, 0] & (count == 1)).sum(),
                               (nonzero[:, 1] & (count == 1)).sum(), (nonzero[:, 2] & (count == 1)).sum(),
                               (count >= 2).sum()))
    ratio = totals / totals.sum()
    expected = torch.tensor([0.20, 0.25, 0.25, 0.15, 0.15], device=env.device)
    assert torch.all((ratio - expected).abs() < 0.02), (ratio, expected)
    print('MODE_FRACTIONS stand/x/y/yaw/mixed', ratio.tolist(), flush=True)

    # 禁用站立采样，验证固定指令不会被其他模式置零。
    term.cfg.rel_standing_envs = 0.0
    for values in ((0.3, 0.0, 0.0), (0.0, -0.3, 0.0), (0.0, 0.0, 0.5)):
        term.cfg.ranges.lin_vel_x = (values[0], values[0])
        term.cfg.ranges.lin_vel_y = (values[1], values[1])
        term.cfg.ranges.ang_vel_z = (values[2], values[2])
        term._resample_command(ids)
        term._update_command()
        expected_cmd = torch.tensor(values, device=env.device).expand(env.num_envs, -1)
        assert torch.allclose(term.command, expected_cmd), (values, term.command[:5])
    print('PASS: 模式采样比例与固定 X/Y/偏航指令', flush=True)
finally:
    env.close()
    app.close()
