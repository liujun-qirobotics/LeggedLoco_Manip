#!/usr/bin/env python3
"""使用 YAML 选择机器人、策略与轨迹参数，运行螺旋轨迹测试。"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

import go2w_piper_helix
import helix_tracking


DEFAULT_CONFIG = Path(__file__).with_name("config_helix.yaml")
DRIVERS = {"go2_piper": helix_tracking, "go2w_piper": go2w_piper_helix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="测试 YAML 路径")
    parser.add_argument("--robot", choices=DRIVERS, help="临时覆盖 YAML 中的机器人")
    parser.add_argument("--policy", type=Path, help="临时覆盖策略路径")
    parser.add_argument("--headless", action="store_true", help="无窗口运行")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    robot = args.robot or config["robot"]
    if robot not in DRIVERS:
        raise ValueError(f"不支持机器人 {robot!r}，可选值：{', '.join(DRIVERS)}")
    profile = config["robots"][robot]
    base = config_path.parent

    def config_relative(value):
        path = Path(value).expanduser()
        return (base / path).resolve() if not path.is_absolute() else path.resolve()

    driver = DRIVERS[robot]
    run_args = driver.args_parser().parse_args([])
    run_args.config = config_relative(profile["deploy_config"])
    run_args.policy = args.policy.expanduser().resolve() if args.policy else config_relative(profile["policy"])
    run_args.output = config_relative(profile["output"])
    for label, path in (("部署配置", run_args.config), ("策略", run_args.policy)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}不存在：{path}")
    trajectory = config["trajectory"]
    for key in ("radius", "period", "speed", "duration", "phase"):
        setattr(run_args, key, float(trajectory[key]))
    center = trajectory["center"]
    if not isinstance(center, list) or len(center) != 3:
        raise ValueError("trajectory.center 必须是 [x, y, z]")
    run_args.center_x, run_args.center_y, run_args.center_z = map(float, center)
    simulation = config["simulation"]
    for key in ("warmup", "prepare", "physics_dt"):
        setattr(run_args, key, float(simulation[key]))
    run_args.headless = args.headless or simulation["headless"]
    run_args.no_realtime = not simulation["realtime"]
    base_control = config["base_control"]
    run_args.base_kp = float(base_control["kp"])
    run_args.base_ki = float(base_control["ki"])
    run_args.integral_limit = float(base_control["integral_limit"])
    run_args.yaw_kp = float(base_control["yaw_kp"])
    run_args.prepare_smoothing = float(base_control["prepare_smoothing"])
    run_args.velocity_limits = [float(value) for value in base_control["velocity_limits"]]
    if run_args.integral_limit < 0 or run_args.prepare_smoothing <= 0:
        raise ValueError("积分限幅必须非负，准备阶段平滑时间必须大于零")
    if len(run_args.velocity_limits) != 3 or any(value <= 0 for value in run_args.velocity_limits):
        raise ValueError("velocity_limits 必须包含三个正数")
    print(f"机器人: {robot}\n测试配置: {config_path}\n策略: {run_args.policy}")
    return driver.run(run_args)


if __name__ == "__main__":
    raise SystemExit(main())
