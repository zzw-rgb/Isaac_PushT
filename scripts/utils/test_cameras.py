# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""从 PushT 腕部相机和顶视相机各抓取一帧 RGB 图像。"""

"""先启动 Isaac Sim 模拟器。"""

import argparse
import os

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="保存 PushT 两个相机的测试图像。")
parser.add_argument("--task", type=str, default="Isaac-Pusht-v0", help="要启动的任务名称。")
parser.add_argument("--num_envs", type=int, default=1, help="要创建的并行环境数量。")
parser.add_argument("--steps", type=int, default=8, help="抓图前用于暖机的仿真步数。")
parser.add_argument(
    "--output_dir",
    type=str,
    default=os.path.join("outputs", "camera_test"),
    help="保存相机图像的目录。",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="禁用 fabric，改用 USD I/O 操作。"
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# PushT 的相机是 RTX 传感器，必须在启动 Isaac Sim 之前打开。
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""下面是仿真环境创建和图像保存逻辑。"""

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import Isaac_PushT.tasks  # noqa: F401


CAMERA_NAMES = ("front_wrist_camera", "top_camera")


def _to_uint8_rgb(image: torch.Tensor) -> np.ndarray:
    """把单张相机图像张量转换成 HWC 格式的 uint8 RGB numpy 数组。"""
    image = image.detach().cpu()

    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"期望图像是 3 或 4 维张量，但实际 shape 是 {tuple(image.shape)}。")

    # Isaac Lab 相机输出通常是 HWC；这里也兼容 CHW，方便后续复用。
    if image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
        image = image.permute(1, 2, 0)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.shape[-1] != 3:
        raise ValueError(f"期望 RGB/RGBA 图像，但实际 shape 是 {tuple(image.shape)}。")

    if image.dtype.is_floating_point:
        max_value = float(image.max()) if image.numel() > 0 else 0.0
        if max_value <= 1.0:
            image = image * 255.0
        image = image.clamp(0.0, 255.0).to(torch.uint8)
    else:
        image = image.clamp(0, 255).to(torch.uint8)

    return image.numpy()


def _save_camera_rgb(env, camera_name: str, output_dir: str) -> str:
    sensor = env.unwrapped.scene[camera_name]
    if "rgb" not in sensor.data.output:
        raise RuntimeError(f"相机 '{camera_name}' 没有 RGB 输出。当前可用输出: {list(sensor.data.output.keys())}")

    images = sensor.data.output["rgb"]
    path = os.path.join(output_dir, f"{camera_name}.png")
    Image.fromarray(_to_uint8_rgb(images)).save(path)

    stats = images.float()
    print(
        f"[INFO] {camera_name}: shape={tuple(images.shape)} "
        f"dtype={images.dtype} min={stats.min().item():.1f} "
        f"max={stats.max().item():.1f} mean={stats.mean().item():.1f}"
    )
    print(f"[INFO] 已保存 {camera_name} 图像到: {path}")
    return path


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.scene.num_envs = args_cli.num_envs

    env = gym.make(args_cli.task, cfg=env_cfg)
    os.makedirs(args_cli.output_dir, exist_ok=True)

    try:
        env.reset()
        with torch.inference_mode():
            for _ in range(args_cli.steps):
                actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                env.step(actions)

        available = set(env.unwrapped.scene.keys())
        missing = [name for name in CAMERA_NAMES if name not in available]
        if missing:
            raise RuntimeError(
                f"缺少相机: {missing}。当前场景实体: {sorted(available)}。"
                "请使用 Isaac-Pusht-v0，不要使用 Play 配置，因为 Play 配置会关闭 tiled camera。"
            )

        for camera_name in CAMERA_NAMES:
            _save_camera_rgb(env, camera_name, args_cli.output_dir)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
