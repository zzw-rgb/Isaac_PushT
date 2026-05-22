"""PushT 自定义 MDP 函数。

用于定义 Push-T 任务里的观测、奖励和成功终止条件。
当前目标是让推杆 TCP 靠近 T-block，并推动 T-block 对齐 goal tee。
"""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


# -----------------------------------------------------------------------------
# Observation helper
# -----------------------------------------------------------------------------
def tcp_pose_w(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """读取推杆末端 TCP 的世界坐标位姿。

    返回格式：
        [x, y, z, qw, qx, qy, qz]
    """

    tcp_idx = -1

    tcp_pos = env.scene[sensor_cfg.name].data.target_pos_w[:, tcp_idx, :]
    tcp_quat = env.scene[sensor_cfg.name].data.target_quat_w[:, tcp_idx, :]

    return torch.cat([tcp_pos, tcp_quat], dim=-1)

def object_pose_w(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """读取 T-block 的世界坐标位姿。

    返回：
        [x, y, z, qw, qx, qy, qz]
    """

    object_asset = env.scene[object_cfg.name]

    pos = object_asset.data.root_pos_w
    quat = object_asset.data.root_quat_w

    return torch.cat([pos, quat], dim=-1)


def goal_pose_w(env: ManagerBasedRLEnv, goal_cfg: SceneEntityCfg) -> torch.Tensor:
    """读取 goal tee 的世界坐标位姿。

    返回：
        [x, y, z, qw, qx, qy, qz]
    """

    goal_asset = env.scene[goal_cfg.name]

    pos = goal_asset.data.root_pos_w
    quat = goal_asset.data.root_quat_w

    return torch.cat([pos, quat], dim=-1)
    
# -----------------------------------------------------------------------------
# Reward functions
# -----------------------------------------------------------------------------
def tcp_object_distance_reward(
    env: ManagerBasedRLEnv,
    tcp_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    std: float = 0.15,
) -> torch.Tensor:
    """推杆 TCP 靠近 T-block 的奖励。

    作用：
        让机械臂先学会把推杆移动到 T-block 附近。
    """

    tcp_idx = -1

    # Push-T 是桌面任务，所以这里只计算 XY 平面距离。
    tcp_pos_xy = env.scene[tcp_cfg.name].data.target_pos_w[:, tcp_idx, :2]
    object_pos_xy = env.scene[object_cfg.name].data.root_pos_w[:, :2]

    distance = torch.norm(tcp_pos_xy - object_pos_xy, dim=1)

    # 距离越近，奖励越接近 1。
    return torch.exp(-distance / std)


def object_goal_distance_reward(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    std: float = 0.25,
) -> torch.Tensor:
    """T-block 靠近 goal tee 的奖励。

    作用：
        引导 T-block 向目标区域移动。
    """

    object_pos_xy = env.scene[object_cfg.name].data.root_pos_w[:, :2]
    goal_pos_xy = env.scene[goal_cfg.name].data.root_pos_w[:, :2]

    distance = torch.norm(object_pos_xy - goal_pos_xy, dim=1)

    return torch.exp(-distance / std)


def _quat_to_yaw(quat: torch.Tensor) -> torch.Tensor:
    """从四元数中提取绕 Z 轴的 yaw 角。

    Push-T 主要在桌面 XY 平面运动，因此只关心 yaw。
    Isaac Lab 中这里按 [qw, qx, qy, qz] 格式处理。
    """

    qw = quat[:, 0]
    qx = quat[:, 1]
    qy = quat[:, 2]
    qz = quat[:, 3]

    sin_yaw = 2.0 * (qw * qz + qx * qy)
    cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)

    return torch.atan2(sin_yaw, cos_yaw)


def _yaw_error_abs(object_yaw: torch.Tensor, goal_yaw: torch.Tensor) -> torch.Tensor:
    """计算两个 yaw 角之间的最小绝对误差。

    用 atan2(sin, cos) 处理角度周期问题，避免 179° 和 -179° 被误认为差很大。
    """

    delta = object_yaw - goal_yaw
    wrapped_delta = torch.atan2(torch.sin(delta), torch.cos(delta))

    return wrapped_delta.abs()


def object_goal_yaw_reward(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    std: float = 0.8,
) -> torch.Tensor:
    """T-block 朝向接近 goal tee 的奖励。

    作用：
        让 T-block 不只是中心靠近目标，还要方向对齐目标 T 区域。
    """

    object_quat = env.scene[object_cfg.name].data.root_quat_w
    goal_quat = env.scene[goal_cfg.name].data.root_quat_w

    object_yaw = _quat_to_yaw(object_quat)
    goal_yaw = _quat_to_yaw(goal_quat)

    yaw_error = _yaw_error_abs(object_yaw, goal_yaw)

    return torch.exp(-yaw_error / std)


def object_goal_reached_reward(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    distance_threshold: float = 0.04,
    yaw_threshold: float = 0.35,
) -> torch.Tensor:
    """T-block 到达目标区域后的稀疏成功奖励。

    同时满足：
        1. 位置距离足够近
        2. yaw 朝向误差足够小

    成功返回 1，否则返回 0。
    """

    object_pos_xy = env.scene[object_cfg.name].data.root_pos_w[:, :2]
    goal_pos_xy = env.scene[goal_cfg.name].data.root_pos_w[:, :2]

    distance = torch.norm(object_pos_xy - goal_pos_xy, dim=1)

    object_yaw = _quat_to_yaw(env.scene[object_cfg.name].data.root_quat_w)
    goal_yaw = _quat_to_yaw(env.scene[goal_cfg.name].data.root_quat_w)

    yaw_error = _yaw_error_abs(object_yaw, goal_yaw)

    success = (distance < distance_threshold) & (yaw_error < yaw_threshold)

    return success.float()


# -----------------------------------------------------------------------------
# Termination function
# -----------------------------------------------------------------------------
def success_termination(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    distance_threshold: float = 0.04,
    yaw_threshold: float = 0.35,
) -> torch.Tensor:
    """Push-T 成功终止条件。

    和 object_goal_reached_reward 的判断一致，
    但这里返回 bool，用于判断 episode 是否结束。
    """

    object_pos_xy = env.scene[object_cfg.name].data.root_pos_w[:, :2]
    goal_pos_xy = env.scene[goal_cfg.name].data.root_pos_w[:, :2]

    distance = torch.norm(object_pos_xy - goal_pos_xy, dim=1)

    object_yaw = _quat_to_yaw(env.scene[object_cfg.name].data.root_quat_w)
    goal_yaw = _quat_to_yaw(env.scene[goal_cfg.name].data.root_quat_w)

    yaw_error = _yaw_error_abs(object_yaw, goal_yaw)

    return (distance < distance_threshold) & (yaw_error < yaw_threshold)