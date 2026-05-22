"""PushT 自定义 MDP 函数。"""
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.assets import Articulation, AssetBase
import isaaclab.utils.math as math_utils
import isaaclab.envs.mdp as mdp


# -----------------------------------------------------------------------------
# Observation functions(观测函数)
# -----------------------------------------------------------------------------
def tcp_pose_w(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # use FrameTransformer compute tcp.
    # 提取出的数据形状是 (num_envs, num_target_frames, 3/4)
    tcp_idx = -1
    pos = env.scene[sensor_cfg.name].data.target_pos_w[:, tcp_idx, :]
    quat = env.scene[sensor_cfg.name].data.target_quat_w[:, tcp_idx, :]
    return torch.cat([pos, quat], dim=-1)

# -----------------------------------------------------------------------------
# Init functions(初始化函数)
# -----------------------------------------------------------------------------
def set_default_joint_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    default_pose: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    # Set the default pose for robots in all envs.
    # 将默认关节角复制到所有并行环境中。
    asset = env.scene[asset_cfg.name]
    asset.data.default_joint_pos = torch.tensor(default_pose, device=env.device).repeat(env.num_envs, 1)


def randomize_joint_by_gaussian_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    mean: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    # Randomize robot joints by gaussian offset.
    # reset 时给关节加入小扰动，提升初始状态鲁棒性。
    asset: Articulation = env.scene[asset_cfg.name]

    # Add gaussian noise to joint states
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    joint_pos += math_utils.sample_gaussian(mean, std, joint_pos.shape, joint_pos.device)

    # Clamp joint pos to limits
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    # Don't noise the gripper poses
    joint_pos[:, -2:] = asset.data.default_joint_pos[env_ids, -2:]

    # Set into the physics simulation
    asset.set_joint_position_target(joint_pos, env_ids=env_ids)
    asset.set_joint_velocity_target(joint_vel, env_ids=env_ids)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

# -----------------------------------------------------------------------------
# Reward functions(奖励函数)
# -----------------------------------------------------------------------------
def tee_distance_reward(env: ManagerBasedRLEnv, tee_cfg: SceneEntityCfg, goal_cfg: SceneEntityCfg) -> torch.Tensor:
    # Reward T-block to approach the goal.
    # 只计算 XY 平面距离，距离越小奖励越高。
    tee_pos = env.scene[tee_cfg.name].data.root_pos_w
    goal_pos = env.scene[goal_cfg.name].data.root_pos_w
    dist = torch.linalg.norm(tee_pos[:, 0:2] - goal_pos[:, 0:2], dim=1)
    return ((1 - torch.tanh(5 * dist)) ** 2) / 2


def tcp_proximity_reward(env: ManagerBasedRLEnv, tcp_cfg: SceneEntityCfg, tee_cfg: SceneEntityCfg) -> torch.Tensor:
    # Reward TCP to approach the T-block.
    # 鼓励机械臂末端靠近 T 块，便于后续推动。
    tcp_idx = -1
    tcp_pos = env.scene[tcp_cfg.name].data.target_pos_w[:, tcp_idx, :]
    tee_pos = env.scene[tee_cfg.name].data.root_pos_w
    dist = torch.linalg.norm(tee_pos - tcp_pos, dim=1)
    return ((1 - torch.tanh(5 * dist)).sqrt()) / 20

# -----------------------------------------------------------------------------
# Helper functions(辅助函数)
# -----------------------------------------------------------------------------
def quat_to_z_euler(quats: torch.Tensor) -> torch.Tensor:
    """
    从四元数中极速提取绕 Z 轴的旋转角 (Yaw)。
    
    利用了 PushT 任务仅在 2D 桌面 (XY平面) 旋转的物理先验。
    纯 Z 轴旋转的四元数定义为: q = [cos(alpha/2), 0, 0, sin(alpha/2)]
    其中 w = cos(alpha/2)，推导出角度 alpha = 2 * arccos(w)。
    """
    assert len(quats.shape) == 2 and quats.shape[-1] == 4
    
    # 修复四元数 q 和 -q 表示同一旋转带来的符号跳变。
    signs = torch.ones_like(quats[:, -1])
    signs[quats[:, -1] < 0] = -1.0
    
    # 取出 w 分量，并根据 z 分量符号修正方向。
    qw = quats[:, 0] * signs  
    
    # 计算 Z 轴旋转角，单位为弧度。
    z_euler = 2 * qw.acos()
    return z_euler


def quat_to_zrot(quats: torch.Tensor) -> torch.Tensor:
    """
    将四元数直接转换为标准的 Z 轴 3x3 旋转矩阵。
    
    构建的线性代数 Z 轴旋转矩阵 R_z(alpha) 如下：
    [ cos(alpha), -sin(alpha),  0 ]
    [ sin(alpha),  cos(alpha),  0 ]
    [          0,           0,  1 ]
    
    这种纯矩阵构造法避开了通用 3D 转换库(如 scipy)内部复杂的万向节死锁计算，
    专为 GPU 并行张量运算量身定制，速度极快。
    """
    # 1. 获取 Z 轴旋转角 (弧度)
    alphas = quat_to_z_euler(quats)
    
    # 2. 初始化一个全为 0 的 3x3 矩阵，形状为 (batch_size, 3, 3)
    rot_mats = torch.zeros(quats.shape[0], 3, 3, device=quats.device)
    
    # 3. 按照 Z 轴旋转矩阵的数学定义填充元素
    rot_mats[:, 2, 2] = 1.0            # 右下角，Z轴高度不发生变化
    rot_mats[:, 0, 0] = alphas.cos()   # 第一行第一列: cos(alpha)
    rot_mats[:, 1, 1] = alphas.cos()   # 第二行第二列: cos(alpha)
    rot_mats[:, 0, 1] = -alphas.sin()  # 第一行第二列: -sin(alpha)
    rot_mats[:, 1, 0] = alphas.sin()   # 第二行第一列: sin(alpha)
    
    return rot_mats


def _xr_default_anchor_rotation(headpose: np.ndarray, primpose: np.ndarray) -> np.ndarray:
    """XR 锚点默认旋转（与 XrCfg 内置 lambda 行为一致，供 Hydra 序列化）。"""
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


# -----------------------------------------------------------------------------
# Termination function(结束函数)
# -----------------------------------------------------------------------------
def success_termination(
    env: ManagerBasedRLEnv,
    tee_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg,
    intersection_thresh: float = 0.95,
) -> torch.Tensor:
    # Success termination for PushT.
    # 通过 T 块和目标区域的 mask overlap 判断是否成功，而不是只看中心点距离。
    device = env.device
    b = env.num_envs

    # ---------------------------------------------------------
    # 1. 懒加载：仅初始化 T 块的基础网格模型（不含环境位置信息）
    # ---------------------------------------------------------
    if not hasattr(env, "_pusht_static_initialized"):
        res = 64
        uv_half_width = 0.15
        
        # 构建局部 uv 网格，用于后续伪渲染。
        oned_grid = torch.arange(res, dtype=torch.float32, device=device).view(1, res).repeat(res, 1) - (res / 2)
        uv_grid = (torch.cat([oned_grid.unsqueeze(0), (-1 * oned_grid.T).unsqueeze(0)], dim=0) + 0.5) / ((res / 2) / uv_half_width)
        homo_uv = torch.cat([uv_grid, torch.ones_like(uv_grid[0]).unsqueeze(0)], dim=0)
        
        # 用两个矩形拼出 T 块的二维模板。
        center_of_mass = (0, 0.0375)
        box1 = torch.tensor([[-0.1, 0.025], [0.1, 0.025], [-0.1, -0.025], [0.1, -0.025]], device=device)
        box2 = torch.tensor([[-0.025, 0.175], [0.025, 0.175], [-0.025, 0.025], [0.025, 0.025]], device=device)
        box1[:, 1] -= center_of_mass[1]
        box2[:, 1] -= center_of_mass[1]
        
        box1 = (box1 * ((res / 2) / uv_half_width) + res / 2).long()
        box2 = (box2 * ((res / 2) / uv_half_width) + res / 2).long()
        
        tee_render = torch.zeros(res, res, device=device)
        tee_render.T[box1[0, 0] : box1[1, 0], box1[2, 1] : box1[0, 1]] = 1
        tee_render.T[box2[0, 0] : box2[1, 0], box2[2, 1] : box2[0, 1]] = 1
        tee_render = tee_render.flip(0)
        
        # 缓存静态模板，避免每一步重复生成。
        env._pusht_homo_uv = homo_uv
        env._pusht_tee_render = tee_render
        env._pusht_res = res
        env._pusht_uv_half_width = uv_half_width
        env._pusht_static_initialized = True

    # ---------------------------------------------------------
    # 2. 动态读取并构建变换矩阵
    # ---------------------------------------------------------
    # 动态获取 T 块和目标 T 块的实时位姿。
    tee_pos = env.scene[tee_cfg.name].data.root_pos_w
    tee_quat = env.scene[tee_cfg.name].data.root_quat_w
    goal_pos = env.scene[goal_cfg.name].data.root_pos_w
    goal_quat = env.scene[goal_cfg.name].data.root_quat_w
    
    # 构建 T 块到世界的变换矩阵 T_{T->W}
    tee_to_world_trans = quat_to_zrot(tee_quat)
    tee_to_world_trans[:, 0:2, 2] = tee_pos[:, :2]
    
    # 构建目标到世界的变换矩阵 T_{G->W}
    goal_to_world_trans = quat_to_zrot(goal_quat)
    goal_to_world_trans[:, 0:2, 2] = goal_pos[:, :2]
    
    # 实时对目标矩阵求逆，得到 T_{W->G}
    world_to_goal_trans = torch.linalg.inv(goal_to_world_trans)
    
    # 最终变换矩阵 T_{T->G} = T_{W->G} @ T_{T->W}
    tee_to_goal_trans = world_to_goal_trans @ tee_to_world_trans
    
    # ---------------------------------------------------------
    # 3. 执行伪渲染计算
    # ---------------------------------------------------------
    # 将当前 T 块模板点变换到目标 T 坐标系下。
    tees_in_goal_frame = (tee_to_goal_trans @ env._pusht_homo_uv.view(3, -1)).view(b, 3, env._pusht_res, env._pusht_res)
    tees_in_goal_frame = tees_in_goal_frame[:, 0:2, :, :] / tees_in_goal_frame[:, -1, :, :].unsqueeze(1)
    
    # 只取 T 块模板中有效区域，并转换成像素坐标。
    tee_coords = tees_in_goal_frame[:, :, env._pusht_tee_render == 1].view(b, 2, -1)
    tee_indices = ((tee_coords * ((env._pusht_res / 2) / env._pusht_uv_half_width) + (env._pusht_res / 2)).long().view(b, 2, -1))
    
    final_renders = torch.zeros(b, env._pusht_res, env._pusht_res, device=device)
    num_tee_pixels = tee_indices.shape[-1]
    batch_indices = torch.arange(b, device=device).view(-1, 1).repeat(1, num_tee_pixels)
    
    # 越界索引置零，避免写入 final_renders 时报错。
    invalid_xs = (tee_indices[:, 0, :] < 0) | (tee_indices[:, 0, :] >= env._pusht_res)
    invalid_ys = (tee_indices[:, 1, :] < 0) | (tee_indices[:, 1, :] >= env._pusht_res)
    tee_indices[:, 0, :][invalid_xs] = 0
    tee_indices[:, 1, :][invalid_xs] = 0
    tee_indices[:, 0, :][invalid_ys] = 0
    tee_indices[:, 1, :][invalid_ys] = 0
    
    # 渲染当前 T 块在目标坐标系下的位置。
    final_renders[batch_indices, tee_indices[:, 0, :], tee_indices[:, 1, :]] = 1
    final_renders = final_renders.permute(0, 2, 1).flip(1)
    
    # 计算当前 T 块和目标 T 块的重合率。
    intersection = (final_renders.bool() & env._pusht_tee_render.bool()).sum(dim=[-1, -2]).float()
    goal_area = env._pusht_tee_render.bool().sum().float()
    
    reward = intersection / goal_area
    
    # overlap 超过阈值，则认为任务成功。
    return reward >= intersection_thresh