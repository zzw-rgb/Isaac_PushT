# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac PushT 环境配置文件。"""

import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

# 继续复用 Isaac Lab 官方 MDP 里的通用函数
import isaaclab_tasks.manager_based.manipulation.lift.mdp as mdp

# Push-T 自定义 MDP 函数
from .mdp.mdp_custom import (
    tcp_pose_w,
    object_pose_w,
    goal_pose_w,
    tcp_object_distance_reward,
    object_goal_distance_reward,
    object_goal_yaw_reward,
    object_goal_reached_reward,
    success_termination,
)


# -----------------------------------------------------------------------------
# 路径与常量
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# 推杆参数
STICK_RADIUS = 0.006
STICK_HEIGHT = 0.18
STICK_OFFSET_Z = 0.09

TCP_BALL_RADIUS = 0.012
TCP_BALL_OFFSET_Z = STICK_HEIGHT / 2

# IK 控制点移动到推杆末端
TCP_OFFSET_Z = STICK_OFFSET_Z + TCP_BALL_OFFSET_Z

# goal tee 初始位姿
GOAL_TEE_POS = (0.75, 0.0, 0.01)
GOAL_TEE_QUAT = (1.0, 0.0, 0.0, 0.0)


# -----------------------------------------------------------------------------
# 场景配置
# -----------------------------------------------------------------------------
@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):
    """桌面 Push-T 场景。"""

    # Franka 机器人
    robot: ArticulationCfg = MISSING

    # 推杆末端 TCP frame 传感器
    ee_frame: FrameTransformerCfg = MISSING

    # 可推动的 T-block
    object: RigidObjectCfg = MISSING

    # goal tee：参考代码里用 RigidObjectCfg，并关闭重力和碰撞
    goal_tee: RigidObjectCfg = MISSING

    # 桌子
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[0.5, 0.0, 0.0],
            rot=[0.707, 0.0, 0.0, 0.707],
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
    )

    # 地面
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[0.0, 0.0, -1.05],
        ),
        spawn=GroundPlaneCfg(),
    )

    # 环境光
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0,
        ),
    )

    # 推杆：挂在 panda_hand 下面
    push_stick = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/push_stick",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, STICK_OFFSET_Z),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.CylinderCfg(
            radius=STICK_RADIUS,
            height=STICK_HEIGHT,
            axis="Z",
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.9, 0.9, 0.9),
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
        ),
    )

    # 推杆末端 TCP 小球
    tcp_ball = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/push_stick/tcp_ball",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, TCP_BALL_OFFSET_Z),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.SphereCfg(
            radius=TCP_BALL_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.02, 0.02, 0.02),
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
        ),
    )


# -----------------------------------------------------------------------------
# Action 配置
# -----------------------------------------------------------------------------
@configclass
class ActionsCfg:
    """动作空间配置。"""

    arm_action: DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


# -----------------------------------------------------------------------------
# Observation 配置
# -----------------------------------------------------------------------------
@configclass
class ObservationsCfg:
    """Push-T observation。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略网络使用的观测。"""

        # Franka 关节位置
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)

        # Franka 关节速度
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        # 推杆 TCP 位姿
        tcp_pose = ObsTerm(
            func=tcp_pose_w,
            params={"sensor_cfg": SceneEntityCfg("ee_frame")},
        )

        # T-block 位姿
        object_pose = ObsTerm(
            func=object_pose_w,
            params={"object_cfg": SceneEntityCfg("object")},
        )

        # goal tee 位姿
        goal_pose = ObsTerm(
            func=goal_pose_w,
            params={"goal_cfg": SceneEntityCfg("goal_tee")},
        )

        # 上一帧动作
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# -----------------------------------------------------------------------------
# Reset / Event 配置
# -----------------------------------------------------------------------------
@configclass
class EventCfg:
    """reset 事件配置。"""

    reset_all = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset",
    )

    # 随机化 T-block 初始位置和朝向
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "yaw": (-0.4, 0.4),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


# -----------------------------------------------------------------------------
# Reward 配置
# -----------------------------------------------------------------------------
@configclass
class RewardsCfg:
    """Push-T reward。"""

    # 推杆 TCP 靠近 T-block
    tcp_object_distance = RewTerm(
        func=tcp_object_distance_reward,
        weight=2.0,
        params={
            "tcp_cfg": SceneEntityCfg("ee_frame"),
            "object_cfg": SceneEntityCfg("object"),
            "std": 0.15,
        },
    )

    # T-block 靠近 goal tee
    pusht_goal_distance = RewTerm(
        func=object_goal_distance_reward,
        weight=5.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "goal_cfg": SceneEntityCfg("goal_tee"),
            "std": 0.25,
        },
    )

    # T-block 朝向对齐 goal tee
    pusht_goal_yaw = RewTerm(
        func=object_goal_yaw_reward,
        weight=2.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "goal_cfg": SceneEntityCfg("goal_tee"),
            "std": 0.8,
        },
    )

    # 成功时额外奖励
    pusht_success = RewTerm(
        func=object_goal_reached_reward,
        weight=10.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "goal_cfg": SceneEntityCfg("goal_tee"),
            "distance_threshold": 0.04,
            "yaw_threshold": 0.35,
        },
    )

    # 动作变化惩罚
    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-1e-4,
    )

    # 关节速度惩罚
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


# -----------------------------------------------------------------------------
# Termination 配置
# -----------------------------------------------------------------------------
@configclass
class TerminationsCfg:
    """终止条件配置。"""

    # 超时终止
    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )

    # T-block 掉下桌面终止
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={
            "minimum_height": -0.05,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    # 成功终止
    success = DoneTerm(
        func=success_termination,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "goal_cfg": SceneEntityCfg("goal_tee"),
            "distance_threshold": 0.04,
            "yaw_threshold": 0.35,
        },
    )


# -----------------------------------------------------------------------------
# Curriculum 配置
# -----------------------------------------------------------------------------
@configclass
class CurriculumCfg:
    """课程学习配置。"""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 10000,
        },
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel",
            "weight": -1e-1,
            "num_steps": 10000,
        },
    )


# -----------------------------------------------------------------------------
# 主环境配置
# -----------------------------------------------------------------------------
@configclass
class IsaacPushtEnvCfg(ManagerBasedRLEnvCfg):
    """Isaac PushT 环境配置。"""

    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(
        num_envs=8,
        env_spacing=2.5,
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """环境初始化后的补充配置。"""

        self.decimation = 2
        self.episode_length_s = 5.0

        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625

        # Franka
        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
        )

        # IK 控制推杆末端 TCP
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
            ),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                pos=[0.0, 0.0, TCP_OFFSET_Z],
            ),
        )

        # 固定夹爪闭合
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.0},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        # goal tee：刚体对象，但关闭重力和碰撞，用作固定目标区域
        self.scene.goal_tee = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/GoalTee",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=GOAL_TEE_POS,
                rot=GOAL_TEE_QUAT,
            ),
            spawn=UsdFileCfg(
                usd_path=os.path.join(ASSETS_DIR, "goal_tee.usd"),
                scale=(10.0, 10.0, 1.0),
                rigid_props=RigidBodyPropertiesCfg(
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=False,
                ),
            ),
        )

        # T-block：被推动物体
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0.0, 0.03],
                rot=[1.0, 0.0, 0.0, 0.0],
            ),
            spawn=UsdFileCfg(
                usd_path=os.path.join(ASSETS_DIR, "t_block.usd"),
                scale=(10.0, 10.0, 10.0),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )

        # TCP frame 传感器
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    name="tcp",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, TCP_OFFSET_Z],
                    ),
                ),
            ],
        )


@configclass
class IsaacPushtEnvCfg_PLAY(IsaacPushtEnvCfg):
    """播放 / 调试版本环境配置。"""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False