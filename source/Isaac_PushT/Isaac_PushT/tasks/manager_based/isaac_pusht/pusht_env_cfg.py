# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac PushT 环境配置文件。

当前版本目标：
1. 使用 Franka Panda 作为操作机械臂。
2. 在桌面上放置可推动的 T-block。
3. 在桌面上放置 goal tee 作为目标区域。
4. 在 panda_hand 下方挂载 push stick，作为推动 T-block 的工具。
5. 使用 IK 控制推杆末端 TCP。
6. 使用自定义 Push-T reward 替换 Lift-Cube reward。
"""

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

# 暂时继续使用 Isaac Lab 官方 Lift 任务里已有的一些通用 MDP 函数，
# 例如 joint_pos、joint_vel、last_action、time_out 等。
import isaaclab_tasks.manager_based.manipulation.lift.mdp as mdp

# 导入 Push-T 自定义奖励和终止函数。
from .mdp.mdp_custom import (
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

# PushT 推杆参数
STICK_RADIUS = 0.006
STICK_HEIGHT = 0.18
STICK_OFFSET_Z = 0.09

TCP_BALL_RADIUS = 0.012
TCP_BALL_OFFSET_Z = STICK_HEIGHT / 2

# IK 控制点移动到推杆末端 TCP
TCP_OFFSET_Z = STICK_OFFSET_Z + TCP_BALL_OFFSET_Z


# -----------------------------------------------------------------------------
# 场景配置
# -----------------------------------------------------------------------------
@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):
    """桌面操作场景。

    当前包含：
    - Franka 机器人
    - 桌子
    - 地面
    - 灯光
    - T-block
    - goal tee
    - push stick
    - TCP frame 传感器
    """

    # Franka 机器人
    robot: ArticulationCfg = MISSING

    # 推杆末端 TCP frame 传感器
    ee_frame: FrameTransformerCfg = MISSING

    # 可推动的 T-block
    object: RigidObjectCfg = MISSING

    # PushT 目标区域 goal tee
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

    # 推杆：固定在 panda_hand 下方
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

    # TCP 小球：放在推杆末端，方便观察接触点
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
# Command 配置
# -----------------------------------------------------------------------------
@configclass
class CommandsCfg:
    """任务目标命令。

    当前仍保留 Lift-Cube 的 object_pose command，
    主要是为了减少一次性改动，保证环境先跑通。

    后续如果 observation 和 reward 都完全改成 Push-T 逻辑，
    这一部分可以删除。
    """

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(5.0, 5.0),
        debug_vis=False,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6),
            pos_y=(-0.25, 0.25),
            pos_z=(0.25, 0.5),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


# -----------------------------------------------------------------------------
# Action 配置
# -----------------------------------------------------------------------------
@configclass
class ActionsCfg:
    """动作空间配置。

    arm_action：
        使用 IK 控制推杆末端 TCP 位姿。

    gripper_action：
        Push-T 不需要夹爪开合，所以固定闭合。
    """

    arm_action: DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


# -----------------------------------------------------------------------------
# Observation 配置
# -----------------------------------------------------------------------------
@configclass
class ObservationsCfg:
    """观测配置。

    当前 observation 还保留一部分 Lift-Cube 模板内容。
    后续可以继续改成：
    - T-block 位姿
    - goal tee 位姿
    - TCP 位姿
    - 上一帧动作
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """策略网络使用的观测。"""

        # Franka 关节位置
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)

        # Franka 关节速度
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        # T-block 相对机器人根节点的位置
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)

        # 暂时保留旧 command observation，后续可删除
        target_object_position = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "object_pose"},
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

    # 每个 episode 开始时，把场景恢复默认状态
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
    """奖励配置。

    旧的 Lift-Cube 奖励已经全部关掉。
    新增 Push-T 奖励：
    - 推杆 TCP 靠近 T-block
    - T-block 靠近 goal tee
    - T-block 朝向对齐 goal tee
    - 成功额外奖励
    """

    # 旧 Lift-Cube reward：全部关闭
    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": 0.1},
        weight=0.0,
    )

    lifting_object = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": 0.04},
        weight=0.0,
    )

    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": 0.3,
            "minimal_height": 0.04,
            "command_name": "object_pose",
        },
        weight=0.0,
    )

    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": 0.05,
            "minimal_height": 0.04,
            "command_name": "object_pose",
        },
        weight=0.0,
    )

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

    # episode 超时终止
    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )

    # T-block 掉落到桌面以下时终止
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={
            "minimum_height": -0.05,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    # 当前阶段先不强制成功终止。
    # 如果 reward 能正常跑通，下一步再打开这个终止项。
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
    """课程学习配置。

    当前仍保留模板里的 action_rate / joint_vel curriculum。
    后续如果训练不稳定，可以先删除 curriculum，减少变量。
    """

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
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """环境初始化后的补充配置。"""

        # ---------------------------------------------------------------------
        # 基础仿真参数
        # ---------------------------------------------------------------------
        self.decimation = 2
        self.episode_length_s = 5.0

        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation

        # PhysX 参数
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625

        # ---------------------------------------------------------------------
        # Franka 机器人
        # ---------------------------------------------------------------------
        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
        )

        # ---------------------------------------------------------------------
        # IK 末端控制
        # ---------------------------------------------------------------------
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

        # Push-T 不需要夹爪开合，固定闭合
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.0},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        # 暂时保留 command 绑定，后续删除 CommandsCfg 时一起删掉
        self.commands.object_pose.body_name = "panda_hand"

        # ---------------------------------------------------------------------
        # PushT 目标区域：goal tee
        # ---------------------------------------------------------------------
        self.scene.goal_tee = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/GoalTee",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.50, 0.0, 0.01],
                rot=[1.0, 0.0, 0.0, 0.0],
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

        # ---------------------------------------------------------------------
        # 当前操作物体：T-block
        # ---------------------------------------------------------------------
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

        # ---------------------------------------------------------------------
        # TCP frame 传感器
        # ---------------------------------------------------------------------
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

        # play 阶段环境数小一点，方便看画面
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        # 调试阶段关闭观测扰动
        self.observations.policy.enable_corruption = False