# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac PushT 环境配置文件。

当前阶段目标：
1. 先搭出 Franka + 桌子 + cube 的基础操作环境。
2. 使用 IK 末端位姿控制，而不是关节位置控制。
3. 暂时保留 Lift-Cube 的奖励、终止和 reset 逻辑，确保环境能跑通。
4. 后续再逐步把 cube 替换成 T block，把 lift 任务改成 push 任务。
"""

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

# 现阶段先复用 Isaac Lab 官方 Lift 任务的 MDP 函数。
# 后续 PushT 化时，我们会逐步替换成自己的 mdp 函数。
import isaaclab_tasks.manager_based.manipulation.lift.mdp as mdp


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
    - cube 刚体物体
    - 末端执行器 frame 传感器

    robot / object / ee_frame 会在 IsaacPushtEnvCfg.__post_init__() 里具体赋值。
    """

    # 机器人：后面填 Franka
    robot: ArticulationCfg = MISSING

    # 末端执行器 frame：用于读取 panda_hand / TCP 位姿
    ee_frame: FrameTransformerCfg = MISSING

    # 操作物体：当前先用官方 cube，后续换成 T block
    object: RigidObjectCfg = MISSING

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


# -----------------------------------------------------------------------------
# Command 配置
# -----------------------------------------------------------------------------


@configclass
class CommandsCfg:
    """任务目标命令。

    当前暂时沿用 Lift-Cube 的目标位姿命令：
    给 cube 生成一个空中的目标位置。

    后续 PushT 不再需要 lift target pose，
    会改成固定的 goal tee 区域。
    """

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # 后面设置为 panda_hand
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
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

    当前使用：
    - arm_action：Franka 末端 IK pose 控制
    - gripper_action：夹爪开合

    后续 PushT 会把 gripper 固定闭合，并把真正动作聚焦到 TCP pose。
    """

    arm_action: DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


# -----------------------------------------------------------------------------
# Observation 配置
# -----------------------------------------------------------------------------


@configclass
class ObservationsCfg:
    """观测配置。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略网络使用的观测。"""

        # Franka 关节位置
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)

        # Franka 关节速度
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        # cube 相对机器人根节点的位置
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)

        # 当前任务生成的目标位置
        target_object_position = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "object_pose"},
        )

        # 上一帧动作
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            # 调试阶段关闭观测噪声，先保证环境稳定
            self.enable_corruption = False

            # 把多个 observation term 拼成一个向量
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

    # 随机化 cube 初始位置
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.1, 0.1),
                "y": (-0.25, 0.25),
                "z": (0.0, 0.0),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg(
                "object",
                body_names="Object",
            ),
        },
    )


# -----------------------------------------------------------------------------
# Reward 配置
# -----------------------------------------------------------------------------


@configclass
class RewardsCfg:
    """奖励配置。

    当前暂时保留 Lift-Cube 奖励，只用于验证环境能跑。
    后续 PushT 会替换成：
    - TCP 靠近 T block
    - T block 靠近 goal
    - 成功重合奖励
    - 动作平滑惩罚
    """

    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": 0.1},
        weight=1.0,
    )

    lifting_object = RewTerm(
        func=mdp.object_is_lifted,
        params={"minimal_height": 0.04},
        weight=15.0,
    )

    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": 0.3,
            "minimal_height": 0.04,
            "command_name": "object_pose",
        },
        weight=16.0,
    )

    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={
            "std": 0.05,
            "minimal_height": 0.04,
            "command_name": "object_pose",
        },
        weight=5.0,
    )

    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-1e-4,
    )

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

    # cube 掉落到桌面以下时终止
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={
            "minimum_height": -0.05,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


# -----------------------------------------------------------------------------
# Curriculum 配置
# -----------------------------------------------------------------------------


@configclass
class CurriculumCfg:
    """课程学习配置。

    当前照搬 Lift-Cube，后续 PushT 可以删除或重写。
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
    """Isaac PushT 环境配置。

    当前版本：
    - Franka Panda
    - 桌子
    - cube
    - IK 末端绝对位姿控制
    - Lift-Cube 奖励和终止逻辑

    下一步：
    - 把 cube 替换为 T block
    - 加入 goal tee
    - 把 lift reward 替换成 push reward
    """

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

        # PhysX 参数，沿用 Lift-Cube 的稳定设置
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625

        # ---------------------------------------------------------------------
        # Franka 机器人
        # ---------------------------------------------------------------------

        # 使用高刚度 Franka 配置，IK 跟踪会更稳定。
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
                pos=[0.0, 0.0, 0.107],
            ),
        )

        # 夹爪动作。当前先保留，后续 PushT 会固定夹爪。
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        # Lift-Cube 的目标命令绑定在 panda_hand 上。
        # PushT 后面会改成 TCP / push rod。
        self.commands.object_pose.body_name = "panda_hand"

        # ---------------------------------------------------------------------
        # 当前操作物体：cube
        # ---------------------------------------------------------------------

        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0.0, 0.055],
                rot=[1.0, 0.0, 0.0, 0.0],
            ),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.8, 0.8, 0.8),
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
        # 末端 frame 传感器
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
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.1034],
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