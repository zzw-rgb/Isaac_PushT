import math
import os
import sys

import torch
import numpy as np

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
import isaaclab.utils.math as math_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DeviceBase, DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.openxr import XrCfg
from isaaclab.devices.openxr.openxr_device import OpenXRDeviceCfg
from isaaclab.devices.openxr.retargeters.manipulator.gripper_retargeter import GripperRetargeterCfg
from isaaclab.devices.openxr.retargeters.manipulator.se3_rel_retargeter import Se3RelRetargeterCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg, TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG


# 导入自定义 MDP
# mdp_custom 中包含自定义观测、奖励、初始化和成功判断函数。
BASE_DIR = os.path.dirname(__file__)
sys.path.append(BASE_DIR)
from .mdp import mdp_custom


##
# Constants - 重要参数提取
##
# 场景布局
# 定义地面、桌子和任务工作区的初始位置。
GROUND_POS = (0, 0, -1.05)
TABLE_POS = (0.5, 0, 0)
TABLE_ROT = (0.707, 0, 0, 0.707)
WORKSPACE_SIZE = (0.4, 0.5, 0.001)
WORKSPACE_POS = (0.5, 0.0, -0.0015)

# 机器人推杆 (Push Stick) 参数
# 推杆挂载在 Franka 末端，用于接触并推动 T 块。
STICK_RADIUS = 0.005
STICK_HEIGHT = 0.30
STICK_OFFSET_Z = 0.18  # 相对于 panda_hand 的局部偏移
TCP_BALL_RADIUS = 0.005
TCP_BALL_OFFSET_Z = STICK_HEIGHT / 2  # 相对于 stick_geometry 的局部偏移

# 控制中心 (TCP) 偏移量
# TCP 位于推杆末端的小球位置，用于 IK 控制和观测。
TCP_OFFSET_Z = STICK_OFFSET_Z + TCP_BALL_OFFSET_Z

# 任务物体 (T-Block)
# T 块是需要被机械臂推到目标区域的刚体。
T_BLOCK_POS = (0.5, 0, 0.05)

# T 块 reset 时的位置和角度随机范围。
T_BLOCK_RANDOM_X = (-0.02, 0.02)
T_BLOCK_RANDOM_Y = (-0.02, 0.02)
T_BLOCK_RANDOM_YAW = math.pi / 8

# 目标区域 (Goal Tee)
# goal_tee 是目标 T 区域，不参与碰撞，只用于可视化和成功判断。
GOAL_TEE_POS = (0.5, 0, -0.001)
GOAL_TEE_YAW = -45.0
GOAL_TEE_ROT = math_utils.quat_from_euler_xyz(
    torch.tensor([0.0]), 
    torch.tensor([0.0]), 
    torch.tensor([GOAL_TEE_YAW * math.pi / 180.0])
)[0].tolist()

# 机器人默认关节角
# reset 时将 Franka 初始化到该姿态。
DEFAULT_JOINT_POSE = [0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0., 0.]


# 相机配置
# wrist D435i 和 top camera 都只输出 224x224 RGB 图像，保持策略输入不变。
CAMERA_WIDTH = 224
CAMERA_HEIGHT = 224

CAMERA_YAW_DEG = 90.0

# 腕部 D435i 相机安装在 panda_hand 附近。
FRONT_WRIST_CAMERA_POS = (0.05, 0.0, 0)
FRONT_WRIST_CAMERA_ROT = math_utils.quat_from_euler_xyz(
    torch.tensor([0.0]), 
    torch.tensor([0.0]), 
    torch.tensor([CAMERA_YAW_DEG * math.pi / 180.0])
)[0].tolist()

# rsd455.usd 的镜头/光轴在模型局部 +X，模型 +Z 是画面上方向。
# 这里把外观模型对齐到 wrist tiled camera 的 ROS 安装姿态：光轴为 panda_hand 局部 +Z。
FRONT_WRIST_CAMERA_VISUAL_ROT = math_utils.quat_from_euler_xyz(
    torch.tensor([math.pi]),
    torch.tensor([-math.pi / 2.0]),
    torch.tensor([0.0]),
)[0].tolist()

# D435i 的 RGB 风格相机内参，由 320×240 的 RealSense 图像流适配到 224×224 的张量输入尺寸。
D435I_RGB_FOCAL_PX = 229.8 * CAMERA_WIDTH / 320.0
D435I_RGB_INTRINSIC_MATRIX = [
    D435I_RGB_FOCAL_PX, 0.0, CAMERA_WIDTH * 0.5,
    0.0, D435I_RGB_FOCAL_PX, CAMERA_HEIGHT * 0.5,
    0.0, 0.0, 1.0,
]

# 场景固定顶视相机
# 用于从上方观察 PushT 任务区域。
TOP_CAMERA_POS = (0.85705, 0.0, 0.58672)
TOP_CAMERA_ROT = math_utils.quat_from_euler_xyz(
    torch.tensor([37 * math.pi / 180.0]), # 对应面板中的Y
    torch.tensor([0]),                    # 对应面板中的X
    torch.tensor([90 * math.pi / 180.0]), # 对应面板中的Z + opengl 约定 == 可以快速的写相机
)[0].tolist()


##
# Scene definition (场景定义)
##
@configclass
class IsaacPushtSceneCfg(InteractiveSceneCfg):
    """Configuration for PushT scene."""

    # ground plane
    # 地面平面，主要用于支撑桌面和提供场景基准。
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=GROUND_POS),
        spawn=GroundPlaneCfg(),
    )

    # lights
    # 场景环境光，保证相机视角下物体可见。
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    # Table
    # 加载 Isaac Nucleus 中的实验桌模型。
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_POS, rot=TABLE_ROT),
        spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )

    # Workspace
    # 工作区只做可视化，不参与碰撞。
    workspace = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workspace",
        spawn=sim_utils.CuboidCfg(
            size=WORKSPACE_SIZE, 
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)), # 灰色
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False), # 不参与碰撞
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=WORKSPACE_POS, 
        ),
    )

    # Robot
    # 使用高刚度版本的 Franka 配置，使推动过程更稳定。
    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Push stick
    # 把圆柱推杆挂载到 panda_hand 下，使其跟随机械臂末端运动。
    push_stick = AssetBaseCfg(
        # 把圆柱体生成为机械臂末端连杆（panda_hand）的子节点，物理引擎会自动把它当成机械臂末端的一部分，带着它一起运动，并且一起计算碰撞！
        # 路径写在 panda_hand 之下，它就天然变成了手的一部分
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/stick_geometry",
        spawn=sim_utils.CylinderCfg(
            radius=STICK_RADIUS,
            height=STICK_HEIGHT,
            axis="Z",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9)),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, STICK_OFFSET_Z), 
        ),
    )

    # TCP ball
    # 推杆末端小球，用于标记真实控制点 TCP。
    tcp_ball = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/stick_geometry/tcp_ball",
        spawn=sim_utils.SphereCfg(
            radius=TCP_BALL_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.01, 0.01, 0.01)), 
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, TCP_BALL_OFFSET_Z), 
        ),
    )

    # T-block
    # 任务物体，加载自定义 USD，并开启碰撞。
    t_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TBlock",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{BASE_DIR}/assets/t_block.usd",
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=T_BLOCK_POS),
    )
    
    # Goal tee
    # 目标 T 区域，不参与碰撞，作为成功判断和可视化目标。
    goal_tee: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/GoalTee",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{BASE_DIR}/assets/goal_tee.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=GOAL_TEE_POS,
            rot=GOAL_TEE_ROT
        ),
    )

    # Wrist-mounted D435i camera
    # 安装在机械臂末端的 D435i；这里只启用 RGB，不启用 depth 数据。
    front_wrist_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/d435i_wrist_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=FRONT_WRIST_CAMERA_POS, 
            rot=FRONT_WRIST_CAMERA_ROT,
            convention="ros",
        ),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=D435I_RGB_INTRINSIC_MATRIX,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            focus_distance=400.0,
            clipping_range=(0.1, 1.0e5)
        ),
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        data_types=["rgb"],
        update_period=0,
    )

    # Wrist camera visual
    # 只替换外观模型；实际图像仍由上面的 RGB tiled camera 输出。
    front_wrist_camera_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/front_wrist_camera_visual",
        spawn=UsdFileCfg(
            usd_path=f"{BASE_DIR}/assets/rsd455.usd",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.35), roughness=0.8),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=FRONT_WRIST_CAMERA_POS, 
            rot=FRONT_WRIST_CAMERA_VISUAL_ROT
        ),
    )

    # Top camera
    # 固定顶视相机，用于观察整个桌面任务区域。
    top_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/top_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=TOP_CAMERA_POS,
            rot=TOP_CAMERA_ROT,
            convention="opengl",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            vertical_aperture=15.2908,
            clipping_range=(0.1, 1.0e5)
        ),
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        data_types=["rgb"],
        update_period=0,
    )

    # Top camera visual
    # 用蓝色小方块表示顶视相机的位置。
    top_camera_visual = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/top_camera_visual",
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.02, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.4, 1.0)),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=TOP_CAMERA_POS,
            rot=TOP_CAMERA_ROT,
        ),
    )


##
# MDP settings (MDP 设置)
##
@configclass
class ObservationsCfg:
    """定义策略网络的观测输入"""

    @configclass
    class PolicyCfg(ObsGroup):
        # T 块位姿
        # 作为策略输入，告诉网络当前被推动物体在哪里。
        obj_pose = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("t_block")})

        # 目标位姿
        # 作为策略输入，告诉网络目标区域在哪里。
        goal_pos = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("goal_tee")})

        # 机械臂 TCP 末端位姿
        # 使用 mdp_custom 中的 tcp_pose_w，从 FrameTransformer 里提取 TCP。
        tcp_pose = ObsTerm(
            func=mdp_custom.tcp_pose_w, 
            params={"sensor_cfg": SceneEntityCfg("tfs")}
        )

        # 上一步动作
        # 有助于策略感知控制历史，减少动作抖动。
        actions = ObsTerm(func=mdp.last_action)
        
        def __post_init__(self):
            # 不加入观测噪声，并将所有观测项拼接成一个向量。
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    """定义动作空间：由于是 PushT，使用末端执行器 (EE) 空间控制最合适"""

    # Arm action
    # 使用差分逆运动学控制 Franka 末端位姿。
    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand", # 必须使用机器人原生的连杆名称
        controller=DifferentialIKControllerCfg(
            command_type="pose", 
            use_relative_mode=False, # 要用绝对位置控制 采数据 回放数据 更加精准一致
            ik_method="dls",
        ),
        scale=1.0, # 绝对位姿命令不再做动作缩放，避免回放/采集语义不一致
        # 通过 offset 将控制中心放置在 tcp_ball 的位置。
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, TCP_OFFSET_Z)),
    )

    # Gripper action
    # PushT 不需要夹爪开合，所以开合命令都固定为 0。
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.0}, # not 0.04
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class RewardsCfg:
    """组合我们在 mdp_custom 中写的奖励函数"""

    # TCP proximity reward
    # 鼓励机械臂 TCP 靠近 T 块，为接触推动做准备。
    tcp_prox_reward = RewTerm(
        func=mdp_custom.tcp_proximity_reward,
        weight=1.0,
        params={
            "tcp_cfg": SceneEntityCfg("tfs"), # 指向 tf 传感器
            "tee_cfg": SceneEntityCfg("t_block")
        }
    )

    # Distance reward
    # 鼓励 T 块靠近目标 T 区域。
    dist_reward = RewTerm(
        func=mdp_custom.tee_distance_reward,
        weight=1.0,
        params={
            "tee_cfg": SceneEntityCfg("t_block"),
            "goal_cfg": SceneEntityCfg("goal_tee")
        }
    )
     

@configclass
class EventCfg:
    """回合初始化与重置时的随机化逻辑"""

    # 初始化 Franka 默认关节角。
    init_franka_arm_pose = EventTerm(
        func=mdp_custom.set_default_joint_pose,
        mode="reset",
        params={
            "default_pose": DEFAULT_JOINT_POSE,
        },
    )
    
    # 随机关节状态。
    # std 当前为 0，表示暂时不加入实际扰动。
    randomize_franka_joint_state = EventTerm(
        func=mdp_custom.randomize_joint_by_gaussian_offset,
        mode="reset",
        params={
            "mean": 0.0,
            "std": 0.00,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    
    # 随机化 T 块初始位置和 yaw 角。
    randomize_t_block = EventTerm(
        func=mdp.reset_root_state_uniform, 
        mode="reset", 
        params={
            "asset_cfg": SceneEntityCfg("t_block"),
            "pose_range": {
                "x": T_BLOCK_RANDOM_X, 
                "y": T_BLOCK_RANDOM_Y, 
                "yaw": (0.0, T_BLOCK_RANDOM_YAW),
                # 其他坐标轴（比如 z, roll, pitch）将默认保持初始状态
            }, 
            "velocity_range": {
                # 空字典表示不随机化速度，直接清零
            }, 
        },
    )


@configclass
class TerminationsCfg:
    """回合终止条件"""

    # Timeout
    # 达到最大回合时间后终止。
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # T-block dropping
    # 如果 T 块掉到桌面以下，则终止当前回合。
    t_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={
            "minimum_height": -0.05,
            "asset_cfg": SceneEntityCfg("t_block")
        }
    )
    
    # Success
    # 使用 mdp_custom 中的 mask overlap 方法判断是否成功推入目标区域。
    success = DoneTerm(
        func=mdp_custom.success_termination,
        params={
            "tee_cfg": SceneEntityCfg("t_block"), 
            "goal_cfg": SceneEntityCfg("goal_tee"),
        }
    )


##
# Environment configuration (环境配置)
##
@configclass
class IsaacPushtEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    # 创建 4096 个并行环境，用于大规模强化学习训练。
    scene: IsaacPushtSceneCfg = IsaacPushtSceneCfg(num_envs=4096, env_spacing=2.5)

    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # XR settings
    # 设置 XR/遥操作坐标锚点。anchor_rotation_custom_func 须为命名函数，避免 Hydra 无法解析 lambda。
    xr: XrCfg = XrCfg(
        anchor_pos=(-0.1, -0.5, -1.05),
        anchor_rot=(0.866, 0, 0, -0.5),
        anchor_rotation_custom_func=mdp_custom._xr_default_anchor_rotation,
    )

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""

        # general settings
        # decimation=2 表示每 2 个仿真步执行一次策略动作。
        self.decimation = 2
        self.episode_length_s = 5

        # viewer settings
        # 设置默认观察视角。
        self.viewer.eye = (4.0, 0.0, 2.0)

        # simulation settings
        # 仿真频率为 50 Hz，渲染间隔与 decimation 保持一致。
        self.sim.dt = 1 / 50
        self.sim.render_interval = self.decimation

        # randomization settings
        # 固定随机种子，保证实验可复现。
        self.seed = 0

        # FrameTransformer
        # 创建 TCP 坐标系，用于观测和奖励函数读取末端控制点。
        marker_cfg = FRAME_MARKER_CFG.copy() # type: ignore
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.tfs = FrameTransformerCfg( # type: ignore
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                # 下面几个 frame 暂时不用，保留用于后续调试或可视化。
                # FrameTransformerCfg.FrameCfg(
                #     prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                #     name="end_effector",
                #     offset=OffsetCfg(
                #         pos=[0.0, 0.0, 0.1034],
                #     ),
                # ),
                # FrameTransformerCfg.FrameCfg(
                #     prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
                #     name="tool_rightfinger",
                #     offset=OffsetCfg(
                #         pos=(0.0, 0.0, 0.046),
                #     ),
                # ),
                # FrameTransformerCfg.FrameCfg(
                #     prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
                #     name="tool_leftfinger",
                #     offset=OffsetCfg(
                #         pos=(0.0, 0.0, 0.046),
                #     ),
                # ),

                # TCP frame
                # 挂载在 panda_hand 上，但通过 offset 移动到推杆末端。
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand", # 挂载在 panda_hand 上
                    name="tcp",
                    offset=OffsetCfg(
                        pos=(0.0, 0.0, TCP_OFFSET_Z), 
                    ),
                ),
            ],
        )
        
        # Teleoperation devices
        # 设置遥操作设备，这里当前启用键盘控制。
        self.teleop_devices = DevicesCfg(
            devices={
                # OpenXR 手部追踪暂时注释掉，后续可用于 VR/手势遥操作。
                # "handtracking": OpenXRDeviceCfg(
                #     retargeters=[
                #         Se3RelRetargeterCfg(
                #             bound_hand=DeviceBase.TrackingTarget.HAND_RIGHT,
                #             zero_out_xy_rotation=True,
                #             use_wrist_rotation=False,
                #             use_wrist_position=True,
                #             delta_pos_scale_factor=10.0,
                #             delta_rot_scale_factor=10.0,
                #             sim_device=self.sim.device,
                #         ),
                #         GripperRetargeterCfg(
                #             bound_hand=DeviceBase.TrackingTarget.HAND_RIGHT, sim_device=self.sim.device
                #         ),
                #     ],
                #     sim_device=self.sim.device,
                #     xr_cfg=self.xr,
                # ),

                # Keyboard teleop
                # 使用键盘控制末端 SE(3) 位姿变化。
                "keyboard": Se3KeyboardCfg(
                    pos_sensitivity=0.05,
                    rot_sensitivity=0.05,
                    sim_device=self.sim.device,
                ),
            }
        )


@configclass
class IsaacPushtEnvCfg_PLAY(IsaacPushtEnvCfg):
    """用于 GUI 回放和调试的轻量配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

        # 当前策略只使用状态观测。GUI 回放时关闭 tiled camera 传感器，
        # 避免交互模式下生成额外 render product 导致窗口卡顿或显存爆掉。
        self.scene.front_wrist_camera = None
        self.scene.top_camera = None
