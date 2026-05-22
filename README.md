# Isaac PushT

这是一个 Isaac Lab external extension 形式的 PushT 任务：Franka 机械臂末端挂载推杆，把桌面上的 T 形块推到目标 T 区域。

当前 RL 策略输入是状态量，不是图像。完整训练任务里保留腕部 D435i 风格 RGB 相机和顶视 RGB 相机，后续可继续扩展视觉策略或数据采集。

## 先进入环境

下面所有命令都从本仓库根目录执行：

```bash
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate Isaac_PushT
cd /home/ubuntu/EmbodiedAI/Isaac_PushT
```

不要直接用 `python scripts/...` 跑 Isaac Lab 脚本，要通过 Isaac Lab 的启动脚本：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p <script.py> <args>
```

## 安装

第一次使用或改了 extension 元信息后执行：

```bash
python -m pip install -e source/Isaac_PushT
```

确认 editable 安装位置：

```bash
python -m pip show Isaac_PushT
```

## 任务 ID

| 任务 | 用途 |
| --- | --- |
| `Isaac-Pusht-v0` | 训练 / 完整场景，默认并行环境较多，包含相机配置。 |
| `Isaac-Pusht-Play-v0` | GUI 回放 / 调试，默认 1 个环境，关闭 tiled camera 传感器减轻渲染压力。 |

## 检查脚本参数

这些命令只打印帮助，不会启动仿真：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/train.py --help
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/play.py --help
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/zero_agent.py --help
```

## 环境冒烟测试

这个命令会启动一个 headless 环境并持续运行。看到 observation/action space 打印出来后，用 `Ctrl+C` 停止即可。

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/zero_agent.py \
  --task Isaac-Pusht-Play-v0 \
  --num_envs 1 \
  --headless
```

完整训练环境的随机动作测试：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/random_agent.py \
  --task Isaac-Pusht-v0 \
  --num_envs 1 \
  --headless
```

## 训练

调试时先用少量环境：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/train.py \
  --task Isaac-Pusht-v0 \
  --num_envs 8 \
  --max_iterations 500 \
  --headless \
  --device cuda:0
```

恢复训练：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/train.py \
  --task Isaac-Pusht-v0 \
  --num_envs 8 \
  --max_iterations 500 \
  --checkpoint logs/skrl/pusht/<run>/checkpoints/<checkpoint>.pt \
  --headless \
  --device cuda:0
```

checkpoint 默认写到：

```text
logs/skrl/pusht/<timestamp>_ppo_torch/checkpoints/
```

可以用下面命令查已有 checkpoint：

```bash
find logs/skrl/pusht -path "*/checkpoints/*.pt" -print
```

## 回放

只想打开界面看环境，不需要 checkpoint，用 zero agent：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/zero_agent.py \
  --task Isaac-Pusht-Play-v0 \
  --num_envs 1 \
  --device cuda:0
```

要回放训练好的策略，必须先有 checkpoint。先查看真实 checkpoint 路径：

```bash
find logs/skrl/pusht -path "*/checkpoints/*.pt" -print
```

然后把下面命令里的 `<run>` 和 `<checkpoint>` 换成真实目录名和文件名。GUI 回放不要加 `--headless`：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \
  --task Isaac-Pusht-Play-v0 \
  --num_envs 1 \
  --checkpoint logs/skrl/pusht/<run>/checkpoints/<checkpoint>.pt \
  --real-time \
  --device cuda:0
```

录制回放视频：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/skrl/play.py \
  --task Isaac-Pusht-Play-v0 \
  --num_envs 1 \
  --checkpoint logs/skrl/pusht/<run>/checkpoints/<checkpoint>.pt \
  --video \
  --video_length 200 \
  --headless \
  --device cuda:0
```

## 主要文件

```text
source/Isaac_PushT/Isaac_PushT/tasks/manager_based/isaac_pusht/
├── __init__.py              # Gym 任务注册
├── pusht_env_cfg.py         # 场景、MDP、相机、Play 配置
├── mdp/mdp_custom.py        # 自定义观测、奖励、reset、成功判定
├── assets/                  # t_block.usd / goal_tee.usd
└── agents/skrl_ppo_cfg.yaml # PPO 配置

scripts/
├── skrl/train.py
├── skrl/play.py
├── zero_agent.py
└── random_agent.py
```

## 常见问题

### `No module named isaaclab`

没有激活 `Isaac_PushT` conda 环境，或者没有通过 `isaaclab.sh -p` 启动。

### `No module named pxr`

不要用普通 `python` 直接 import / 运行 Isaac Lab 环境。运行仿真脚本必须用：

```bash
/home/ubuntu/EmbodiedAI/IsaacLab/isaaclab.sh -p scripts/zero_agent.py \
  --task Isaac-Pusht-Play-v0 \
  --num_envs 1 \
  --headless
```

### play 不显示界面

使用 `Isaac-Pusht-Play-v0`，并且不要加 `--headless`。如果是在远程服务器上，还需要确认当前会话有可用显示或使用 Isaac Sim livestream。

### camera / `enable_cameras` 报错

仓库里的 `scripts/skrl/train.py`、`scripts/skrl/play.py`、`scripts/zero_agent.py` 和 `scripts/random_agent.py` 已经在启动 App 前设置了 `args_cli.enable_cameras = True`。

### GoalTee negative mass / inertia warning

goal tee 目前只是无碰撞目标可视化对象，这个 warning 不影响当前训练和回放。
