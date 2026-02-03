

# MuJoCo RL Starter: Unitree Go1 奔跑训练 🐕🤖

这是一个基于 **MuJoCo** 物理引擎和 **Stable Baselines 3 (SB3)** 的强化学习（Reinforcement Learning, RL）入门项目。

项目的目标是训练一只 **Unitree Go1** 四足机器人，使其学会在平地上尽可能快地向前奔跑。本项目代码结构简洁，专门为学习 RL 流程和 MuJoCo Python 接口（bindings）而设计。

## 📂 项目结构

```text
mujoco_rl_go1/
├── models/
│   └── unitree_go1/       # [重要] 需自行下载 Menagerie 模型文件放入此处
├── src/
│   ├── __init__.py
│   ├── go1_env.py         # 核心环境：定义观测、动作和奖励函数
│   ├── train.py           # 训练脚本：使用 PPO 算法进行训练
│   └── play.py            # 推理脚本：加载模型并渲染可视化
├── requirements.txt       # Python 依赖库
└── README.md              # 项目说明文档
```


## 🛠️ 安装与配置

### 1. 环境准备

建议使用 Python 3.8 或更高版本。首先安装项目依赖：

```bash
pip install -r requirements.txt

```

### 2. 下载模型文件 (关键步骤)

由于版权和文件大小原因，本项目未包含机器人的原始 XML 模型文件。你需要从 Google DeepMind 的仓库中下载：

1. 访问 GitHub: [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1)
2. 下载 `unitree_go1` 文件夹。
3. 将该文件夹放置在本项目 `models/` 目录下。
4. 确认路径存在：`models/unitree_go1/scene.xml`

## 🚀 如何运行

### 第一步：训练模型 (Training)

运行训练脚本，开始训练智能体。

```bash
cd src
python train.py

```

* **说明**: 默认设置下，训练日志会保存在 `go1_tensorboard/` 文件夹中。训练约 10 万步 (timesteps) 后，你会在根目录看到生成的模型文件 `go1_ppo_model.zip`。

### 第二步：可视化/测试 (Inference)

训练完成后，运行演示脚本来查看机器狗的表现。

```bash
cd src
python play.py

```

* **说明**: 这将弹出一个 MuJoCo 被动查看器窗口，展示机器狗根据训练好的策略进行的动作。

## 🧠 核心逻辑说明

本项目自定义了一个符合 Gymnasium 接口的环境 (`Go1Env`)，具体细节如下：

### 1. 观测空间 (Observation Space)

输入神经网络的状态向量 (Size: 30)，包含：

* **关节角度 (qpos)**: 忽略了全局 XYZ 坐标，保留了相对姿态。
* **关节速度 (qvel)**: 各个关节的转动速度。

### 2. 动作空间 (Action Space)

输出向量 (Size: 12)，对应 Go1 的 12 个电机关节。数值范围归一化为 `[-1, 1]`，在环境中会被映射到真实的扭矩范围。

### 3. 奖励函数 (Reward Function)

机器人的目标是最大化以下奖励：

* `+` **前进速度奖励**: 鼓励向 X 轴正方向移动。
* `+` **存活奖励**: 只要不摔倒，每一步都给分。
* `-` **能量惩罚**: 惩罚过大的动作输出（避免剧烈抖动）。
* `-` **摔倒惩罚**: 如果躯干高度过低或过高，结束回合并不予扣分。

## 📝 进阶学习路线 (To-Do)

如果你想继续深入，建议尝试以下挑战：

1. **观察 TensorBoard**: 运行 `tensorboard --logdir src/go1_tensorboard/` 查看奖励曲线的变化。
2. **修改奖励函数**: 尝试加入“关节平滑度”奖励，让机器狗跑得更自然。
3. **加入地形**: 修改 XML 文件或在代码中动态生成崎岖地形，增加训练难度。
4. **更换算法**: 尝试将 `train.py` 中的 `PPO` 换成 `SAC` 或 `TD3` (注意 SAC 比较消耗显存)。

## 📚 参考资料

* [MuJoCo Documentation](https://mujoco.readthedocs.io/en/latest/python.html)
* [Stable Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
* [Gymnasium Docs](https://gymnasium.farama.org/)

---

*Created for learning purposes.*

```
