import gymnasium as gym
import mujoco
import numpy as np
import os
from gymnasium import spaces

class Go1Env(gym.Env):
    """
    自定义 Unitree Go1 强化学习环境
    任务：让机器狗尽可能快地向 X 轴正方向移动
    """
    def __init__(self, render_mode=None):
        super().__init__()
        
        # 1. 加载模型
        model_path = os.path.join(os.path.dirname(__file__), "../models/unitree_go1/scene.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # 2. 定义动作空间 (Action Space)
        # Go1 有 12 个关节 (FR, FL, RR, RL legs * 3 joints)
        # 我们将动作范围归一化到 [-1, 1]
        self.n_actions = 12
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.n_actions,), dtype=np.float32)
        
        # 3. 定义观测空间 (Observation Space)
        # 包含：关节角度(qpos), 关节速度(qvel), 躯干朝向等
        # 简单起见，我们取前 30 个核心状态维度
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(30,), dtype=np.float32)
        
        # 渲染设置
        self.render_mode = render_mode
        self.viewer = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 重置物理状态
        mujoco.mj_resetData(self.model, self.data)
        
        # 添加一点随机噪声，防止过拟合
        self.data.qpos[7:] += np.random.uniform(-0.05, 0.05, size=len(self.data.qpos)-7)
        mujoco.mj_forward(self.model, self.data)
        
        return self._get_obs(), {}

    def step(self, action):
        # 1. 执行动作
        # 将 [-1, 1] 的动作缩放到机器人的扭矩范围 (假设最大扭矩 30Nm，这里做一个简化缩放)
        ctrl_scale = 30.0 
        self.data.ctrl[:] = action * ctrl_scale
        
        # 物理步进 (通常 RL 每步对应多次物理仿真步以保持稳定)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
            
        # 2. 获取观测
        obs = self._get_obs()
        
        # 3. 计算奖励 (Reward Engineering)
        # 奖励 = 前进速度 + 存活奖励 - 控制惩罚
        x_velocity = self.data.qvel[0] # 躯干在 x 轴的速度
        ctrl_cost = 0.01 * np.sum(np.square(action)) # 惩罚剧烈动作
        reward = x_velocity - ctrl_cost + 1.0 # +1 是活着就给分
        
        # 4. 判断结束条件 (Done)
        # 如果身体太低(摔倒)或太高(飞了)，就结束
        height = self.data.qpos[2]
        terminated = False
        if height < 0.15 or height > 0.6: # Go1 站立高度约 0.3-0.4m
            terminated = True
            reward -= 10.0 # 摔倒惩罚
            
        truncated = False # 用于时间限制，由外部 Wrapper 处理
        
        # 渲染 (如果是 human 模式)
        if self.render_mode == "human":
            self._render_frame()
            
        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        # 拼接 qpos (位置) 和 qvel (速度)
        # qpos[0:3] 是全局位置(x,y,z)，RL通常不需要绝对坐标，所以从 qpos[3:] 开始取
        # 注意：这里简化处理，实际工程中通常会加入 IMU 数据
        obs = np.concatenate([
            self.data.qpos[3:18], # 关节角度 + 姿态
            self.data.qvel[:15]   # 关节速度
        ]).flatten()
        
        # 裁剪到定义的大小
        return obs[:30].astype(np.float32)

    def _render_frame(self):
        if self.viewer is None:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data)
        self.viewer.sync()
        
    def close(self):
        if self.viewer is not None:
            self.viewer.close()
