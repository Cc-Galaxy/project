from util import *

METHOD_CONF = {
    'method_name': __file__.split('/')[-2],
    'gpu_id': 0,   # 模型训练时指定使用哪块GPU（如 .to('cuda:0')）。
    'seed': 2,     # 保证实验可复现，设置numpy/torch等的随机种子。
    'env_num': 2,  # 并行环境的数量，多进程采样时创建多少个环境进程（见 main.py）
    # ---------algo------------
    'lr': 2.5e-4,   # PPO 优化器的学习率和 epsilon。（如 torch.optim.Adam）。
    'eps': 1e-5,    # 优化器的epsilon参数。
    'use_gae': True, # 是否使用GAE（广义优势估计）。决定回报计算方式（见 sub_rollout_manager.py）。
    'gamma': 0.8,     # 折扣因子，未来奖励的折扣权重，PPO、GAE等都用到。
    'tau': 0.95,     # GAE的lambda参数。控制优势估计的偏差-方差权衡。
    'entropy_coef': 0.01,    # 熵损失系数。鼓励策略探索，PPO损失函数中的一项。
    'value_loss_coef': 0.1,  #价值损失系数。PPO损失函数中Critic部分的权重。
    'max_grad_norm': 0.5,    # 最大梯度范数。梯度裁剪，防止梯度爆炸。
    'use_clipped_value_loss': True,   # 是否使用裁剪的价值损失。用途：PPO算法的稳定性提升。
    'clip_param': 0.1,    # PPO 的裁剪参数。用途：PPO目标函数的裁剪范围。
    # ---------buffer------------
    'mini_batch_size': 400,   # 每个小批量的样本数。PPO训练时每次取多少数据（见 rollout_manager.py）。
    'buffer_replay_time': 2,  # 每个buffer重复利用的次数。每轮训练时，buffer会被采样多少次。
    # ----------train test-----------
    'train_iter': int(1e4),   # 训练迭代次数。
    'continue_train_start_iter_id': 0,  # 断点续训的起始迭代编号。从某一轮开始继续训练。
    'test_num': 50,    # 测试时采样的环境数量。评估模型时的采样次数。
    # ----------lr decay-----------
    'decay_rate': 0.9995,   # 学习率衰减系数。用途：每轮训练后学习率乘以该系数。
    'decay_start_iter_id': 3000,  # 开始衰减的迭代编号。达到该轮数后开始衰减学习率。
    # --------UGV setting-------------
    'ugv_obs_type': 'stops_net_obs',  # UGV观测类型。用途：决定UGV输入的观测结构。
    'ugv_obs_NN': 'GNN',   # UGV 观测使用的神经网络类型 (GNN)。
    'ugv_action_type': 'discrete', # UGV动作类型（连续/离散）。决定动作空间的实现方式。
    'ugv_move_type': 'discrete',   # UGV移动方式（连续/离散）。决定UGV移动的实现逻辑。
    'ugv_trace_type': 'stops_net',  # UGV的轨迹类型，如 'stops_net'，决定UGV在环境中的移动网络。
    # --------obs size-------------
    'uav_glb_obs4loc_obs_grid_size': 400,  # UAV全局观测图的分辨率。生成UAV观测时的栅格大小（见 obs_generator.py）。
    'uav_loc_obs_shape': 20,     # UAV 局部观测的形状和通道数。用途：UAV输入到神经网络的观测窗口大小。
    'uav_loc_obs_channel_num': 5,  # UAV观测的通道数。用途：如5通道，分别表示障碍物、道路、POI等
    # --------action-------------
    'uav_action_dim': 2,  # UAV动作的维度。 用途：如2维，表示二维平面上的动作。
    # --------network-------------
    'hidden_size': 256,    # 网络隐藏层大小。用途：定义MLP/GNN等网络的隐藏层神经元数。
    # --------reward-------------
    'ugv_max_positive_reward': 10.0, # UGV正向奖励的最大值。奖励裁剪，防止奖励过大。
    'ugv_positive_factor': 3.0,  # UGV正向奖励的放大系数。奖励函数中的权重。
    'ugv_penalty_factor': 0.1,   # UGV惩罚项系数。奖励函数中碰撞等负面事件的惩罚权重。
    'uav_max_positive_reward': 10.0,  # UAV正向奖励的最大值。
    'uav_positive_factor': 3.0,       # UAV正向奖励的放大系数。
    'uav_penalty_factor': 0.1,        # UAV惩罚项系数。
    # --------GCN-------------
    'dsp_q': 5,      # MC-GCN 中用于计算结构相关性的距离阈值。
    'stop_size': 3,  # 停靠点特征的维度。GNN输入特征的维度。
    'stop_hidden_size': 8,   # 停靠点隐藏层大小。GNN隐藏层神经元数。
    'GNN_layer_num': 3,  #  GCN 中图神经网络的层数。用途：图神经网络的深度。
    # --------Comm-------------
    'Comm_layer_num': 3,  # 通信网络的层数。
    'g_u_s_tilde_factor': 0.001,    # E-Comm 中几何特征更新的缩放因子。用途：E-Comm中，几何特征的更新幅度。
}
# 这些参数通过 get_global_dict_value('method_conf') 在各个模块中被读取和使用，控制了训练流程、网络结构、奖励设计、观测生成、并行采样等各个环节。