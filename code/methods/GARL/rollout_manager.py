from util import *

# 主进程用于整合从所有子进程收集到的经验。
# 定义采样数据管理器类，用于汇总和管理所有环境进程采集到的采样数据，为后续神经网络训练做准备。
class RolloutManager:
    def __init__(self, rollout_element_name_list):
        # 读取各种配置。
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        #  保存采样数据的字段名列表（如'obs_X_B_u_s', 'action_s'等）
        self.rollout_element_name_list = rollout_element_name_list
        # 调用 reset() 初始化数据缓冲区。
        self.reset()

    def reset(self):
        # ■管理一个字典 buffer_dict，每个字段名对应一个空列表，存储一个训练迭代周期内所有智能体（UGV 或 UAV 分开管理）的轨迹数据，如观测、动作、价值、回报等。
        self.buffer_dict = {}
        for rollout_element_name in self.rollout_element_name_list:
            self.buffer_dict[rollout_element_name] = []
    # 将每个子进程/智能体采集到的子序列数据（sub_episode_buffer_list）追加到主缓冲区。
    # 这里的 sub_episode_buffer_list 就是 sub_rollout_manager.py 里 SubRollout 采集到的数据。
    def append_episodes_data(self, sub_episode_buffer_list):
        for sub_episode_buffer in sub_episode_buffer_list:
            for rollout_element_name in self.rollout_element_name_list:
                self.buffer_dict[rollout_element_name].extend(sub_episode_buffer[rollout_element_name])
    # 小批量生成器（minibatch_generator） 从收集到的数据中生成 PPO 算法更新所需的 mini-batch。（用于生成训练用的小批量数据）
    # advantage_s：优势函数数组（PPO等算法需要）。role：指定是UGV网络还是UAV网络，决定返回哪些字段。
    def minibatch_generator(self, advantage_s, role=None):
        # 采样数据的总步数（即总样本数），以动作序列长度为准。
        N = len(self.buffer_dict['action_s'])
        # 创建一个批量采样器（PyTorch工具），用于随机打乱并分批采样索引。mini_batch_size：每个小批量的样本数。drop_last=False：最后一批不够也会返回。
        sampler = BatchSampler(SubsetRandomSampler(range(N)), self.method_conf['mini_batch_size'], drop_last=False)
        # 创建一个字典 batch_dict，用于存放所有采样数据的张量版本。
        batch_dict = {}
        # 遍历所有采样字段名：
        for rollout_element_name in self.rollout_element_name_list:
            # 如果是 action_log_prob_s，重命名为 old_action_log_prob_s（PPO算法需要“旧策略概率”）。
            if rollout_element_name == 'action_log_prob_s':
                new_rollout_element_name = 'old_' + rollout_element_name
            # 其余字段名保持不变。
            else:
                new_rollout_element_name = rollout_element_name
            # 将每个字段的数据转为numpy数组，再转为torch张量，便于后续神经网络训练。
            batch_dict[new_rollout_element_name] = torch.tensor(
                np.array(self.buffer_dict[rollout_element_name], dtype=np.float32),
                dtype=torch.float32)
        # 将优势函数也转为torch张量，加入到 batch_dict。
        batch_dict['adv_targ_s'] = torch.tensor(advantage_s, dtype=torch.float32)
        # 遍历每个小批量的索引（indices是一个索引列表）。
        for indices in sampler:
            # 如果是UGV网络，提取所有与UGV相关的观测、动作、值、回报、概率、优势等字段的小批量数据。用indices索引，得到本批次的数据。
            # yield 返回一个元组，包含所有需要的训练输入。
            if role == 'UGV_Network':
                obs_X_B_u_mini_batch = batch_dict['obs_X_B_u_s'][indices]
                obs_S_u_mini_batch = batch_dict['obs_S_u_s'][indices]
                obs_u_stopid_vector_mini_batch = batch_dict['obs_u_stopid_vector_s'][indices]
                obs_neighbor_stopids_vector_mini_batch = batch_dict['obs_neighbor_stopids_vector_s'][indices]
                obs_LMatrix_mini_batch = batch_dict['obs_LMatrix_s'][indices]
                obs_action_mask_mini_batch = batch_dict['obs_action_mask_s'][indices]
                obs_u_x_mini_batch = batch_dict['obs_u_x_s'][indices]
                msg_H_neighbor_ls_mini_batch = batch_dict['msg_H_neighbor_ls_s'][indices]
                msg_G_neighbor_ls_mini_batch = batch_dict['msg_G_neighbor_ls_s'][indices]

                action_mini_batch = batch_dict['action_s'][indices]
                value_mini_batch = batch_dict['value_s'][indices]
                return_mini_batch = batch_dict['return_s'][indices]
                old_action_log_prob_mini_batch = batch_dict['old_action_log_prob_s'][indices]
                adv_targ_mini_batch = batch_dict['adv_targ_s'][indices]
                yield obs_X_B_u_mini_batch, obs_S_u_mini_batch, obs_u_stopid_vector_mini_batch, \
                      obs_neighbor_stopids_vector_mini_batch, obs_LMatrix_mini_batch, obs_action_mask_mini_batch, \
                      obs_u_x_mini_batch, msg_H_neighbor_ls_mini_batch, msg_G_neighbor_ls_mini_batch, \
                      action_mini_batch, value_mini_batch, return_mini_batch, \
                      old_action_log_prob_mini_batch, adv_targ_mini_batch
            # 如果是UAV网络，提取UAV相关的观测、动作、值、回报、概率、优势等字段的小批量数据。yield 返回一个元组，包含所有需要的训练输入。
            elif role == 'UAV_Network':
                loc_obs_mini_batch = batch_dict['loc_obs_s'][indices]
                action_mini_batch = batch_dict['action_s'][indices]
                value_mini_batch = batch_dict['value_s'][indices]
                return_mini_batch = batch_dict['return_s'][indices]
                old_action_log_prob_mini_batch = batch_dict['old_action_log_prob_s'][indices]
                adv_targ_mini_batch = batch_dict['adv_targ_s'][indices]
                yield loc_obs_mini_batch, action_mini_batch, value_mini_batch, return_mini_batch, \
                      old_action_log_prob_mini_batch, adv_targ_mini_batch
# 与sub_rollout_manager的关系：
# sub_rollout_manager 负责在每个子进程中采集和组织单个智能体的数据。
# rollout_manager 负责在主进程中汇总所有子进程/智能体的数据，并为神经网络训练提供高效的小批量数据生成器,为训练做准备。