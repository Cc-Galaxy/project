from util import *

# 奖励 (Reward): 在 sub_rollout_manager.py 的 gen_rewards 方法中计算。UGV 的奖励与其搭载的 UAV 采集到的数据量和公平性等相关；UAV 的奖励与其自身采集数据量、公平性、能量消耗和碰撞等相关。
# 这与论文中的奖励函数定义 (Eq. 12, 13) 思想一致。
# 这个文件的核心功能是管理、处理和计算每个智能体（UGV和UAV）的采样数据（rollout）,如每一步的观测、动作、奖励等，按子序列（sub-episode）组织。

# SubRollout 类：作为一个数据容器，存储单个智能体在一次仿真中采集到的多段子序列（sub-episode）数据。
# 管理一个 sub_episode_buffer_list，其中每个元素是一个字典，代表一个 "片段" (通常是两次需要智能体决策之间的多步) 的经验数据。
# 因为 UAV 并非每一步都决策，只有当 UGV 处于特定状态时才决策。
class SubRollout:
    # 初始化：传入该智能体需要采集的数据字段名列表，并创建一个空列表来存储多段子序列数据。
    def __init__(self, rollout_element_name_list):
        self.rollout_element_name_list = rollout_element_name_list  
        self.sub_episode_buffer_list = []
    # 重置：清空所有子序列数据，并添加一个新的空子序列buffer，准备开始新的采样。
    def reset(self):
        self.sub_episode_buffer_list = []
        self.add_new_sub_episode_buffer()
    # 添加新子序列buffer：创建一个字典，键是数据字段名，值是空列表。然后将这个空字典追加到 sub_episode_buffer_list 中。
    def add_new_sub_episode_buffer(self):
        sub_episode_buffer = {}
        for rollout_element_name in self.rollout_element_name_list:
            if rollout_element_name not in sub_episode_buffer:
                sub_episode_buffer[rollout_element_name] = []
        self.sub_episode_buffer_list.append(copy.deepcopy(sub_episode_buffer))
    # 删除最后一个空子序列buffer：如果最后一段子序列是空的（没有采集到任何数据），就将其删除。
    def delete_last_empty_sub_episode_buffer(self):
        if len(self.sub_episode_buffer_list[-1]['step_id_s']) == 0:
            self.sub_episode_buffer_list = self.sub_episode_buffer_list[:-1]
    # 追加数据：向当前（最后一段）子序列的指定字段中追加单个时间步的数据。
    def append_rollout_element(self, rollout_element_name, rollout_element_value):
        self.sub_episode_buffer_list[-1][rollout_element_name].append(copy.deepcopy(rollout_element_value))

# 管理当前进程中所有智能体（UGV和UAV）的 SubRollout 对象，并负责计算奖励和回报
class SubRolloutManager:
    # 初始化：加载配置，保存环境引用，并创建一个空字典 sub_rollout_dict 用于存储所有智能体的 SubRollout 对象。
    def __init__(self, env):
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')

        self.env = env
        # 管理一个字典 sub_rollout_dict，键是智能体类型 ("UGV", "UAV")，值是另一个字典，键是智能体ID，值是对应的 SubRollout 对象。
        self.sub_rollout_dict = {}
    # 重置所有SubRollout：遍历并重置所有智能体的 SubRollout 对象。
    def reset_sub_rollouts(self):
        for sub_rollout_type in self.sub_rollout_dict:
            for sub_rollout_id in self.sub_rollout_dict[sub_rollout_type]:
                self.sub_rollout_dict[sub_rollout_type][sub_rollout_id].reset()
    # 添加SubRollout：为指定类型的智能体（如'UGV'或'UAV'）和指定ID创建一个 SubRollout 对象。
    def add_sub_rollout(self, rollout_element_name_list, sub_rollout_type, sub_rollout_id):
        if sub_rollout_type not in self.sub_rollout_dict:
            self.sub_rollout_dict[sub_rollout_type] = {}
        self.sub_rollout_dict[sub_rollout_type][sub_rollout_id] = SubRollout(rollout_element_name_list)
    # 删除所有空的子序列buffer：遍历并调用每个 SubRollout 的删除空buffer方法。
    def delete_last_empty_sub_episode_buffer(self):
        for sub_rollout_type in self.sub_rollout_dict:
            for sub_rollout_id in self.sub_rollout_dict[sub_rollout_type]:
                self.sub_rollout_dict[sub_rollout_type][sub_rollout_id].delete_last_empty_sub_episode_buffer()
    # 在一次仿真结束后，据环境中记录的统计信息（如数据收集量、公平性、能量消耗等）计算每个智能体在每个决策点获得的奖励。
    # 奖励函数的设计参考了论文中的多个目标：数据收集率、公平性、合作因子和能量消耗率。  
    # UGV奖励：综合考虑了其搭载的所有UAV的表现，包括数据收集量、公平性、能耗、碰撞等，体现了“团队合作”的目标。
    # UAV奖励：主要考虑自身的数据收集、能耗、碰撞等，但公平性是全局的，也体现了协同。
    def gen_rewards(self):
        # 遍历每一个UGV-UAV小组（每个小组有一个UGV和若干UAV）。
        for UGV_UAVs_Group_id in range(self.env_conf['UGV_UAVs_Group_num']):
            # for UGV
            # 取出当前小组的UGV的ID，并转为字符串作为字典key。
            ugv_id = UGV_UAVs_Group_id
            ugv_sub_rollout_id = str(ugv_id)
            # 检查该UGV的采样数据是否存在。
            if ugv_sub_rollout_id in self.sub_rollout_dict['UGV']: 
                # 获取UGV的sub_rollout对象
                # 遍历UGV的每一段子序列buffer。对每一段子序列，遍历每一对相邻的step（即每一步和下一步），用于计算每一步的奖励。
                for sub_episode_buffer in self.sub_rollout_dict['UGV'][ugv_sub_rollout_id].sub_episode_buffer_list:
                    for step_id_idx in range(len(sub_episode_buffer['step_id_s']) - 1):
                        last_step = sub_episode_buffer['step_id_s'][step_id_idx]
                        next_step = sub_episode_buffer['step_id_s'][step_id_idx + 1]
                        # fairness
                        fairness = 0.0
                        # 取出当前step所有POI的访问时间（被采集的次数）。公平性该指标越接近1，表示各POI被采集得越均匀，越公平。
                        next_final_poi_visit_time = self.env.episode_log_info_dict['final_poi_visit_time'][next_step]
                        square_of_sum = np.square(np.sum(next_final_poi_visit_time))
                        sum_of_square = np.sum(np.square(next_final_poi_visit_time))
                        if sum_of_square > 1e-5:
                            fairness = square_of_sum / sum_of_square / next_final_poi_visit_time.shape[0]
                        # data_collection
                        data_collection = 0.0
                        # 遍历该小组下所有UAV，统计每个UAV在本步采集到的数据量（即final_data_collection的增量）累加得到本小组所有UAV在本步的总数据采集量。
                        for uav_id in range(self.env_conf['uav_num_each_group']):
                            uav = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id]
                            data_collection += np.sum(uav.episode_log_info_dict['final_data_collection'][next_step] -
                                                      uav.episode_log_info_dict['final_data_collection'][last_step])
                        # hit  统计所有UAV在本步发生的碰撞次数（hit的增量）。
                        hit = 0.0
                        for uav_id in range(self.env_conf['uav_num_each_group']):
                            uav = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id]
                            hit += uav.episode_log_info_dict['final_hit'][next_step] - \
                                   uav.episode_log_info_dict['final_hit'][last_step]
                        # energy_consumption 统计所有UAV在本步消耗的能量（energy_consumption的增量）。
                        energy_consumption = 0.0
                        for uav_id in range(self.env_conf['uav_num_each_group']):
                            uav = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id]
                            energy_consumption += uav.episode_log_info_dict['final_energy_consumption'][next_step] - \
                                                  uav.episode_log_info_dict['final_energy_consumption'][last_step]
                        # UGV_UAV_cooperation_ratio (cor) 统计所有UAV在本步的有效采集时间和总飞行时间，计算协同率（可用于分析，不一定直接用于奖励）。
                        total_collect_data_time = 0.0
                        total_fly_time = 0.0
                        for uav_id in range(self.env_conf['uav_num_each_group']):
                            uav = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id]
                            total_collect_data_time += uav.episode_log_info_dict['final_collect_data_time'][next_step] - \
                                   uav.episode_log_info_dict['final_collect_data_time'][last_step]
                            total_fly_time += uav.episode_log_info_dict['final_fly_time'][next_step] - \
                                                       uav.episode_log_info_dict['final_fly_time'][last_step]
                        if total_fly_time > 0:
                            cor = total_collect_data_time / total_fly_time
                        else:
                            cor = 0

                        # reward 正向奖励：由公平性、公平性和数据采集量的乘积决定，能量消耗越小奖励越大。ugv_positive_factor 是正向奖励的权重。min_value 是一个极小值，防止分母为0。
                        reward_collect = (self.method_conf['ugv_positive_factor'] * fairness * data_collection) / (
                                energy_consumption + min_value)
                        # 用 np.clip 限制正向奖励的最大值，防止奖励过大导致训练不稳定。
                        reward_collect_clipped = np.clip(reward_collect, 0, self.method_conf['ugv_max_positive_reward'])
                        # 惩罚项：与碰撞次数成正比，碰撞越多惩罚越大。 ugv_penalty_factor 是惩罚权重，按UAV数量归一化。
                        penalty = -self.method_conf['ugv_penalty_factor'] * hit / self.env_conf['uav_num_each_group']
                        # 正向奖励加惩罚，作为最终奖励，追加到 reward_s 列表中。
                        reward = reward_collect_clipped + penalty  
                        sub_episode_buffer['reward_s'].append(reward)
            # for UAV 遍历当前UGV-UAV小组下的每一个UAV。
            for uav_id in range(self.env_conf['uav_num_each_group']):
                # 生成UAV的唯一ID（字符串），并获取该UAV对象。
                uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                uav = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id]
                # 检查该UAV的采样数据是否存在。
                if uav_sub_rollout_id in self.sub_rollout_dict['UAV']:
                    # 遍历UAV的所有子序列buffer，对每一段子序列，遍历每一对相邻的step（即每一步和下一步），用于计算每一步的奖励。
                    for sub_episode_buffer in self.sub_rollout_dict['UAV'][uav_sub_rollout_id].sub_episode_buffer_list:
                        for step_id_idx in range(len(sub_episode_buffer['step_id_s']) - 1):
                            last_step = sub_episode_buffer['step_id_s'][step_id_idx]
                            next_step = sub_episode_buffer['step_id_s'][step_id_idx + 1]
                            # fairness
                            fairness = 0.0
                            # 取出当前step所有POI的访问时间（被采集的次数）。该指标越接近1，表示各POI被采集得越均匀，越公平。
                            next_final_poi_visit_time = self.env.episode_log_info_dict['final_poi_visit_time'][
                                next_step]
                            # 总采集量的平方
                            square_of_sum = np.square(np.sum(next_final_poi_visit_time))
                            # 各POI采集量平方的和
                            sum_of_square = np.sum(np.square(next_final_poi_visit_time))
                            # next_final_poi_visit_time.shape[0]：POI数量n   if sum_of_square > 1e-5:：避免分母为0
                            if sum_of_square > 1e-5:
                                fairness = square_of_sum / sum_of_square / next_final_poi_visit_time.shape[0]
                            # data_collection 统计该UAV在本步采集到的数据量（即final_data_collection的增量，所有POI的总和）
                            data_collection = np.sum(
                                uav.episode_log_info_dict['final_data_collection'][next_step] -
                                uav.episode_log_info_dict['final_data_collection'][last_step])
                            # hit 统计该UAV在本步发生的碰撞次数（hit的增量）。
                            hit = uav.episode_log_info_dict['final_hit'][next_step] - \
                                  uav.episode_log_info_dict['final_hit'][last_step]
                            # energy_consumption 统计该UAV在本步消耗的能量（energy_consumption的增量）。
                            energy_consumption = uav.episode_log_info_dict['final_energy_consumption'][next_step] - \
                                                 uav.episode_log_info_dict['final_energy_consumption'][last_step]
                            # reward 由公平性和数据采集量的乘积决定，能量消耗越小奖励越大。
                            reward_collect = (self.method_conf['uav_positive_factor'] * fairness * data_collection) / (
                                    energy_consumption + min_value)
                            # 用 np.clip 限制正向奖励的最大值，防止奖励过大导致训练不稳定。
                            reward_collect_clipped = np.clip(reward_collect, 0, self.method_conf['uav_max_positive_reward'])
                            # 与碰撞次数成正比，碰撞越多惩罚越大。
                            penalty = -self.method_conf['uav_penalty_factor'] * hit
                            # 正向奖励加惩罚，作为最终奖励，追加到 reward_s 列表中。
                            reward = reward_collect_clipped + penalty
                            sub_episode_buffer['reward_s'].append(reward)
    # 根据计算出的奖励，为每个智能体的每一步计算回报（Return），即未来的累计奖励。 回报是智能体未来能获得的累计奖励的期望值，用于评估当前状态和动作的好坏。
   # reward_s：每一步的即时奖励 value_s：每一步的状态价值估计（由Critic网络给出） gamma：折扣因子，控制未来奖励的权重 
   # tau：GAE的平滑参数，控制优势估计的偏差-方差权衡 return_s：每一步的目标回报（用于训练Critic），会用于后续的策略优化（如PPO算法中的损失函数计算）。
    def gen_returns(self):
        # 遍历每个UGV-UAV小组。
        for UGV_UAVs_Group_id in range(self.env_conf['UGV_UAVs_Group_num']):
            # for UGV 获取当前UGV的ID和对应的采样数据，遍历该UGV的所有子序列buffer。
            ugv_id = UGV_UAVs_Group_id
            ugv_sub_rollout_id = str(ugv_id)
            if ugv_sub_rollout_id in self.sub_rollout_dict['UGV']:
                for sub_episode_buffer in self.sub_rollout_dict['UGV'][ugv_sub_rollout_id].sub_episode_buffer_list:
                    # 如果配置中启用了GAE（Generalized Advantage Estimation）(广义优势估计)，则使用GAE算法计算回报。
                    # GAE的核心思想：平衡回报的偏差和方差，提高训练稳定性。
                    if self.method_conf['use_gae']:   
                        gae = 0
                        # 逆序遍历每一步（从最后一步往前）。
                        for sub_episode_step in reversed(range(len(sub_episode_buffer['reward_s']))):
                            # 计算TD误差（delta）：
                            delta = sub_episode_buffer['reward_s'][sub_episode_step] + self.method_conf['gamma'] * \
                                    sub_episode_buffer['value_s'][sub_episode_step + 1] - sub_episode_buffer['value_s'][
                                        sub_episode_step]
                            # 递推计算GAE：
                            gae = delta + self.method_conf['gamma'] * self.method_conf['tau'] * gae
                            # 最终回报：用 insert(0, ...) 逆序插入，保证顺序正确。
                            sub_episode_buffer['return_s'].insert(0,
                                                                  gae + sub_episode_buffer['value_s'][sub_episode_step])
                    else:
                        # 如果没有启用GAE，则用普通的折扣累计回报（蒙特卡洛回报）。
                        # 其中 next_return 初始为最后一个状态的值函数估计。
                        next_return = sub_episode_buffer['value_s'][-1]
                        # 逆序遍历每一步，递推计算
                        for sub_episode_step in reversed(range(len(sub_episode_buffer['reward_s']))):
                            sub_episode_buffer['return_s'].insert(0, next_return * self.method_conf['gamma'] +
                                                                  sub_episode_buffer['reward_s'][sub_episode_step])
                            next_return = sub_episode_buffer['return_s'][-1]
                    # value_s 比 reward_s 多一个（因为有终止状态），这里去掉最后一个，保证长度一致。
                    sub_episode_buffer['value_s'] = sub_episode_buffer['value_s'][:-1]
            # for UAV   --- UAV 回报计算 (类似) --- 
            for uav_id in range(self.env_conf['uav_num_each_group']):
                uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                if uav_sub_rollout_id in self.sub_rollout_dict['UAV']:
                    for sub_episode_buffer in self.sub_rollout_dict['UAV'][uav_sub_rollout_id].sub_episode_buffer_list:
                        if self.method_conf['use_gae']:
                            gae = 0
                            for sub_episode_step in reversed(range(len(sub_episode_buffer['reward_s']))):
                                delta = sub_episode_buffer['reward_s'][sub_episode_step] + self.method_conf['gamma'] * \
                                        sub_episode_buffer['value_s'][sub_episode_step + 1] - \
                                        sub_episode_buffer['value_s'][
                                            sub_episode_step]
                                gae = delta + self.method_conf['gamma'] * self.method_conf['tau'] * gae
                                sub_episode_buffer['return_s'].insert(0,
                                                                      gae + sub_episode_buffer['value_s'][
                                                                          sub_episode_step])
                        else:
                            next_return = sub_episode_buffer['value_s'][-1]
                            for sub_episode_step in reversed(range(len(sub_episode_buffer['reward_s']))):
                                sub_episode_buffer['return_s'].insert(0, next_return * self.method_conf['gamma'] +
                                                                      sub_episode_buffer['reward_s'][sub_episode_step])
                                next_return = sub_episode_buffer['return_s'][-1]
                        sub_episode_buffer['value_s'] = sub_episode_buffer['value_s'][:-1]
      