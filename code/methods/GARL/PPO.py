from util import *
from methods.net_tools import *
# PPO.py 实现了 IPPO (Independent PPO) 算法，每个智能体独立学习其策略，但训练过程是中心化的（通过收集所有智能体的经验进行更新）。
# methods/GARL/main.py 和 subp.py 构建了这种中心化训练、去中心化执行的框架。

# 定义PPO算法类，ac为actor-critic网络（可以是UGV_Network或UAV_Network）。
class PPO:
    def __init__(self, ac):
        # 读取全局配置，便于后续使用。
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # # 2. 保存Actor-Critic网络模型
        self.ac = ac
        self.lr = self.method_conf['lr']  # 读取学习率。
        # 创建Adam优化器，优化actor-critic网络的参数。
        # lr: 学习率
        # eps: 一个很小的数，用于增加数值稳定性，防止分母为零。
        # weight_decay: L2正则化项，用于防止过拟合。
        self.optimizer = optim.Adam(self.ac.parameters(), lr=self.lr, eps=self.method_conf['eps'], weight_decay=1e-6)
    # update方法：PPO核心训练循环. 定义PPO的更新方法，输入为采样数据（rollout）和当前迭代编号。
     # rollout: 一个RolloutManager对象，包含了从所有并行环境中收集到的一批经验数据。
        # iter_id: 当前的训练迭代次数，主要用于学习率衰减。
    def update(self, rollout, iter_id):
         # 如果收集到的经验数据为空，则直接返回，不进行更新。
        if len(rollout.buffer_dict['return_s']) == 0:
            return 0, 0, 0, 0
        # 1. 计算优势函数 (Advantage Function)
        # 优势函数 A(s,a) = Q(s,a) - V(s)。这里使用 GAE (Generalized Advantage Estimation) 的结果来估计Q值，
        # 即 Q_target = return_s。所以 A(s,a) = return_s - value_s。
        advantage_s = np.array(rollout.buffer_dict['return_s']) - np.array(rollout.buffer_dict['value_s'])
        # 2. 对优势函数进行标准化 (Normalization)
        # 将优势函数减去其均值，再除以其标准差。这是一种常见的技巧，可以稳定PPO的训练过程，防止梯度爆炸或消失。
        # 加上一个很小的数 1e-5 是为了防止标准差为零。
        advantage_s = (advantage_s - advantage_s.mean()) / (advantage_s.std() + 1e-5)
        # 3. 确定当前PPO实例服务的角色（是UGV还是UAV）
        # 通过获取传入的Actor-Critic网络模型的类名来判断。
        role = self.ac.__class__.__name__
        
        # 根据网络类型 (UGV_Network 或 UAV_Network) 从 rollout 数据中采样 mini-batch。
        # 4. 多轮次(Epoch)更新
        # 对同一批数据重复进行多轮训练，以充分利用收集到的样本。重复次数由配置'buffer_replay_time'决定。
        for _ in range(self.method_conf['buffer_replay_time']):
            # 从收集到的全部数据中，创建一个 mini-batch 生成器。
            data_generator = rollout.minibatch_generator(advantage_s, role)
            # 遍历所有的 mini-batch，每次用minibatch生成器分批取数据。
            for sample_mini_batch in data_generator:
                # 如果是UGV，解包出所有与UGV相关的观测和经验数据。动作、价值、优势等。
                if role == 'UGV_Network':
                    obs_X_B_u_mini_batch, obs_S_u_mini_batch, obs_u_stopid_vector_mini_batch, \
                    obs_neighbor_stopids_vector_mini_batch, obs_LMatrix_mini_batch, obs_action_mask_mini_batch, \
                    obs_u_x_mini_batch, msg_H_neighbor_ls_mini_batch, msg_G_neighbor_ls_mini_batch, \
                    action_mini_batch, value_mini_batch, return_mini_batch, \
                    old_action_s_log_prob_mini_batch, adv_targ_mini_batch = sample_mini_batch
                    # 将所有数据从CPU转移到指定的GPU上，以便进行GPU加速计算。
                    obs_X_B_u_mini_batch = obs_X_B_u_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    obs_S_u_mini_batch = obs_S_u_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    obs_u_stopid_vector_mini_batch = obs_u_stopid_vector_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    obs_neighbor_stopids_vector_mini_batch = obs_neighbor_stopids_vector_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    obs_LMatrix_mini_batch = obs_LMatrix_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    obs_action_mask_mini_batch = obs_action_mask_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    obs_u_x_mini_batch = obs_u_x_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    msg_H_neighbor_ls_mini_batch = msg_H_neighbor_ls_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    msg_G_neighbor_ls_mini_batch = msg_G_neighbor_ls_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))

                    action_mini_batch = action_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    value_mini_batch = value_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    return_mini_batch = return_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    old_action_s_log_prob_mini_batch = old_action_s_log_prob_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    adv_targ_mini_batch = adv_targ_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    # 6. 使用当前网络重新评估 mini-batch 中的动作， 调用 UGV_Network 的 evaluate_action_s 方法。得到新价值、分布熵、动作概率。
                    evl_value_s, dist_entropy_s, action_s_log_prob = self.ac.evaluate_action_s(obs_X_B_u_mini_batch,
                                                                                               obs_S_u_mini_batch,
                                                                                               obs_u_stopid_vector_mini_batch,
                                                                                               obs_neighbor_stopids_vector_mini_batch,
                                                                                               obs_LMatrix_mini_batch,
                                                                                               obs_u_x_mini_batch,
                                                                                               msg_H_neighbor_ls_mini_batch,
                                                                                               msg_G_neighbor_ls_mini_batch,
                                                                                               obs_action_mask_mini_batch,
                                                                                               action_mini_batch)
                # UAV网络的处理方式类似，拆包并转移到GPU，调用evaluate_action_s评估。
                elif role == 'UAV_Network':
                    # 如果是UAV，解包出UAV相关的观测和经验数据。
                    loc_obs_mini_batch, action_mini_batch, value_mini_batch, return_mini_batch, \
                    old_action_s_log_prob_mini_batch, adv_targ_mini_batch = sample_mini_batch
                    # 将所有数据转移到GPU。
                    loc_obs_mini_batch = loc_obs_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    action_mini_batch = action_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    value_mini_batch = value_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    return_mini_batch = return_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    old_action_s_log_prob_mini_batch = old_action_s_log_prob_mini_batch.to(
                        'cuda:' + str(self.method_conf['gpu_id']))
                    adv_targ_mini_batch = adv_targ_mini_batch.to('cuda:' + str(self.method_conf['gpu_id']))
                    # 使用当前网络重新评估 mini-batch 中的动作
                    # 调用 UAV_Network 的 evaluate_action_s 方法。
                    evl_value_s, dist_entropy_s, action_s_log_prob = self.ac.evaluate_action_s(
                        loc_obs_mini_batch, action_mini_batch)
                # 7. 计算PPO的损失函数
                # --- Actor (策略) 损失 ---
                # 计算新旧策略的动作概率比率(ratio)。由于是log-prob，所以是相减再取exp。
                ratio = torch.exp(action_s_log_prob - old_action_s_log_prob_mini_batch)
                # 计算PPO的第一个代理目标 (surr1)
                surr1 = ratio * adv_targ_mini_batch
                # 计算PPO的第二个代理目标 (surr2)，其中ratio被裁剪(clip)到 [1-epsilon, 1+epsilon] 之间。
                # 'clip_param'就是PPO论文中的epsilon。
                surr2 = torch.clamp(ratio, 1.0 - self.method_conf['clip_param'],
                                    1.0 + self.method_conf['clip_param']) * adv_targ_mini_batch
                # 计算PPO的裁剪损失，防止策略更新过大。
                # PPO的策略损失是surr1和surr2中较小者的负均值。取负号是因为我们要最大化这个目标，相当于最小化它的相反数。
                action_loss = -torch.min(surr1, surr2).mean()
                # --- Critic (价值) 损失 ---
                # 判断是否使用裁剪的价值损失，这同样是PPO的一个可选技巧。
                if self.method_conf['use_clipped_value_loss']:
                    # 将新预测的价值裁剪到旧价值的一个邻域内。
                    value_pred_clipped = value_mini_batch + \
                                         (evl_value_s - value_mini_batch).clamp(-self.method_conf['clip_param'],
                                                                                self.method_conf['clip_param'])
                    # 计算未裁剪的价值损失 (MSE)
                    value_losses = (evl_value_s - return_mini_batch).pow(2)
                    # 计算裁剪后的价值损失 (MSE)
                    value_losses_clipped = (value_pred_clipped - return_mini_batch).pow(2)
                    # 价值损失取两者中的较大者，然后求均值。
                    value_loss = .5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    # 如果不使用裁剪，就用标准的均方误差(MSE)损失。
                    value_loss = 0.5 * F.mse_loss(return_mini_batch, evl_value_s)
                # 8. 计算总损失并执行反向传播
                # 梯度清零，防止梯度累积。
                self.optimizer.zero_grad()
                # 总损失 = 价值损失 + 策略损失 - 熵奖励
                # 价值损失和熵奖励分别乘以一个系数来调整它们的相对重要性。
                # 减去熵项是为了鼓励探索（最大化熵）。
                loss = value_loss * self.method_conf['value_loss_coef'] + action_loss - dist_entropy_s * \
                       self.method_conf['entropy_coef']
                # 计算损失函数关于网络参数的梯度。
                loss.backward()
                # 梯度裁剪：防止梯度过大导致训练不稳定。将所有参数的梯度范数限制在'max_grad_norm'以内。
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.method_conf['max_grad_norm'])
                # 使用优化器根据计算出的梯度来更新网络参数。
                self.optimizer.step()
        # 9. 学习率衰减
        # 在完成对一批数据的多轮更新后，调用学习率调整函数，根据当前迭代次数iter_id来衰减学习率。
        self.lr = adjust_learning_rate(optimizer=self.optimizer, lr=self.lr, iter_id=iter_id)


# 该文件实现了PPO算法的完整训练流程，包括优势归一化、裁剪损失、价值损失、熵正则化、梯度裁剪等。
# 支持UGV和UAV两种网络结构，自动分支处理。
# 训练过程中心化，采样过程去中心化，适合多智能体协作场景。