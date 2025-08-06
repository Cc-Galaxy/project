from .network import *  # 导入 UGV_Network 和 UAV_Network
from log.sublog import *  # 导入子进程日志记录器 SubLog
from env.env import *    # 导入环境类 Env
from .sub_rollout_manager import *     # 导入用于管理子进程经验数据的 SubRolloutManager
from .obs_generator import *          # 导入观测生成器 ObsGenerator

# subp.y: 子进程中执行的训练逻辑。这个文件是整个项目并行化训练框架的“工蜂”，它定义了每个子进程 (sub-process) 中具体执行的任务。
# 主进程 (methods/GARL/main.py) 会启动多个这样的子进程，每个子进程都运行 subp 函数，在自己独立的环境中与智能体交互、收集数据，然后将数据返回给主进程进行模型更新。

# 文件只有一个核心函数，subp(...): 这个函数是子进程的入口点。它包含了在一个独立的仿真环境中运行一个完整的 episode、收集所有智能
# 体的经验数据（观测、动作、奖励等）、处理这些数据（计算回报），并将结果保存下来供主进程使用的全部逻辑。

# 定义每个子进程的主入口函数，参数包括进程编号、日志路径、进程间同步变量、各类配置。
def subp(process_id,
         log_path,
         shared_ifdone,
         dataset_conf,
         env_conf,
         method_conf,
         log_conf,
         ):
    # process_id: 当前子进程的唯一ID。
    # log_path: 主进程创建的日志根目录路径。
    # shared_ifdone: 一个共享内存变量(mp.Value)，用于主进程和子进程之间的同步。子进程完成一轮数据收集后会将其设为True。
    # ..._conf: 从主进程传入的各种配置字典。

    # 进入无梯度模式，子进程只负责数据收集（即网络的前向传播），不负责模型训练（反向传播），可以节省计算资源。
    with torch.no_grad():
        # 初始化全局配置字典，将各类配置写入全局变量，便于后续模块调用。
        global_dict_init()
        set_global_dict_value('dataset_conf', dataset_conf)
        set_global_dict_value('env_conf', env_conf)
        set_global_dict_value('method_conf', method_conf)
        set_global_dict_value('log_conf', log_conf)
        # 创建环境实例。
        env = Env()
        # 创建本地UGV和UAV神经网络，并设为评估模式（eval）。
        loc_ugv_network = UGV_Network(env.stop_num)
        loc_ugv_network.eval() # 将网络设置为评估模式(evaluation mode)，关闭Dropout等训练特有的层。
        loc_uav_network = UAV_Network()
        loc_uav_network.eval()

        # create action temp 初始化动作和采样管理器
        # 为每个UGV-UAV小组初始化动作存储结构，用于在每个时间步重置将要传递给环境的动作列表。
        actions4UGV_UAVs_Group_list_temp = []
        for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
            actions4UGV_UAVs_Group = {}
            actions4UGV_UAVs_Group['UGV'] = None  # UGV动作位
            actions4UGV_UAVs_Group['UAVs'] = []   # UAVs动作列表位
            actions4UGV_UAVs_Group_list_temp.append(copy.deepcopy(actions4UGV_UAVs_Group))
        # 创建采样（经验）数据管理器和观测生成器
        sub_rollout_manager = SubRolloutManager(env=env)
        obs_generator = ObsGenerator(env=env)
        
        # --- 2. 为每个智能体设置经验缓冲区 (Rollout Buffer) ---

        # 定义UGV和UAV需要存储的经验数据条目名称。
        rollout_element_name_list4ugv = ['obs_X_B_u_s', 'obs_S_u_s', 'obs_u_stopid_vector_s',
                                         'obs_neighbor_stopids_vector_s', 'obs_LMatrix_s',
                                         'obs_action_mask_s', 'obs_u_x_s', 'msg_H_neighbor_ls_s', 'msg_G_neighbor_ls_s',
                                         'value_s', 'action_s', 'action_log_prob_s',
                                         'reward_s', 'return_s', 'step_id_s']
        rollout_element_name_list4uav = ['loc_obs_s', 'value_s', 'action_s', 'action_log_prob_s', 'reward_s',
                                         'return_s',
                                         'step_id_s']
        # 遍历所有智能体，为它们在sub_rollout_manager中创建各自的缓冲区。
        for ugv_id in range(env_conf['UGV_UAVs_Group_num']):
            ugv_sub_rollout_id = str(ugv_id)
            sub_rollout_manager.add_sub_rollout(rollout_element_name_list4ugv, 'UGV', ugv_sub_rollout_id)
            for uav_id in range(env_conf['uav_num_each_group']):
                uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                sub_rollout_manager.add_sub_rollout(rollout_element_name_list4uav, 'UAV', uav_sub_rollout_id)
        # 创建子进程日志对象
        sublog = SubLog(process_id, log_path=log_path)
        # 初始化采样迭代计数器。
        sub_iter_counter = 0
        # --- 3. 主循环：负责与环境交互并收集数据 ---
        # 这个循环会一直运行，直到达到总的训练迭代次数。
        while sub_iter_counter < method_conf['train_iter']:
            # 这是一个内部的等待循环，用于与主进程同步。
            while True:
                # 检查主进程是否已经完成了上一轮的模型更新并允许开始新一轮的数据收集。
                # `shared_ifdone.value` 为 False 时，表示可以开始。
                if not shared_ifdone.value:
                    # 为当前子进程设置独立的随机种子，保证并行环境之间的随机性不同，但每个环境自身是可复现的。
                    fix_random_seed(get_global_dict_value('method_conf')['seed'] + process_id)
                    # reset sub_rollouts 重置经验缓冲区（采样数据），准备收集新的数据
                    sub_rollout_manager.reset_sub_rollouts()
                    # --- 同步模型参数 ---
                    # 从主进程保存的模型文件中加载最新的网络权重到本地模型。
                    # 这是实现“中心化训练，去中心化执行”的关键一步。
                    loc_ugv_network.load_state_dict(
                        torch.load(os.path.join(log_path, 'cur_ugv_model.pth'), map_location=torch.device('cpu')))
                    loc_uav_network.load_state_dict(
                        torch.load(os.path.join(log_path, 'cur_uav_model.pth'), map_location=torch.device('cpu')))
                    ################################## interact with env ####################################
                    # --- 与环境交互一个完整的Episode ---
                    # 重置环境和观测生成器到初始状态。准备新一轮采样
                    env.reset()
                    obs_generator.reset()
                    # 循环执行一个episode中的每一步。
                    for step_id in range(env_conf['max_step_num']):
                        #################### prepare step_UGV_input_dict start! ####################
                        # --- 核心决策流程 ---
                        # 这是一个复杂的过程，因为UGV的决策依赖于与其他UGV的通信。

                        # --- a. 准备UGV决策所需的所有输入 (E-Comm通信过程) ---
                        step_UGV_input_dict = {} # 创建一个临时字典来存储本步骤中所有UGV的中间计算结果。
                         # 遍历每个UGV，先计算第一步的特征（MC-GCN输出）。
                        for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                            # for UGV 
                            ugv_id = UGV_UAVs_Group_id
                            # gen obs for ugv 为UGV生成图相关的观测。
                            obs_X_B_u, obs_S_u, obs_neighbor_uids, obs_u_stopid_vector, obs_neighbor_stopids_vector, obs_LMatrix, obs_action_mask, obs_u_x = obs_generator.gen_ugv_obs_gnn(
                                ugv_id)
                            # gen h_tilde for ugv  使用本地UGV网络提取初始特征 h_tilde_s (MC-GCN的输出)。
                            h_tilde_s = loc_ugv_network.extract_feature_s_from_loc_obs_s(
                                torch.tensor(obs_X_B_u, dtype=torch.float32).unsqueeze(0),
                                torch.tensor(obs_S_u, dtype=torch.float32).unsqueeze(0),
                                torch.tensor(obs_u_stopid_vector, dtype=torch.float32).unsqueeze(0),
                                torch.tensor(obs_neighbor_stopids_vector, dtype=torch.float32).unsqueeze(0),
                                torch.tensor(obs_LMatrix, dtype=torch.float32).unsqueeze(0),
                            )
                            # 将该UGV的所有观测和初始特征存入临时字典。
                            step_UGV_input_dict[ugv_id] = {}
                             # ... (存储所有 obs_*) ...
                            step_UGV_input_dict[ugv_id]['obs_X_B_u'] = obs_X_B_u
                            step_UGV_input_dict[ugv_id]['obs_S_u'] = obs_S_u
                            step_UGV_input_dict[ugv_id]['obs_neighbor_uids'] = obs_neighbor_uids
                            step_UGV_input_dict[ugv_id]['obs_u_stopid_vector'] = obs_u_stopid_vector
                            step_UGV_input_dict[ugv_id]['obs_neighbor_stopids_vector'] = obs_neighbor_stopids_vector
                            step_UGV_input_dict[ugv_id]['obs_LMatrix'] = obs_LMatrix
                            step_UGV_input_dict[ugv_id]['obs_action_mask'] = obs_action_mask
                            step_UGV_input_dict[ugv_id]['obs_u_x'] = obs_u_x
                            step_UGV_input_dict[ugv_id]['h_tilde'] = np.array(h_tilde_s[0])
                             # h_u_list 和 g_u_list 用于存储E-Comm每一层通信后的特征。
                            step_UGV_input_dict[ugv_id]['h_u_list'] = [np.array(h_tilde_s[0])] # 初始非几何特征
                            step_UGV_input_dict[ugv_id]['g_u_list'] = [obs_u_x]                # 初始几何特征(坐标)
                            step_UGV_input_dict[ugv_id]['msg_H_neighbor_list'] = []            # 用于存储从邻居收到的非几何消息
                            step_UGV_input_dict[ugv_id]['msg_G_neighbor_list'] = []            # 用于存储从邻居收到的几何消息
                        # 手动执行多轮E-Comm通信。
                        for comm_id in range(method_conf['Comm_layer_num']):
                            for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                                # for UGV 遍历每个UGV，执行一轮通信。
                                ugv_id = UGV_UAVs_Group_id
                                # 获取上一轮通信的结果
                                h_u = step_UGV_input_dict[ugv_id]['h_u_list'][comm_id]
                                g_u = step_UGV_input_dict[ugv_id]['g_u_list'][comm_id]
                                # 准备发送给邻居的消息（即邻居上一轮的特征）
                                msg_H_neighbor_list = []
                                msg_G_neighbor_list = []
                                for neighbor_uid in list(step_UGV_input_dict[ugv_id]['obs_neighbor_uids']):
                                    msg_H_neighbor_list.append(step_UGV_input_dict[neighbor_uid]['h_u_list'][comm_id])
                                    msg_G_neighbor_list.append(step_UGV_input_dict[neighbor_uid]['g_u_list'][comm_id])
                                msg_H_neighbor = np.stack(msg_H_neighbor_list, axis=0)
                                msg_G_neighbor = np.stack(msg_G_neighbor_list, axis=0)
                                # 存储本轮通信中，该UGV收到的邻居消息（用于PPO更新时复现计算过程）
                                step_UGV_input_dict[ugv_id]['msg_H_neighbor_list'].append(msg_H_neighbor)
                                step_UGV_input_dict[ugv_id]['msg_G_neighbor_list'].append(msg_G_neighbor)
                                # 调用E-Comm层进行计算，得到更新后的特征 h_u_s_prime 和 g_u_s_prime
                                h_u_s_prime, g_u_s_prime = loc_ugv_network.comm_variant.comm_with_neighbors(comm_id, torch.tensor(h_u, dtype=torch.float32).unsqueeze(0), torch.tensor(g_u, dtype=torch.float32).unsqueeze(0), torch.tensor(msg_H_neighbor, dtype=torch.float32).unsqueeze(0), torch.tensor(msg_G_neighbor, dtype=torch.float32).unsqueeze(0))
                                # 将更新后的特征存入列表
                                step_UGV_input_dict[ugv_id]['h_u_list'].append(np.array(h_u_s_prime[0]))
                                step_UGV_input_dict[ugv_id]['g_u_list'].append(np.array(g_u_s_prime[0]))
                        #################### prepare step_UGV_input_dict finish! ####################
                        # --- b. 生成所有智能体的动作 ---  为本时间步生成一个新的动作列表
                        actions4UGV_UAVs_Group_list = copy.deepcopy(actions4UGV_UAVs_Group_list_temp)
                        # 遍历每个UGV-UAV群组
                        for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                            # for UGV
                            ugv_id = UGV_UAVs_Group_id
                            # -- UGV 决策 --
                            # 判断UGV当前是否需要决策。如果处于等待(Wait)或召回(Call)状态，则UGV不决策。
                            use_loc_ugv_network_flag = True
                            # last_status 表示UGV上一步的状态（如2=Wait，3=Call）。
                            last_status = env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].last_status
                            # last_status_length 表示UGV处于该状态的持续步数。
                            last_status_length = env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].last_status_length
                            # 如果UGV处于等待或召回状态，且持续步数未达到召回步数阈值，则本步不需要决策（即不采样动作）。
                            if last_status == 2 or last_status == 3 and last_status_length < env_conf['call_step_num']:
                                use_loc_ugv_network_flag = False
                            # 如果需要决策，调用UGV网络生成动作：
                            if use_loc_ugv_network_flag:
                                # gen action for ugv   H_u、G_u：分别是多层通信后的特征列表，堆叠成张量。
                                H_u = np.stack(step_UGV_input_dict[ugv_id]['h_u_list'], axis=0)
                                G_u = np.stack(step_UGV_input_dict[ugv_id]['g_u_list'], axis=0)
                                # get_action_s(...)：输入观测和特征，输出状态价值、动作、动作概率。-----UGV网络的输入 obs_X_B_u：停靠点特征矩阵 [停靠点数, 3]（坐标+POI数据量）H_u：MC-GCN提取的特征 G_u：UGV的几何特征（坐标）obs_action_mask：动作掩码
                                value_s, action_s, action_log_prob_s = loc_ugv_network.get_action_s(
                                    torch.tensor(step_UGV_input_dict[ugv_id]['obs_X_B_u'], dtype=torch.float32).unsqueeze(0),
                                    torch.tensor(H_u, dtype=torch.float32).unsqueeze(0),
                                    torch.tensor(G_u, dtype=torch.float32).unsqueeze(0),
                                    torch.tensor(step_UGV_input_dict[ugv_id]['obs_action_mask'], dtype=torch.float32).unsqueeze(0),
                                )
                                 # 将UGV的动作存入动作列表
                                actions4UGV_UAVs_Group_list[UGV_UAVs_Group_id]['UGV'] = np.array(action_s[0], dtype=np.float32)
                                # 将本轮通信中收集到的邻居消息也堆叠起来，准备存入经验池，后续用于PPO训练。
                                msg_H_neighbor_ls = np.stack(step_UGV_input_dict[ugv_id]['msg_H_neighbor_list'], axis=0)
                                msg_G_neighbor_ls = np.stack(step_UGV_input_dict[ugv_id]['msg_G_neighbor_list'], axis=0)
                                # 将UGV的所有经验数据存入SubRolloutManager
                                ugv_sub_rollout_id = str(ugv_id)
                                # 将本步所有UGV相关的观测、特征、价值、动作、概率、步数ID等信息写入采样数据管理器，为后续PPO训练做准备
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_X_B_u_s', step_UGV_input_dict[ugv_id]['obs_X_B_u'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_S_u_s', step_UGV_input_dict[ugv_id]['obs_S_u'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_u_stopid_vector_s', step_UGV_input_dict[ugv_id]['obs_u_stopid_vector'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_neighbor_stopids_vector_s', step_UGV_input_dict[ugv_id]['obs_neighbor_stopids_vector'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_LMatrix_s', step_UGV_input_dict[ugv_id]['obs_LMatrix'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_u_x_s', step_UGV_input_dict[ugv_id]['obs_u_x'])
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'msg_H_neighbor_ls_s', msg_H_neighbor_ls)
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'msg_G_neighbor_ls_s', msg_G_neighbor_ls)
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'obs_action_mask_s', step_UGV_input_dict[ugv_id]['obs_action_mask'])

                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'value_s', np.array(value_s[0], dtype=np.float32))
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'action_s', np.array(action_s[0], dtype=np.float32))
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'action_log_prob_s', np.array(action_log_prob_s[0], dtype=np.float32))
                                sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                                    'step_id_s', step_id)
                            # -- UAV 决策 --
                            # 根据UGV的动作信号，判断UAV是否需要决策。
                            # 判断UGV动作是否存在，若存在则取动作的最后一位（通常是操作类型，如移动/等待），作为UAV是否需要动作的信号。
                            if isinstance(actions4UGV_UAVs_Group_list[UGV_UAVs_Group_id]['UGV'], type(None)):
                                signal = None
                            else:
                                signal = actions4UGV_UAVs_Group_list[UGV_UAVs_Group_id]['UGV'][-1]
                            # ... (获取UGV的最终位置 ugv_final_pos) ...（用于判断UAV是否需要动作）。
                            if method_conf['ugv_trace_type'] == 'roads_net':
                                ugv_final_pos = env.road_pos2pos(env.UGV_UAVs_Group_list[
                                                                      UGV_UAVs_Group_id].ugv.final_road_pos)
                            elif method_conf['ugv_trace_type'] == 'stops_net':
                                ugv_final_pos = env.stops_net_dict[env.UGV_UAVs_Group_list[
                                    UGV_UAVs_Group_id].ugv.cur_stop_id]['coordxy']
                            # 预测UGV下一步的状态，如果是2（通常代表“等待”），则UAV需要动作。
                            next_status = env.gen_next_status(last_status, last_status_length, signal,
                                                              env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].wait_step_num,
                                                              env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].call_step_num,
                                                              ugv_final_pos)
                            # 如果是2（通常代表“等待”），则UAV需要决策（动作）。
                            need_action4uav_flag = False
                            if next_status == 2:
                                need_action4uav_flag = True
                            # 如果UAV需要动作：
                            if need_action4uav_flag:
                                # 遍历每个UAV，生成观测，调用UAV网络采样动作
                                for uav_id in range(env_conf['uav_num_each_group']):
                                    # 为UAV生成局部图像观测
                                    uav_loc_obs = obs_generator.gen_uav_obs(ugv_id, uav_id)
                                    # 调用UAV网络得到价值、动作和动作概率------UAV网络的输入
                                    value_s, action_s, action_log_prob_s = loc_uav_network.get_action_s(
                                        torch.tensor(uav_loc_obs, dtype=torch.float32).unsqueeze(0))
                                    # 将网络输出的归一化动作乘以最大移动距离，得到实际的移动向量
                                    actions4UGV_UAVs_Group_list[UGV_UAVs_Group_id]['UAVs'].append(
                                        np.array(action_s[0], dtype=np.float32) * env_conf[
                                            'max_uav_move_dis_each_step'] / (2 ** 0.5))
                                    # 将观测、动作、概率、步号等经验数据写入UAV的采样数据管理器SubRolloutManager。
                                    # ... (存储UAV的观测、价值、动作等) ...
                                    uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                                    sub_rollout_manager.sub_rollout_dict['UAV'][
                                        uav_sub_rollout_id].append_rollout_element('loc_obs_s', uav_loc_obs)
                                    sub_rollout_manager.sub_rollout_dict['UAV'][
                                        uav_sub_rollout_id].append_rollout_element('value_s', np.array(value_s[0],
                                                                                                       dtype=np.float32))
                                    sub_rollout_manager.sub_rollout_dict['UAV'][
                                        uav_sub_rollout_id].append_rollout_element('action_s', np.array(action_s[0],
                                                                                                        dtype=np.float32))
                                    sub_rollout_manager.sub_rollout_dict['UAV'][
                                        uav_sub_rollout_id].append_rollout_element('action_log_prob_s',
                                                                                   np.array(action_log_prob_s[0],
                                                                                            dtype=np.float32))
                                    sub_rollout_manager.sub_rollout_dict['UAV'][
                                        uav_sub_rollout_id].append_rollout_element('step_id_s', step_id)
                            else:
                                # 如果UAV本步不需要决策，但上一步决策了，说明一个决策片段结束了。
                                # 需要为这个片段的末尾添加一个价值估计，并开启一个新的片段。
                                # ... (这部分逻辑是为了正确地计算GAE) ...
                                add_new_episode_buffer_flag = False
                                uav_id = 0
                                uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                                if step_id - 1 in sub_rollout_manager.sub_rollout_dict['UAV'][
                                    uav_sub_rollout_id].sub_episode_buffer_list[-1]['step_id_s']:
                                    add_new_episode_buffer_flag = True
                                if add_new_episode_buffer_flag:
                                    for uav_id in range(env_conf['uav_num_each_group']):
                                        # gen obs for uav 观测
                                        uav_loc_obs = obs_generator.gen_uav_obs(ugv_id, uav_id)
                                        # gen value for uav 价值
                                        value_s = loc_uav_network.get_value_s(
                                            torch.tensor(uav_loc_obs, dtype=torch.float32).unsqueeze(0))
                                        uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                                        sub_rollout_manager.sub_rollout_dict['UAV'][
                                            uav_sub_rollout_id].append_rollout_element('value_s', np.array(value_s[0],
                                                                                                           dtype=np.float32))
                                        sub_rollout_manager.sub_rollout_dict['UAV'][
                                            uav_sub_rollout_id].append_rollout_element('step_id_s', step_id)
                                        sub_rollout_manager.sub_rollout_dict['UAV'][
                                            uav_sub_rollout_id].add_new_sub_episode_buffer()
                        # --- c. 执行环境步骤 ---
                        # 将所有智能体的动作传入环境，更新环境状态
                        env.step(actions4UGV_UAVs_Group_list)
                        # 更新观测生成器（主要是更新PoI数据量图层）
                        obs_generator.step()
                        # 用本步所有智能体的动作推进环境和观测生成器，进入下一个时间步。
                    # finish gen SubRollout.sub_episode_buffer_list
                    #################### prepare step_UGV_input_dict start! ####################
                    # episode 结束后，为每个UGV补充“最后一步”的特征和状态价值。为PPO算法的回报计算做准备。
                    # 为每个UGV生成观测、特征，并执行多层通信（E-Comm），为后续动作决策和PPO训练做准备。
                    step_UGV_input_dict = {}  # 初始化UGV输入字典，用于存储本时间步所有UGV的观测、特征和通信信息。
                    # 遍历每个UGV-UAV群组
                    for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                        # ugv_id 是当前UGV的编号。
                        ugv_id = UGV_UAVs_Group_id
                        # 调用 obs_generator.gen_ugv_obs_gnn(ugv_id) 生成该UGV的图神经网络相关观测，包括节点特征，结构相关性特征，邻居UGV编号，
                        # 当前停靠点的one-hot向量，邻居停靠点的one-hot向量，停靠点网络的拉普拉斯矩阵，动作掩码，UGV的几何坐标。
                        obs_X_B_u, obs_S_u, obs_neighbor_uids, obs_u_stopid_vector, obs_neighbor_stopids_vector, obs_LMatrix, obs_action_mask, obs_u_x = obs_generator.gen_ugv_obs_gnn(
                            ugv_id)
                        # 用UGV网络的特征提取器（MC-GCN）提取初始特征 h_tilde_s。
                        # 输入为上述观测，全部转为float32张量并增加batch维度（unsqueeze(0)）。
                        h_tilde_s = loc_ugv_network.extract_feature_s_from_loc_obs_s(
                            torch.tensor(obs_X_B_u, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(obs_S_u, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(obs_u_stopid_vector, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(obs_neighbor_stopids_vector, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(obs_LMatrix, dtype=torch.float32).unsqueeze(0),
                        )
                        # 为每个UGV创建一个字典，存储所有观测和特征。
                        step_UGV_input_dict[ugv_id] = {}
                        step_UGV_input_dict[ugv_id]['obs_X_B_u'] = obs_X_B_u
                        step_UGV_input_dict[ugv_id]['obs_S_u'] = obs_S_u
                        step_UGV_input_dict[ugv_id]['obs_neighbor_uids'] = obs_neighbor_uids
                        step_UGV_input_dict[ugv_id]['obs_u_stopid_vector'] = obs_u_stopid_vector
                        step_UGV_input_dict[ugv_id]['obs_neighbor_stopids_vector'] = obs_neighbor_stopids_vector
                        step_UGV_input_dict[ugv_id]['obs_LMatrix'] = obs_LMatrix
                        step_UGV_input_dict[ugv_id]['obs_action_mask'] = obs_action_mask
                        step_UGV_input_dict[ugv_id]['obs_u_x'] = obs_u_x
                        step_UGV_input_dict[ugv_id]['h_tilde'] = np.array(h_tilde_s[0])      # h_tilde 是初始的非几何特征（MC-GCN输出）。
                        # h_u_list、g_u_list 分别存储每一层通信后的非几何特征和几何特征，初始时只包含原始特征。
                        step_UGV_input_dict[ugv_id]['h_u_list'] = [np.array(h_tilde_s[0])]
                        step_UGV_input_dict[ugv_id]['g_u_list'] = [obs_u_x]
                        # msg_H_neighbor_list、msg_G_neighbor_list 用于存储每一层收到的邻居消息。
                        step_UGV_input_dict[ugv_id]['msg_H_neighbor_list'] = []
                        step_UGV_input_dict[ugv_id]['msg_G_neighbor_list'] = []
                    # 遍历每一层通信（Comm_layer_num），控制E-Comm通信的层数，每一层都要进行一次邻居信息交换和特征更新。
                    for comm_id in range(method_conf['Comm_layer_num']):
                        # 遍历每个UGV-UAV群组
                        for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                            # 获取当前UGV的非几何特征和几何特征
                            ugv_id = UGV_UAVs_Group_id
                            # h_u、g_u：当前UGV在本层的非几何特征和几何特征。
                            h_u = step_UGV_input_dict[ugv_id]['h_u_list'][comm_id]
                            g_u = step_UGV_input_dict[ugv_id]['g_u_list'][comm_id]
                            # msg_H_neighbor_list、msg_G_neighbor_list：用于收集所有邻居在本层的特征
                            msg_H_neighbor_list = []
                            msg_G_neighbor_list = []
                            # 遍历所有邻居，将邻居的特征加入消息列表。
                            for neighbor_uid in list(step_UGV_input_dict[ugv_id]['obs_neighbor_uids']):
                                msg_H_neighbor_list.append(step_UGV_input_dict[neighbor_uid]['h_u_list'][comm_id])
                                msg_G_neighbor_list.append(step_UGV_input_dict[neighbor_uid]['g_u_list'][comm_id])
                            # np.stack：将邻居消息堆叠成一个二维数组，便于后续批量处理。
                            msg_H_neighbor = np.stack(msg_H_neighbor_list, axis=0)
                            msg_G_neighbor = np.stack(msg_G_neighbor_list, axis=0)
                            # 将邻居消息存入UGV的输入字典，便于后续PPO训练时复现通信过程。
                            step_UGV_input_dict[ugv_id]['msg_H_neighbor_list'].append(msg_H_neighbor)
                            step_UGV_input_dict[ugv_id]['msg_G_neighbor_list'].append(msg_G_neighbor)
                            # 调用 comm_with_neighbors 方法，输入本UGV的特征和邻居消息，输出更新后的特征 h_u_s_prime、g_u_s_prime。
                            h_u_s_prime, g_u_s_prime = loc_ugv_network.comm_variant.comm_with_neighbors(comm_id,
                                                                                           torch.tensor(h_u,
                                                                                                        dtype=torch.float32).unsqueeze(
                                                                                               0), torch.tensor(g_u,
                                                                                                                dtype=torch.float32).unsqueeze(
                                    0), torch.tensor(msg_H_neighbor, dtype=torch.float32).unsqueeze(0),
                                                                                           torch.tensor(
                                                                                               msg_G_neighbor,
                                                                                               dtype=torch.float32).unsqueeze(
                                                                                               0))
                            # 将更新后的特征追加到 h_u_list、g_u_list，为下一层通信做准备。
                            step_UGV_input_dict[ugv_id]['h_u_list'].append(np.array(h_u_s_prime[0]))
                            step_UGV_input_dict[ugv_id]['g_u_list'].append(np.array(g_u_s_prime[0]))
                    #################### prepare step_UGV_input_dict finish! ####################
                    # 这部分代码的核心作用是采样结束后，为UGV和UAV补充最后一步的价值估计，清理采样数据，计算奖励和回报，并记录日志，最后通知主进程本轮采样已完成。
                    for UGV_UAVs_Group_id in range(env_conf['UGV_UAVs_Group_num']):
                        # for UGV 遍历每个UGV-UAV小组
                        ugv_id = UGV_UAVs_Group_id
                        # gen value for ugv
                        H_u = np.stack(step_UGV_input_dict[ugv_id]['h_u_list'], axis=0)
                        G_u = np.stack(step_UGV_input_dict[ugv_id]['g_u_list'], axis=0)
                        # 取出当前UGV的多层通信特征（h_u_list、g_u_list），堆叠成张量。
                        # 用UGV网络的 get_action_s 方法，输入最后一步的观测和特征，得到最后一步的状态价值（value）。
                        value_s, _, _ = loc_ugv_network.get_action_s(
                            torch.tensor(step_UGV_input_dict[ugv_id]['obs_X_B_u'],
                                         dtype=torch.float32).unsqueeze(0),
                            torch.tensor(H_u, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(G_u, dtype=torch.float32).unsqueeze(0),
                            torch.tensor(step_UGV_input_dict[ugv_id]['obs_action_mask'],
                                         dtype=torch.float32).unsqueeze(0),
                        )
                        # 为每个UGV创建一个子rollout ID，用于后续数据管理。
                        ugv_sub_rollout_id = str(ugv_id)
                        # 将该价值和步号（最大步数，表示episode结束）写入UGV的采样数据。
                        # 这样做的目的是为GAE等回报计算方法提供最后一步的bootstrap value，保证回报计算的完整性。
                        sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                            'value_s', np.array(value_s[0], dtype=np.float32))
                        sub_rollout_manager.sub_rollout_dict['UGV'][ugv_sub_rollout_id].append_rollout_element(
                            'step_id_s', env_conf['max_step_num'])
                        # 为UAV补充最后一步的价值（如果需要）
                        add_last_step_flag = False
                        uav_id = 0
                        # 为UAV创建一个子rollout ID，用于后续数据管理。
                        uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                        # 检查UAV的最后一个采样片段是否以最大步号结束（即episode是否完整）。
                        if env_conf['max_step_num'] - 1 in \
                                sub_rollout_manager.sub_rollout_dict['UAV'][uav_sub_rollout_id].sub_episode_buffer_list[
                                    -1][
                                    'step_id_s']:
                            add_last_step_flag = True
                        # 如果是，则为每个UAV补充最后一步的观测和价值（用 get_value_s 只算value，不采样动作）。这样做同样是为了保证UAV的回报计算完整性。
                        if add_last_step_flag:
                            for uav_id in range(env_conf['uav_num_each_group']):
                                # gen obs for uav
                                uav_loc_obs = obs_generator.gen_uav_obs(ugv_id, uav_id)
                                # gen value for uav
                                value_s = loc_uav_network.get_value_s(
                                    torch.tensor(uav_loc_obs, dtype=torch.float32).unsqueeze(0))
                                # 为UAV创建一个子rollout ID，用于后续数据管理。
                                uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                                # 将该价值和步号（最大步数，表示episode结束）写入UAV的采样数据。
                                sub_rollout_manager.sub_rollout_dict['UAV'][uav_sub_rollout_id].append_rollout_element(
                                    'value_s', np.array(value_s[0], dtype=np.float32))
                                sub_rollout_manager.sub_rollout_dict['UAV'][uav_sub_rollout_id].append_rollout_element(
                                    'step_id_s', env_conf['max_step_num'])
                    # 删除采样数据中最后一个空的子序列buffer（有时采样过程中会多出一个空buffer，需要清理）。
                    sub_rollout_manager.delete_last_empty_sub_episode_buffer()
                    # gen reward 调用采样管理器，计算所有UGV和UAV的奖励（reward）。
                    sub_rollout_manager.gen_rewards()
                    # gen returns  再计算回报（return），即每一步的累计折扣奖励，通常用于PPO等算法的训练。
                    sub_rollout_manager.gen_returns()
                    ################################## sublog work ####################################
                    # 记录本轮采样的所有数据到日志文件（便于后续分析和调试）。
                    sublog.record_sub_rollout_dict(sub_rollout_manager)
                    # 计算并记录本轮采样的性能指标（如采集率、公平性等）。
                    sublog.gen_metrics_result(sub_iter_counter, env)
                    # 将性能指标写入日志文件。
                    sublog.record_metrics_result()
                    # 设置共享变量，通知主进程本子进程采样已完成。
                    shared_ifdone.value = True
                    # 采样轮数加1，跳出同步等待循环，准备下一轮采样。
                    sub_iter_counter += 1
                    break



# 该文件实现了每个采样子进程的完整采样流程，包括环境重置、观测生成、特征提取、多层通信、动作决策、数据记录、奖励与回报计算、日志记录、进程同步等。
# 采样过程去中心化（每个进程独立采样），但模型参数中心化同步（每轮采样前从主进程加载最新模型）。
# 采样数据通过 SubRolloutManager 统一管理，便于后续主进程汇总和训练。